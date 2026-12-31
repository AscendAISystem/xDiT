"""CPU-only regression for the MiniMax-H3 text encoder host-side TP sharding.

The real entry (``MiniMaxH3TextEncoderMixin._parallelize_text_encoder``) moves the
whole Qwen3-VL encoder to the device and only then shards it, so loading needs the
full encoder's worth of device memory per rank. The NPU host-shard branch instead
narrows each plan Linear to its local 1/degree slice on the host and copies only
that slice to the device (``DTensor.from_local``), with ``parallelize_module``
re-applied for the TP forward hooks.

This test forces the NPU branch while keeping the effective device CPU/Gloo, so it
runs without any accelerator. It guards the *order* (host shard before device move)
two ways: it counts the bytes routed through ``DTensor.from_local`` (the host-shard
path must place exactly ``full_plan_bytes / world_size`` per rank there, while a
regression to ``text_encoder.to(device)`` followed by ``parallelize_module`` never
calls ``from_local``), and it records, at every ``text_encoder.to`` migration entry,
whether the plan linears are already sharded DTensors (a premature whole-encoder move
before the shard is detected even on CPU, where ``.to(cpu)`` allocates nothing).
"""

import traceback
from functools import partial

import pytest

pytestmark = [pytest.mark.gloo, pytest.mark.slow]

_WORLD_SIZE = 2


def _build_encoder():
    import torch
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    cfg = Qwen3VLConfig(
        text_config=dict(
            num_hidden_layers=4,
            hidden_size=512,
            intermediate_size=1024,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=2048,
            max_position_embeddings=128,
            head_dim=128,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            num_channels=3,
            patch_size=14,
            num_positions=49,
            embed_dim=64,
        ),
        model_type="qwen3_vl",
    )
    torch.manual_seed(0)
    model = Qwen3VLForConditionalGeneration(cfg)
    model.eval()
    return model


class _RunnerShim:
    """Minimal object satisfying the mixin's ``_parallelize_text_encoder``."""

    def __init__(self, tp_degree: int):
        self.config = type("Cfg", (), {"text_encoder_tp_degree": tp_degree})()
        self.settings = type("S", (), {"model_name": "host-shard-regression"})()


def _with_mixin(shim_cls, mixin):
    class Bound(shim_cls, mixin):
        pass

    return Bound


def _worker(rank, world_size, init_method, result_queue):
    from unittest import mock

    import torch

    try:
        from xfuser.core.distributed import parallel_state
        from xfuser.model_executor.models.runner_models import minimax_h3 as mmh3
        from xfuser.model_executor.models.runner_models.minimax_h3 import MiniMaxH3TextEncoderMixin

        with mock.patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )

        # Force the NPU host-shard branch while keeping the effective device CPU/Gloo.
        with (
            mock.patch.object(mmh3, "_is_npu", lambda: True),
            mock.patch.object(mmh3, "get_device", lambda local_rank: torch.device("cpu")),
        ):
            text_encoder = _build_encoder()
            text_encoder.lm_head = None
            language_model = text_encoder.model.language_model
            # Only the plan linears go through DTensor.from_local; embed/norms are replicated.
            plan = MiniMaxH3TextEncoderMixin._build_text_encoder_tp_plan(len(language_model.layers))
            plan_bytes = 0
            for module_path in plan:
                submodule = language_model.get_submodule(module_path)
                plan_bytes += submodule.weight.numel() * submodule.weight.element_size()
                if submodule.bias is not None:
                    plan_bytes += submodule.bias.numel() * submodule.bias.element_size()
            full_plan_bytes = plan_bytes
            expected_local_bytes = plan_bytes // world_size

            # Reference from the unsharded, unparallelized encoder on this rank.
            input_ids = torch.randint(0, 2047, (1, 12), dtype=torch.long)
            with torch.inference_mode():
                reference = text_encoder.model(input_ids=input_ids, output_hidden_states=True).hidden_states[3]

            shim = _with_mixin(_RunnerShim, MiniMaxH3TextEncoderMixin)(_WORLD_SIZE)
            shim._build_text_encoder_tp_plan = staticmethod(MiniMaxH3TextEncoderMixin._build_text_encoder_tp_plan)

            from torch.distributed.tensor import DTensor, Shard

            seen = {
                "from_local_bytes": 0,
                "from_local_calls": 0,
                "to_calls": 0,
                "moved_before_shard": False,
            }
            original_from_local = DTensor.from_local

            def counting_from_local(local_tensor, device_mesh=None, placements=None, **kwargs):
                seen["from_local_bytes"] += local_tensor.numel() * local_tensor.element_size()
                seen["from_local_calls"] += 1
                return original_from_local(local_tensor, device_mesh, placements, **kwargs)

            # Migration-entry recorder: the whole-encoder device move must only run
            # *after* the plan linears are sharded. A regression that calls
            # ``text_encoder.to(device)`` before the host shard (even on CPU, where
            # ``.to("cpu")`` allocates nothing) is caught by checking, at each device
            # move, whether any plan parameter is already a DTensor. Note
            # ``parallelize_module`` never calls ``Module.to`` (it shards via
            # ``distribute_tensor``/``DTensor.from_local`` tensor-level moves), so the
            # only ``text_encoder.to`` calls come from the placement entry itself.
            plan_modules = [language_model.get_submodule(module_path) for module_path in plan]
            real_to = text_encoder.to

            def checking_to(*args, **kwargs):
                seen["to_calls"] += 1
                if not any(isinstance(m.weight, DTensor) for m in plan_modules):
                    seen["moved_before_shard"] = True
                return real_to(*args, **kwargs)

            text_encoder.to = checking_to

            with mock.patch.object(DTensor, "from_local", staticmethod(counting_from_local)):
                MiniMaxH3TextEncoderMixin._parallelize_text_encoder(shim, text_encoder)

            # Independent placement check across the whole plan: Q/K/V, gate/up are
            # colwise (split the output dim, Shard(0)); O/down are rowwise (split the
            # input dim, Shard(1)). Every local shard must be exactly 1/degree on the
            # sharded dim and full on the other.
            plan_placements_ok = True
            for module_path in plan:
                submodule = language_model.get_submodule(module_path)
                weight = submodule.weight
                rowwise = module_path.endswith(".o_proj") or module_path.endswith(".down_proj")
                expected_placement = Shard(1) if rowwise else Shard(0)
                shard_dim = 1 if rowwise else 0
                other_dim = 0 if rowwise else 1
                plan_placements_ok = plan_placements_ok and (
                    isinstance(weight, DTensor)
                    and weight.placements == (expected_placement,)
                    and weight.to_local().shape[shard_dim] == weight.shape[shard_dim] // world_size
                    and weight.to_local().shape[other_dim] == weight.shape[other_dim]
                )

            # Forward through the sharded encoder; both ranks must reproduce the reference.
            with torch.inference_mode():
                output = text_encoder.model(input_ids=input_ids, output_hidden_states=True).hidden_states[3]
            diff = (output.float() - reference.float()).abs().max().item()
            rel_rms = (
                (output.float() - reference.float()).pow(2).mean().sqrt() / reference.float().pow(2).mean().sqrt()
            ).item()

            # Plan parameters must be DTensor shards of the local 1/degree slice.
            q_proj = language_model.layers[0].self_attn.q_proj
            o_proj = language_model.layers[0].self_attn.o_proj
            q_weight = q_proj.weight
            o_weight = o_proj.weight
            placement_ok = (
                isinstance(q_weight, DTensor)
                and q_weight.placements == (Shard(0),)
                and isinstance(o_weight, DTensor)
                and o_weight.placements == (Shard(1),)
                and q_weight.to_local().shape == (512 // world_size, 512)
                and o_weight.to_local().shape == (512, 512 // world_size)
            )
            # Non-plan parameters (embed_tokens, norms) must sit on the effective device.
            embed_ok = str(language_model.embed_tokens.weight.device) == "cpu"
            norm_ok = str(language_model.norm.weight.device) == "cpu"

            result_queue.put(
                (
                    "returned",
                    rank,
                    {
                        "from_local_bytes": seen["from_local_bytes"],
                        "from_local_calls": seen["from_local_calls"],
                        "full_plan_bytes": full_plan_bytes,
                        "expected_local_bytes": expected_local_bytes,
                        "max_abs": diff,
                        "rel_rms": rel_rms,
                        "placement_ok": placement_ok,
                        "plan_placements_ok": plan_placements_ok,
                        "embed_ok": embed_ok,
                        "norm_ok": norm_ok,
                        "to_calls": seen["to_calls"],
                        "moved_before_shard": seen["moved_before_shard"],
                    },
                )
            )
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


def test_minimax_h3_text_encoder_host_shard_places_only_local_slice(tmp_path, run_spawned):
    torch = pytest.importorskip("torch", reason="PyTorch is required for distributed process-group tests")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")
    transformers = pytest.importorskip("transformers", reason="transformers is required for the Qwen3-VL encoder")
    if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
        pytest.skip("installed transformers does not include Qwen3-VL")

    results = run_spawned(
        partial(_worker),
        f"file://{tmp_path / 'minimax-h3-text-encoder-host-shard-gloo-init'}",
        world_size=_WORLD_SIZE,
        timeout=600,
    )

    returned = {rank: payload for status, rank, payload in results}
    assert set(returned) == set(range(_WORLD_SIZE)), results
    for rank in range(_WORLD_SIZE):
        payload = returned[rank]
        assert payload["from_local_calls"] > 0, (
            f"rank {rank}: DTensor.from_local was never called - the text encoder was sharded "
            "on the device after a whole-model move, or the host-shard branch is missing."
        )
        assert payload["from_local_bytes"] == payload["expected_local_bytes"], (
            f"rank {rank}: host-shard placed {payload['from_local_bytes']} bytes via from_local, "
            f"expected exactly the local 1/degree slice = {payload['expected_local_bytes']} bytes. "
            "A whole-model placement before sharding would fail this assertion."
        )
        assert payload["from_local_bytes"] < payload["full_plan_bytes"], (
            f"rank {rank}: from_local carried more than the local slice."
        )
        assert payload["placement_ok"], f"rank {rank}: plan Linear placements/shapes are wrong."
        assert payload["plan_placements_ok"], f"rank {rank}: some plan Linear shard dimension is wrong."
        assert payload["embed_ok"], f"rank {rank}: embed_tokens is not on the effective device."
        assert payload["norm_ok"], f"rank {rank}: final norm is not on the effective device."
        assert payload["to_calls"] >= 1, f"rank {rank}: the encoder migration entry never ran."
        assert not payload["moved_before_shard"], (
            f"rank {rank}: the whole encoder was moved to the device before the host shard "
            "ran. The migration entry (text_encoder.to) must execute only after every plan "
            "parameter is a sharded DTensor; a premature move is detected here even on CPU "
            "where .to(cpu) allocates nothing."
        )
        assert payload["max_abs"] < 1e-3 and payload["rel_rms"] < 1e-5, (
            f"rank {rank}: sharded forward diverged from the reference "
            f"(max_abs={payload['max_abs']}, rel_rms={payload['rel_rms']})."
        )


def test_minimax_h3_text_encoder_tp1_skips_sharding():
    """TP=1 must keep the historical no-shard behaviour on every platform."""
    from torch.distributed.tensor import DTensor

    from xfuser.model_executor.models.runner_models.minimax_h3 import MiniMaxH3TextEncoderMixin

    text_encoder = _build_encoder()
    shim = _RunnerShim(1)
    shim._build_text_encoder_tp_plan = staticmethod(MiniMaxH3TextEncoderMixin._build_text_encoder_tp_plan)
    MiniMaxH3TextEncoderMixin._parallelize_text_encoder(shim, text_encoder)
    assert not any(isinstance(p, DTensor) for p in text_encoder.model.language_model.parameters()), (
        "TP=1 must not shard the text encoder"
    )


def test_minimax_h3_text_encoder_invalid_degree_still_raises(monkeypatch):
    """A text-encoder TP degree that does not match the world size must keep raising."""
    from types import SimpleNamespace

    import xfuser.model_executor.models.runner_models.minimax_h3 as mmh3

    fake_world = SimpleNamespace(world_size=2, local_rank=0, rank_in_group=0, device_group=None)
    monkeypatch.setattr(mmh3, "get_world_group", lambda: fake_world)
    monkeypatch.setattr(mmh3, "_is_npu", lambda: True)

    from xfuser.model_executor.models.runner_models.minimax_h3 import MiniMaxH3TextEncoderMixin

    text_encoder = _build_encoder()
    shim = _RunnerShim(3)  # != world size 2
    shim._build_text_encoder_tp_plan = staticmethod(MiniMaxH3TextEncoderMixin._build_text_encoder_tp_plan)
    with pytest.raises(ValueError, match="must match world size"):
        MiniMaxH3TextEncoderMixin._parallelize_text_encoder(shim, text_encoder)


def _indivisible_worker(rank, world_size, init_method, result_queue):
    """Distributed worker: a plan dim not divisible by the TP degree must raise."""
    from unittest import mock

    import torch

    try:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        from xfuser.core.distributed import parallel_state
        from xfuser.model_executor.models.runner_models import minimax_h3 as mmh3
        from xfuser.model_executor.models.runner_models.minimax_h3 import MiniMaxH3TextEncoderMixin

        with mock.patch.object(parallel_state, "set_device"):
            parallel_state.init_distributed_environment(
                backend="gloo",
                distributed_init_method=init_method,
                local_rank=rank,
                rank=rank,
                world_size=world_size,
            )
        with (
            mock.patch.object(mmh3, "_is_npu", lambda: True),
            mock.patch.object(mmh3, "get_device", lambda local_rank: torch.device("cpu")),
        ):
            # intermediate_size 1023 is not divisible by world_size 2: gate/up/down
            # shard the intermediate dim and must raise instead of silently truncating.
            cfg = Qwen3VLConfig(
                text_config=dict(
                    num_hidden_layers=2,
                    hidden_size=512,
                    intermediate_size=1023,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    vocab_size=2048,
                    max_position_embeddings=128,
                    head_dim=128,
                ),
                vision_config=dict(
                    depth=1,
                    hidden_size=64,
                    intermediate_size=128,
                    num_attention_heads=4,
                    num_channels=3,
                    patch_size=14,
                    num_positions=49,
                    embed_dim=64,
                ),
                model_type="qwen3_vl",
            )
            text_encoder = Qwen3VLForConditionalGeneration(cfg)
            text_encoder.lm_head = None
            shim = _with_mixin(_RunnerShim, MiniMaxH3TextEncoderMixin)(world_size)
            shim._build_text_encoder_tp_plan = staticmethod(MiniMaxH3TextEncoderMixin._build_text_encoder_tp_plan)
            try:
                MiniMaxH3TextEncoderMixin._parallelize_text_encoder(shim, text_encoder)
                result_queue.put(("returned", rank, {"raised": False, "msg": None}))
            except ValueError as exc:
                result_queue.put(("returned", rank, {"raised": True, "msg": str(exc)}))
    except Exception:  # noqa: BLE001 - report arbitrary child failures to the parent
        result_queue.put(("error", rank, traceback.format_exc()))


def test_minimax_h3_text_encoder_indivisible_dim_raises(tmp_path, run_spawned):
    """A plan dimension not divisible by the TP degree must raise, not truncate."""
    torch = pytest.importorskip("torch", reason="PyTorch is required for distributed process-group tests")
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("torch.distributed gloo backend is unavailable")
    transformers = pytest.importorskip("transformers", reason="transformers is required for the Qwen3-VL encoder")
    if not hasattr(transformers, "Qwen3VLForConditionalGeneration"):
        pytest.skip("installed transformers does not include Qwen3-VL")

    results = run_spawned(
        partial(_indivisible_worker),
        f"file://{tmp_path / 'minimax-h3-text-encoder-indivisible-gloo-init'}",
        world_size=_WORLD_SIZE,
        timeout=600,
    )

    returned = {rank: payload for status, rank, payload in results}
    assert set(returned) == set(range(_WORLD_SIZE)), results
    for rank in range(_WORLD_SIZE):
        payload = returned[rank]
        assert payload["raised"], (
            f"rank {rank}: intermediate_size=1023 is not divisible by world_size {_WORLD_SIZE}, "
            "but the host shard did not raise."
        )
        assert "not divisible" in payload["msg"], f"rank {rank}: unexpected error: {payload['msg']}"
