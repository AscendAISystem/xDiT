import torch
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from xfuser.envs import get_device_name
from xfuser.model_executor.models.runner_models.base_model import (
    xFuserModel,
    register_model,
    DefaultInputValues,
    DiffusionOutput,
    ModelCapabilities,
    ModelSettings,
)


def _normalize_prompt(prompt_input):
    if isinstance(prompt_input, str):
        return [prompt_input]
    if isinstance(prompt_input, list):
        return list(prompt_input)
    raise TypeError(f"prompt must be str or list[str], got {type(prompt_input)}")


@register_model("PixArt-alpha/PixArt-XL-2-1024-MS")
@register_model("PixArt-XL-2-1024-MS")
class xFuserPixArtModel(xFuserModel):

    default_input_values = DefaultInputValues(
        height=1024,
        width=1024,
        num_inference_steps=20,
        guidance_scale=4.5,
    )
    capabilities = ModelCapabilities(
        use_cfg_parallel=True,
        enable_tiling=True,
        enable_slicing=True,
        fully_shard_degree=True,
        use_fp8_gemms=True,
    )
    settings = ModelSettings(
        model_name="PixArt-alpha/PixArt-XL-2-1024-MS",
        output_name="pixart_xl_2_1024_ms",
        model_output_type="image",
        fsdp_strategy={
            "transformer": {
                "wrap_attrs": ["transformer_blocks"],
            },
        },
        fp8_gemm_module_list=["transformer.transformer_blocks"],
    )

    def _load_model(self) -> DiffusionPipeline:
        from xfuser import xFuserPixArtAlphaPipeline

        pipe = xFuserPixArtAlphaPipeline.from_pretrained(
            pretrained_model_name_or_path=self.settings.model_name,
            engine_config=self.engine_config,
            torch_dtype=torch.float16,
        )
        return pipe

    def _run_pipe(self, input_args: dict) -> DiffusionOutput:
        prompt = _normalize_prompt(input_args["prompt"])
        output = self.pipe(
            height=input_args["height"],
            width=input_args["width"],
            prompt=prompt,
            num_inference_steps=input_args["num_inference_steps"],
            guidance_scale=input_args["guidance_scale"],
            generator=torch.Generator(device=get_device_name()).manual_seed(input_args["seed"]),
        )
        return DiffusionOutput(images=output.images, pipe_args=input_args)
