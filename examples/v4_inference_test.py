"""
V4_inference_1npu: Single-card PixArt inference test on NPU.
"""
import time
import os
import sys
import torch
import torch.distributed
from xfuser import xFuserPixArtAlphaPipeline, xFuserArgs
from xfuser.config import FlexibleArgumentParser
from xfuser.core.distributed import (
    get_world_group,
    is_dp_last_group,
    get_data_parallel_world_size,
    get_runtime_state,
    get_data_parallel_rank,
)
from xfuser.envs import get_device, get_device_name, _is_npu


def main():
    parser = FlexibleArgumentParser(description="xFuser Arguments")
    args = xFuserArgs.add_cli_args(parser).parse_args()
    engine_args = xFuserArgs.from_cli_args(args)
    engine_config, input_config = engine_args.create_config()
    local_rank = get_world_group().local_rank
    device = get_device(local_rank)

    print(f"[V4] Device type: {device.type}")
    print(f"[V4] Device name: {get_device_name()}")
    print(f"[V4] Is NPU: {_is_npu()}")

    # Load pipeline and move to NPU
    pipe = xFuserPixArtAlphaPipeline.from_pretrained(
        pretrained_model_name_or_path=engine_config.model_config.model,
        engine_config=engine_config,
        torch_dtype=torch.float16,
    ).to(device)

    # Verify device is NPU
    print(f"[V4] Model device: {pipe.device}")

    pipe.prepare_run(input_config)

    start_time = time.time()
    output = pipe(
        height=input_config.height,
        width=input_config.width,
        prompt=input_config.prompt,
        num_inference_steps=input_config.num_inference_steps,
        output_type=input_config.output_type,
        use_resolution_binning=input_config.use_resolution_binning,
        guidance_scale=input_config.guidance_scale,
        generator=torch.Generator(device=device).manual_seed(input_config.seed),
    )
    end_time = time.time()
    elapsed_time = end_time - start_time

    # Check output validity
    images_count = len(output.images) if hasattr(output, 'images') and output.images else 0
    output_not_none = output is not None and images_count > 0

    # Save output image
    if output_not_none and input_config.output_type == "pil":
        if is_dp_last_group():
            os.makedirs("results", exist_ok=True)
            for i, image in enumerate(output.images):
                img_file = f"./results/v4_pixart_alpha_result_{i}.png"
                image.save(img_file)
                print(f"[V4] Saved image: {img_file}")

    if get_world_group().rank == get_world_group().world_size - 1:
        print(f"[V4] generation completed in {elapsed_time:.2f} sec")
        print(f"[V4] output type: {type(output)}")
        print(f"[V4] images count: {images_count}")

    # Structured results for parsing
    print(f"[V4_RESULT] device_type={device.type}")
    print(f"[V4_RESULT] is_npu={_is_npu()}")
    print(f"[V4_RESULT] output_not_none={output_not_none}")
    print(f"[V4_RESULT] images_count={images_count}")
    print(f"[V4_RESULT] exit_code=0")

    # Memory check
    if _is_npu():
        memory_allocated = torch.npu.max_memory_allocated(device=device) / (1024 * 1024)
        print(f"[V4_RESULT] max_memory_mb={memory_allocated:.2f}")

    get_runtime_state().destroy_distributed_env()


if __name__ == "__main__":
    main()
