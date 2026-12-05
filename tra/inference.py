"""Single-video inference for Token-Radius-Attention."""

import argparse
from pathlib import Path

MODELS = {
    "wan_t2v": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
    "wan_i2v": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
    "wan_22_t2v": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "wan_22_i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    "hunyuan_t2v": "hunyuanvideo-community/HunyuanVideo",
    "hunyuan_i2v": "hunyuanvideo-community/HunyuanVideo-I2V",
}
NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, static, overall gray, worst quality, low quality, JPEG compression residue, "
    "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, "
    "disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, "
    "many people in the background, walking backwards"
)


def main(task):
    hunyuan = task.startswith("hunyuan")
    wan22 = task.startswith("wan_22")
    i2v = task.endswith("i2v")
    parser = argparse.ArgumentParser(description=f"Token-Radius-Attention | {task}")
    parser.add_argument(
        "--model_id",
        default=MODELS[task],
        help="Diffusers repository ID or local directory",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative_prompt", default=NEGATIVE_PROMPT)
    if i2v:
        parser.add_argument("--image_path", required=True)
    parser.add_argument("--output_file", type=Path, default=Path("output.mp4"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--num_frames", type=int, default=129 if hunyuan else 81)
    parser.add_argument(
        "--num_inference_steps", type=int, default=50 if task == "wan_t2v" else 40
    )
    parser.add_argument("--dense_timesteps", type=int, default=10)
    parser.add_argument("--dense_layers", type=int, default=1)
    parser.add_argument("--decay_factor", type=float, default=0.95 if hunyuan else 0.6)
    parser.add_argument("--block_size", type=int, default=90)
    parser.add_argument("--layout_block_size", type=int, default=90)
    parser.add_argument("--dense_block_size", type=int, default=90 if hunyuan else 128)
    parser.add_argument("--radius_scale", type=float, default=1.0)
    parser.add_argument("--use_model_offload", action="store_true")
    if not hunyuan or i2v:
        parser.add_argument(
            "--guidance_scale",
            type=float,
            default=6.0 if hunyuan else 4.0 if wan22 else 5.0,
        )
        parser.add_argument("--flow_shift", type=float, default=7.0 if hunyuan else 5.0)
    if wan22:
        parser.add_argument("--guidance_scale_2", type=float, default=3.0)
    parser.add_argument(
        "--lut", type=Path, required=True, help="Model-specific TRA calibration file"
    )
    args = parser.parse_args()
    from .calibration import load_calibration

    try:
        args.lut = load_calibration(args.lut)
    except (OSError, ValueError, SyntaxError) as exc:
        parser.error(str(exc))
    if (
        min(
            args.width,
            args.height,
            args.num_frames,
            args.block_size,
            args.layout_block_size,
            args.dense_block_size,
        )
        <= 0
    ):
        parser.error("Dimensions, frame count and block sizes must be positive")
    if args.width % 16 or args.height % 16 or (args.num_frames - 1) % 4:
        parser.error(
            "Use spatial dimensions divisible by 16 and a frame count of 4n + 1"
        )
    if (
        args.dense_layers < 0
        or not 1 <= args.dense_timesteps < args.num_inference_steps
    ):
        parser.error("Use at least one dense timestep followed by a sparse timestep")
    generate(task, args)


def generate(task, args):
    import torch
    from diffusers.utils import export_to_video, load_image
    from .attn_mask import SpatioEntropyMaskStrategy
    from .utils import (
        set_seed,
        compute_compatible_block_size,
        center_crop_to_aspect_ratio,
    )

    hunyuan = task.startswith("hunyuan")
    i2v = task.endswith("i2v")
    wan22 = task.startswith("wan_22")
    set_seed(args.seed)
    if hunyuan:
        from diffusers import (
            HunyuanVideoPipeline,
            HunyuanVideoImageToVideoPipeline,
            FlowMatchEulerDiscreteScheduler,
        )
        from .models.hunyuan.inference import (
            replace_hunyuan_attention as install_attention,
        )

        pipeline = HunyuanVideoImageToVideoPipeline if i2v else HunyuanVideoPipeline
        pipe = pipeline.from_pretrained(args.model_id, torch_dtype=torch.bfloat16)
        if i2v:
            pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=args.flow_shift)
    else:
        from diffusers import (
            WanPipeline,
            WanImageToVideoPipeline,
            AutoencoderKLWan,
            UniPCMultistepScheduler,
        )

        pipeline = WanImageToVideoPipeline if i2v else WanPipeline
        vae = AutoencoderKLWan.from_pretrained(
            args.model_id, subfolder="vae", torch_dtype=torch.float32
        )
        pipe = pipeline.from_pretrained(
            args.model_id, vae=vae, torch_dtype=torch.bfloat16
        )
        pipe.scheduler = UniPCMultistepScheduler(
            prediction_type="flow_prediction",
            use_flow_sigmas=True,
            num_train_timesteps=1000,
            flow_shift=args.flow_shift,
        )
        if wan22:
            from .models.wan2_2.inference import (
                replace_wan22_attention as install_attention,
            )

        else:
            from .models.wan.inference import replace_wan_attention as install_attention

    pipe.vae.enable_tiling()
    if args.use_model_offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")

    spatial_patch = (
        pipe.transformer.config.patch_size
        if hunyuan
        else pipe.transformer.config.patch_size[1]
    )
    stride = pipe.vae_scale_factor_spatial * spatial_patch
    tokens_per_frame = (args.height // stride) * (args.width // stride)
    strategy = SpatioEntropyMaskStrategy(
        spatial_weight=1.0,
        entropy_weight=0.0,
        initial_radius=None if hunyuan else 24,
        lut=args.lut,
        lut_radius_scale=args.radius_scale,
    )
    install_attention(
        pipe,
        args.height,
        args.width,
        args.num_frames,
        dense_layers=args.dense_layers,
        dense_timesteps=args.dense_timesteps,
        decay_factor=args.decay_factor,
        sparsity_type="tra",
        mask_strategy=strategy,
        layout_mode="spatial_tile",
        block_size=compute_compatible_block_size(tokens_per_frame, args.block_size),
        dense_block_size=args.dense_block_size,
        layout_block_size=compute_compatible_block_size(
            tokens_per_frame, args.layout_block_size
        ),
        **({"dense_force_flashinfer": True} if hunyuan else {}),
    )
    kwargs = {}
    if i2v:
        image = center_crop_to_aspect_ratio(
            load_image(args.image_path), args.width / args.height
        )
        kwargs["image"] = image.resize((args.width, args.height))
    if not hunyuan or i2v:
        kwargs["guidance_scale"] = args.guidance_scale
    if wan22:
        kwargs["guidance_scale_2"] = args.guidance_scale_2
    video = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        **kwargs,
    ).frames[0]
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video, str(args.output_file), fps=24 if hunyuan else 16)
    print(args.output_file)
