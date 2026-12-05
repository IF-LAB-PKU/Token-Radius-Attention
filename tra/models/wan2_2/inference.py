from ...attn_mask import MaskMap, configure_numeral_timestep_tracking
from ...utils import normalize_sparse_pattern
from .attention import Wan22SparseAttnProcessor


def replace_wan22_attention(
    pipe,
    height,
    width,
    num_frames,
    dense_layers=0,
    dense_timesteps=0,
    decay_factor=1.0,
    sparsity_type="tra",
    mask_strategy=None,
    layout_mode=None,
    layout_block_size=144,
    block_size=64,
    dense_block_size=None,
):
    sparsity_type = normalize_sparse_pattern(sparsity_type)
    transformer = (
        pipe.transformer if pipe.transformer is not None else pipe.transformer_2
    )
    temporal_patch_size = transformer.config.patch_size[0]
    spatial_patch_size = transformer.config.patch_size[1]

    num_latent_frames = 1 + (num_frames - 1) // (
        pipe.vae_scale_factor_temporal * temporal_patch_size
    )
    latent_height = height // (pipe.vae_scale_factor_spatial * spatial_patch_size)
    latent_width = width // (pipe.vae_scale_factor_spatial * spatial_patch_size)
    frame_size = latent_height * latent_width
    total_tokens = frame_size * num_latent_frames

    AttnModule = Wan22SparseAttnProcessor
    AttnModule.dense_block = dense_layers
    AttnModule.dense_timestep = dense_timesteps
    AttnModule.block_size = int(block_size)
    AttnModule.dense_block_size = (
        int(dense_block_size) if dense_block_size is not None else int(block_size)
    )
    AttnModule.mask_map = MaskMap(
        video_token_num=total_tokens,
        num_frame=num_latent_frames,
        mask_strategy=mask_strategy,
        frame_h=latent_height,
        frame_w=latent_width,
        per_head=(mask_strategy is not None),
        layout_mode=layout_mode,
        layout_block_size=layout_block_size,
    )
    AttnModule.decay_factor = decay_factor
    AttnModule.sparse_type = sparsity_type

    print(f"Replacing Wan2.2 self-attention with {sparsity_type} attention")
    print(f"Video config: {num_frames} frames -> {num_latent_frames} latent frames")
    print(f"Spatial config: {height}x{width} -> {latent_height}x{latent_width} latents")
    print(f"Total tokens: {total_tokens}, Frame size: {frame_size}")
    print(
        f"Decay factor: {decay_factor}, Sparse block size: {AttnModule.block_size}, Dense block size: {AttnModule.dense_block_size}"
    )

    configure_numeral_timestep_tracking(pipe)

    if pipe.transformer is not None:
        for layer_idx, block in enumerate(pipe.transformer.blocks):
            if hasattr(block.attn1, "processor"):
                block.attn1.processor.layer_idx = layer_idx
                block.attn1.set_processor(AttnModule(layer_idx))

    if pipe.transformer_2 is not None:
        for layer_idx, block in enumerate(pipe.transformer_2.blocks):
            if hasattr(block.attn1, "processor"):
                block.attn1.processor.layer_idx = layer_idx
                block.attn1.set_processor(AttnModule(layer_idx))

    print("Successfully replaced Wan2.2 self-attention processors (attn1 only)")
