import os

from diffusers.models.attention import AttentionModuleMixin

from ...attn_mask import MaskMap, configure_numeral_timestep_tracking
from ...attn_mask.attention import configure_flashinfer_plan_cache_size
from ...utils import normalize_sparse_pattern
from .attention import WanSparseAttnProcessor


def replace_wan_attention(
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
    num_frames = 1 + num_frames // (
        pipe.vae_scale_factor_temporal * pipe.transformer.config.patch_size[0]
    )
    mod_value = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    h = int(height // mod_value)
    w = int(width // mod_value)
    frame_size = h * w

    # A full block mask must use the sparse kernel's expanded index metadata.
    # Reuse one plan across layers and choose a frame-aligned block size that
    # leaves enough memory for that metadata.
    AttnModule = WanSparseAttnProcessor
    AttnModule.dense_block = dense_layers
    AttnModule.dense_timestep = dense_timesteps
    AttnModule.block_size = int(block_size)
    AttnModule.dense_block_size = (
        int(dense_block_size) if dense_block_size is not None else int(block_size)
    )
    AttnModule.mask_map = MaskMap(
        video_token_num=frame_size * num_frames,
        num_frame=num_frames,
        mask_strategy=mask_strategy,
        frame_h=h,
        frame_w=w,
        per_head=(mask_strategy is not None),
        layout_mode=layout_mode,
        layout_block_size=layout_block_size,
    )
    AttnModule.decay_factor = decay_factor
    AttnModule.sparse_type = sparsity_type

    # VariableBlockSparse plans are tied to a layer's per-head mask.  Keeping
    # them avoids re-planning every sparse denoising step. This is safe for
    # Wan2.1-1.3B (30 layers / 12 heads); 14B retains the conservative default.
    # An explicit environment setting always takes precedence.
    if (
        sparsity_type == "tra"
        and "FLASHINFER_PLAN_CACHE_SIZE" not in os.environ
        and int(pipe.transformer.config.num_layers) == 30
        and int(pipe.transformer.config.num_attention_heads) == 12
    ):
        cache_size = max(1, int(pipe.transformer.config.num_layers) - int(dense_layers))
        os.environ["FLASHINFER_PLAN_CACHE_SIZE"] = str(cache_size)
        configure_flashinfer_plan_cache_size(cache_size)
        print(
            f"Wan2.1-1.3B: set FLASHINFER_PLAN_CACHE_SIZE={cache_size} to reuse per-layer sparse plans"
        )

    print(f"Replacing Wan attention with {sparsity_type} attention")
    print(
        f"video token num: {AttnModule.mask_map.video_token_num}, num frames: {num_frames}"
    )
    print(
        f"dense layers: {dense_layers}, dense timesteps: {dense_timesteps}, decay factor: {decay_factor}, sparse block size: {AttnModule.block_size}, dense block size: {AttnModule.dense_block_size}"
    )
    if layout_mode is not None:
        print(f"layout mode: {layout_mode}, layout block size: {layout_block_size}")

    configure_numeral_timestep_tracking(pipe)

    for transformer in [pipe.transformer, getattr(pipe, "transformer_2", None)]:
        if transformer is None:
            continue
        base_layer = (
            0 if transformer is pipe.transformer else len(pipe.transformer.blocks)
        )
        for layer_idx, m in enumerate(transformer.blocks):
            m.attn1.processor.layer_idx = base_layer + layer_idx

        for _, m in transformer.named_modules():
            if isinstance(m, AttentionModuleMixin) and hasattr(
                m.processor, "layer_idx"
            ):
                layer_idx = m.processor.layer_idx
                m.set_processor(AttnModule(layer_idx))
