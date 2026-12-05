from diffusers.models.attention_processor import Attention

from ...attn_mask import MaskMap, configure_numeral_timestep_tracking
from .attention import HunyuanVideoAttnSparseProcessor2_0
from .sparse_transformer import replace_sparse_forward


def replace_hunyuan_attention(
    pipe,
    height,
    width,
    num_frames,
    dense_layers=0,
    dense_timesteps=0,
    decay_factor=1.0,
    sparsity_type="tra",
    block_size=64,
    dense_block_size=None,
    dense_force_flashinfer=False,
    mask_strategy=None,
    layout_mode=None,
    layout_block_size=128,
):
    num_frames = 1 + (num_frames - 1) // (pipe.vae_scale_factor_temporal)
    mod_value = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size
    h = int(height // mod_value)
    w = int(width // mod_value)
    frame_size = h * w

    AttnModule = HunyuanVideoAttnSparseProcessor2_0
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
    AttnModule.dense_force_flashinfer = dense_force_flashinfer

    print(f"Replacing Hunyuan attention with {sparsity_type} attention")
    print(
        f"video token num: {AttnModule.mask_map.video_token_num}, num frames: {num_frames}"
    )
    print(
        f"dense layers: {dense_layers}, dense timesteps: {dense_timesteps}, decay factor: {decay_factor}, "
        f"block size: {AttnModule.block_size}, dense block size: {AttnModule.dense_block_size}, "
        f"dense_force_flashinfer: {dense_force_flashinfer}"
    )
    if layout_mode:
        print(f"layout mode: {layout_mode}, layout block size: {layout_block_size}")

    configure_numeral_timestep_tracking(pipe)

    for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
        m.attn.processor.layer_idx = layer_idx

    for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
        m.attn.processor.layer_idx = layer_idx + 20

    for _, m in pipe.transformer.named_modules():
        if isinstance(m, Attention) and hasattr(m.processor, "layer_idx"):
            layer_idx = m.processor.layer_idx
            m.set_processor(AttnModule(layer_idx))

    replace_sparse_forward()
