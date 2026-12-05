"""GPU-accelerated spatio-entropy block mask generation.

Provides ``build_spatio_entropy_mask_cuda`` that replaces the Python
``gen_log_mask_shrinked`` path with a CUDA kernel.

Fallback to Python is handled by the caller (mask_gen.py).
"""

from typing import Optional

import torch

from ..attn_mask.utils import _ceil_div

_cuda_module = None


def _get_cuda_module():
    global _cuda_module
    if _cuda_module is None:
        try:
            import ctypes, os as _os

            _torch_lib = _os.path.join(
                _os.path.dirname(__import__("torch").__file__), "lib"
            )
            # Preload torch libs via ctypes (dlopen picks these up)
            for _lib in [
                "libc10.so",
                "libtorch.so",
                "libtorch_cpu.so",
                "libtorch_python.so",
                "libc10_cuda.so",
                "libtorch_cuda.so",
            ]:
                _path = _os.path.join(_torch_lib, _lib)
                if _os.path.exists(_path):
                    try:
                        ctypes.CDLL(_path, mode=ctypes.RTLD_GLOBAL)
                    except Exception:
                        pass
            import spatio_entropy_mask_cuda

            _cuda_module = spatio_entropy_mask_cuda
        except ImportError:
            _cuda_module = False
    return _cuda_module


def is_available() -> bool:
    return _get_cuda_module() is not False and torch.cuda.is_available()


def build_spatio_entropy_mask_cuda(
    entropy: torch.Tensor,  # (H, N) per-head entropy
    mask_strategy,  # SpatioEntropyMaskStrategy for LUT
    num_frame: int,
    token_per_frame: int,
    block_size: int,
    video_token_num: int,
    video_text_border: int,
    per_head: bool,
    decay_factor: float,
    spatial_weight: float,
    entropy_weight: float,
    frame_h: int,
    frame_w: int,
    model_type: str,
    layout_info: Optional[dict],
    seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Build spatio-entropy block mask via CUDA kernel.

    Returns:
        mask: (num_heads, num_blocks, num_blocks) if per_head else (num_blocks, num_blocks)
    """
    mod = _get_cuda_module()
    if not mod:
        raise RuntimeError("CUDA extension not available")

    device = entropy.device
    H, N = entropy.shape
    if seq_len is None:
        seq_len = video_token_num
    num_blocks = _ceil_div(seq_len, block_size)
    max_frame_dist = num_frame

    # --- 1. Preprocess entropy (shuffle/reverse handled globally in queryLogMask) ---

    mask_heads = H if per_head else 1
    entropy_for_lut = entropy
    if not per_head:
        # head-mean: (H, N) → (1, N)
        entropy_for_lut = entropy.mean(dim=0, keepdim=True)

    # --- 2. Compute base_radius via LUT ---
    entropy_for_lut = entropy_for_lut.contiguous().float()
    base_radius = _compute_base_radius_batch(
        entropy_for_lut, mask_strategy, device, num_frame, token_per_frame
    )  # (mask_heads, N)

    # Reshape to (mask_heads, num_frame, token_per_frame)
    base_radius = (
        base_radius.view(mask_heads, num_frame, token_per_frame).contiguous().float()
    )

    # Q/K/V have been permuted to spatial-tile order before this mask is used,
    # whereas entropy was collected in frame-major order during dense steps.
    # The CUDA kernel indexes both tensors using layout-order q_local/k_local.
    if layout_info is not None:
        reorder_idx = layout_info["layout_to_orig"]
        entropy_for_lut = entropy_for_lut.view(mask_heads, num_frame, token_per_frame)
        entropy_for_lut = entropy_for_lut[:, :, reorder_idx].contiguous().float()
        entropy_for_lut = entropy_for_lut.view(mask_heads, -1)
        base_radius = base_radius[:, :, reorder_idx].contiguous().float()

    # --- 3. Precompute decay table: dist<=1 → 1.0, dist>1 → decay_factor / 2^(bit_length(dist)-1) ---
    decay_table = torch.ones(max_frame_dist + 1, device=device, dtype=torch.float32)
    for d in range(2, max_frame_dist + 1):
        group = d.bit_length()
        decay_table[d] = decay_factor / (2 ** (group - 1))

    # --- 3b. Extract layout positions (y, x per token) ---
    if layout_info is not None:
        ly = layout_info["row_y"].squeeze(-1).float()  # (T,)
        lx = layout_info["row_x"].squeeze(-1).float()
        layout_pos = torch.stack([ly, lx], dim=-1).contiguous()  # (T, 2)
    else:
        layout_pos = torch.empty(0, 2, device=device, dtype=torch.float32)

    # --- 4. Launch CUDA kernel ---
    model_is_wan = model_type == "wan"
    empty_f = torch.empty(0, device=device, dtype=torch.float32)
    empty_i = torch.empty(0, device=device, dtype=torch.int32)
    mask = mod.build_spatio_entropy_mask_cuda(
        base_radius,
        entropy_for_lut,
        decay_table,
        num_blocks,
        block_size,
        num_frame,
        token_per_frame,
        video_text_border,
        video_token_num,
        mask_heads,
        frame_w,
        frame_h,
        spatial_weight,
        entropy_weight,
        model_is_wan,
        layout_pos,
        empty_f,
        empty_i,
        empty_i,
        empty_f,
    )
    return mask


def _compute_base_radius_batch(
    entropy: torch.Tensor,  # (M, N) where M = mask_heads
    mask_strategy,
    device: torch.device,
    num_frame: int,
    token_per_frame: int,
) -> torch.Tensor:
    """Batch compute base_radius from entropy via LUT lookup.

    Uses mask_strategy._lookup_radius (or _lookup_kratio → _lookup_radius_from_kratio)
    batched over all tokens.
    """
    edge_list = mask_strategy._lut_edges
    radii_list = mask_strategy._lut_radii

    if edge_list is None or radii_list is None:
        initial_radius = getattr(mask_strategy, "initial_radius", None)
        if initial_radius is None:
            raise RuntimeError(
                "LUT not loaded in mask_strategy and initial_radius is not set"
            )
        return torch.full_like(
            entropy, float(initial_radius), dtype=torch.float32, device=device
        )

    edges = torch.tensor(edge_list, device=device, dtype=torch.float32)

    def _lookup_per_head(values, table):
        if mask_strategy._shared_lut:
            vals = torch.tensor(table, device=device, dtype=torch.float32)
            ids = torch.bucketize(values, edges).clamp(max=vals.numel() - 1)
            return vals[ids]
        rows = []
        for h in range(values.shape[0]):
            vals = torch.tensor(
                table[min(h, len(table) - 1)], device=device, dtype=torch.float32
            )
            ids = torch.bucketize(values[h], edges).clamp(max=vals.numel() - 1)
            rows.append(vals[ids])
        return torch.stack(rows, dim=0)

    if (
        mask_strategy._lut_kratio_radii is not None
        and mask_strategy._lut_kratio is not None
    ):
        k_ratio = _lookup_per_head(entropy, mask_strategy._lut_kratio)
        kr_edges = torch.tensor(
            mask_strategy._lut_kratio_edges, device=device, dtype=torch.float32
        )
        kr_radii = torch.tensor(
            mask_strategy._lut_kratio_radii, device=device, dtype=torch.float32
        )
        kr_ids = torch.bucketize(k_ratio, kr_edges).clamp(max=kr_radii.numel() - 1)
        base_radius = kr_radii[kr_ids]
    else:
        base_radius = _lookup_per_head(entropy, radii_list)

    return base_radius
