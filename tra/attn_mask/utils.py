import torch


def get_cuda_arch_versions():
    cuda_archs = []
    if not torch.cuda.is_available():
        return cuda_archs
    for i in range(torch.cuda.device_count()):
        major, minor = torch.cuda.get_device_capability(i)
        cuda_archs.append(f"sm{major}{minor}")
    return cuda_archs


def _ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def shrinkMaskStrict(mask, block_size=64):
    row_seqlen, col_seqlen = mask.shape
    row_block_num = _ceil_div(row_seqlen, block_size)
    col_block_num = _ceil_div(col_seqlen, block_size)
    padded_row_seqlen = row_block_num * block_size
    padded_col_seqlen = col_block_num * block_size
    if padded_row_seqlen != row_seqlen or padded_col_seqlen != col_seqlen:
        padded_mask = torch.zeros(
            (padded_row_seqlen, padded_col_seqlen), device=mask.device, dtype=mask.dtype
        )
        padded_mask[:row_seqlen, :col_seqlen] = mask
        mask = padded_mask
    mask = mask.view(row_block_num, block_size, col_block_num, block_size)
    col_densities = mask.sum(dim=1) / block_size
    non_zero_densities = col_densities > 0
    high_density_cols = col_densities > 1 / 3
    frac_high_density_cols = high_density_cols.sum(dim=-1) / (
        non_zero_densities.sum(dim=-1) + 1e-9
    )
    block_mask = frac_high_density_cols > 0.6
    return block_mask


def pad_qkv(input_tensor, block_size=64):
    seqlen, num_heads, hidden_dim = input_tensor.shape
    padding_length = (block_size - (seqlen % block_size)) % block_size
    padded_tensor = torch.zeros(
        (seqlen + padding_length, num_heads, hidden_dim),
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )
    padded_tensor[:seqlen, :, :] = input_tensor
    return padded_tensor


def sparge_mask_convert(
    mask: torch.Tensor, block_size: int = 64, arch="sm"
) -> torch.Tensor:
    """Convert an Token-Radius-Attention square block mask to SparseSage native tiles.

    SparseSage consumes Q=128, K=64 tiles.  Source blocks need not
    divide a video frame: OR-reducing every overlapping source block is
    conservative (it adds attention at boundaries but never removes an allowed
    source block), unlike padding dummy tokens into the softmax.
    """
    assert mask.shape[0] == mask.shape[1], "Input mask must be square."
    if arch == "sm90":
        source_blocks = mask.shape[0]
        padded_tokens = source_blocks * block_size
        native_q_blocks = _ceil_div(padded_tokens, 128)
        native_k_blocks = _ceil_div(padded_tokens, 64)
        device = mask.device

        q_starts = torch.arange(native_q_blocks, device=device) * 128
        q_src = torch.stack(
            (
                q_starts // block_size,
                (q_starts + 63) // block_size,
                (q_starts + 127) // block_size,
            ),
            dim=1,
        ).clamp_max(source_blocks - 1)
        k_starts = torch.arange(native_k_blocks, device=device) * 64
        k_src = torch.stack(
            (k_starts // block_size, (k_starts + 63) // block_size), dim=1
        ).clamp_max(source_blocks - 1)

        # [Q128, 3, K64, 2] -> [Q128, K64]
        overlapping = mask[q_src[:, :, None, None], k_src[None, None, :, :]]
        return overlapping.any(dim=(1, 3))

    # The non-Hopper fallback uses the original fixed 64/128 conversion.
    assert block_size in [128, 64], (
        "Non-Hopper SparseSage supports source block size 128 or 64"
    )
    if block_size == 128:
        return torch.repeat_interleave(mask, 2, dim=1)
    num_row, num_col = mask.shape
    return torch.max(mask.view(num_row // 2, 2, num_col), dim=1).values


def get_indptr_from_mask(mask, query):
    indptr = torch.zeros(mask.shape[0] + 1, device=query.device, dtype=torch.int32)
    indptr[0] = 0
    row_counts = mask.sum(dim=1).flatten()
    indptr[1:] = torch.cumsum(row_counts, dim=0)
    return indptr


def get_indices_from_mask(mask, query):
    nonzero_indices = torch.nonzero(mask)
    indices = nonzero_indices[:, 1].to(dtype=torch.int32, device=query.device)
    return indices
