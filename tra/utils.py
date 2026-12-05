import os
import random

import numpy as np
import torch
from PIL import Image


def normalize_sparse_pattern(pattern):
    if pattern in {"dense", "tra"}:
        return pattern
    raise ValueError(f"Unknown attention pattern: {pattern}")


def set_seed(seed):
    """Set the random seed for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_compatible_block_size(frame_size: int, preferred: int) -> int:
    """Find the largest divisor of *frame_size* that is <= *preferred*.

    Sparse-attention kernels require block_size to divide the token count
    evenly. In T2V the resolution is fixed so this is always satisfied, but
    I2V resizes images to arbitrary aspect ratios and the resulting
    frame_size (h_latent * w_latent) may not be divisible by the preferred
    block size.
    """
    if preferred <= 0:
        return preferred
    if frame_size % preferred == 0:
        return preferred
    for candidate in range(preferred - 1, 0, -1):
        if frame_size % candidate == 0:
            return candidate
    return 1


def adjust_i2v_block_sizes(
    height: int,
    width: int,
    num_frames: int,
    vae_scale_factor_spatial: int,
    vae_scale_factor_temporal: int,
    patch_size_spatial: int,
    patch_size_temporal: int,
    preferred_block_size: int = 90,
    preferred_dense_block_size: int | None = None,
    preferred_layout_block_size: int = 90,
) -> tuple[int, int, int]:
    """Return (block_size, dense_block_size, layout_block_size) compatible
    with the actual latent grid produced by an I2V image resize.

    Call this *after* computing the final height/width from the image aspect
    ratio but *before* replace_*_attention().

    IMPORTANT: block_size must divide frame_size (not just total_tokens)
    to ensure frame boundaries align with block boundaries. If
    token_per_frame % block_size != 0, the blockify remainder-shift
    mechanism causes cross-frame block misalignment.
    """
    h_latent = height // (vae_scale_factor_spatial * patch_size_spatial)
    w_latent = width // (vae_scale_factor_spatial * patch_size_spatial)
    frame_size = h_latent * w_latent

    n_latent_frames = 1 + num_frames // (
        vae_scale_factor_temporal * patch_size_temporal
    )

    # block_size must divide frame_size (per-frame token count) so that
    # frame boundaries align with block boundaries.  Using total_tokens
    # (= frame_size * n_latent_frames) only guarantees that the whole
    # video sequence length is block-aligned, but individual frame
    # boundaries may still be misaligned → cross-frame block drift.
    block_size = compute_compatible_block_size(frame_size, preferred_block_size)
    if preferred_dense_block_size is None:
        dense_block_size = block_size
    else:
        dense_block_size = compute_compatible_block_size(
            frame_size, preferred_dense_block_size
        )
    layout_block_size = compute_compatible_block_size(
        frame_size, preferred_layout_block_size
    )

    return block_size, dense_block_size, layout_block_size


def center_crop_to_aspect_ratio(
    image: Image.Image, target_aspect_ratio: float
) -> Image.Image:
    """Center-crop a PIL image to the requested aspect ratio."""
    if target_aspect_ratio <= 0:
        raise ValueError("target_aspect_ratio must be positive")

    width, height = image.size
    current_aspect_ratio = width / height

    if abs(current_aspect_ratio - target_aspect_ratio) < 1e-6:
        return image

    if current_aspect_ratio > target_aspect_ratio:
        cropped_width = max(1, int(round(height * target_aspect_ratio)))
        left = max(0, (width - cropped_width) // 2)
        return image.crop((left, 0, left + cropped_width, height))

    cropped_height = max(1, int(round(width / target_aspect_ratio)))
    top = max(0, (height - cropped_height) // 2)
    return image.crop((0, top, width, top + cropped_height))
