import logging
import math

import torch

from .mask_strategy import SpatioEntropyMaskStrategy, get_window_width
from .entropy import EntropyCache
from .utils import _ceil_div, shrinkMaskStrict
from .state import _normalize_attention_mode

logger = logging.getLogger(__name__)


def get_diagonal_split_mask(i, j, token_per_frame, sparse_type, query):
    sparse_type = _normalize_attention_mode(sparse_type)
    if sparse_type != "tra":
        raise ValueError(f"Unsupported sparse_type: {sparse_type}")
    dist = abs(i - j)
    group = dist.bit_length()
    threshold = 128
    decay_length = 2 ** token_per_frame.bit_length() / 2**group
    if decay_length >= threshold:
        return torch.ones(
            (token_per_frame, token_per_frame), device=query.device, dtype=torch.bool
        )

    split_factor = int(threshold / decay_length)
    modular = dist % split_factor
    if modular == 0:
        return torch.ones(
            (token_per_frame, token_per_frame), device=query.device, dtype=torch.bool
        )
    return torch.zeros(
        (token_per_frame, token_per_frame), device=query.device, dtype=torch.bool
    )


def _select_spatial_tile_shape(frame_h, frame_w, block_size):
    candidate_pairs = []
    for tile_h in range(1, int(block_size**0.5) + 1):
        if block_size % tile_h != 0:
            continue
        tile_w = block_size // tile_h
        for candidate_h, candidate_w in ((tile_h, tile_w), (tile_w, tile_h)):
            if frame_h % candidate_h == 0 and frame_w % candidate_w == 0:
                candidate_pairs.append((candidate_h, candidate_w))
    if not candidate_pairs:
        return None
    frame_ratio = frame_h / frame_w
    return min(candidate_pairs, key=lambda hw: abs((hw[0] / hw[1]) - frame_ratio))


def build_spatial_tile_layout(frame_h, frame_w, block_size, device):
    tile_shape = _select_spatial_tile_shape(frame_h, frame_w, block_size)
    if tile_shape is None:
        return None

    tile_h, tile_w = tile_shape
    tiles_h = frame_h // tile_h
    tiles_w = frame_w // tile_w

    layout_to_orig = []
    layout_row_y = []
    layout_row_x = []
    for tile_y in range(tiles_h):
        for tile_x in range(tiles_w):
            for inner_y in range(tile_h):
                for inner_x in range(tile_w):
                    row_y = tile_y * tile_h + inner_y
                    row_x = tile_x * tile_w + inner_x
                    layout_to_orig.append(row_y * frame_w + row_x)
                    layout_row_y.append(row_y)
                    layout_row_x.append(row_x)

    layout_to_orig = torch.tensor(layout_to_orig, device=device, dtype=torch.long)
    orig_to_layout = torch.empty_like(layout_to_orig)
    orig_to_layout[layout_to_orig] = torch.arange(
        layout_to_orig.numel(), device=device, dtype=torch.long
    )

    return {
        "tile_h": tile_h,
        "tile_w": tile_w,
        "layout_to_orig": layout_to_orig,
        "orig_to_layout": orig_to_layout,
        "row_y": torch.tensor(layout_row_y, device=device, dtype=torch.float32).view(
            -1, 1
        ),
        "row_x": torch.tensor(layout_row_x, device=device, dtype=torch.float32).view(
            -1, 1
        ),
    }


def apply_video_layout(tensor, video_token_num, num_frame, layout_info, inverse=False):
    if layout_info is None:
        return tensor

    if tensor.dim() != 4:
        raise ValueError(
            f"apply_video_layout expects a 4-D tensor, got shape {tuple(tensor.shape)}"
        )

    batch_size, seq_len, num_heads, hidden_dim = tensor.shape
    token_per_frame = video_token_num // num_frame
    if seq_len < video_token_num:
        raise ValueError(
            f"sequence length {seq_len} is smaller than video token count {video_token_num}"
        )

    layout_index = (
        layout_info["orig_to_layout"] if inverse else layout_info["layout_to_orig"]
    )
    video_tensor = tensor[:, :video_token_num, :, :].reshape(
        batch_size, num_frame, token_per_frame, num_heads, hidden_dim
    )
    video_tensor = video_tensor[:, :, layout_index, :, :]
    video_tensor = video_tensor.reshape(
        batch_size, video_token_num, num_heads, hidden_dim
    )

    if seq_len == video_token_num:
        return video_tensor
    return torch.cat([video_tensor, tensor[:, video_token_num:, :, :]], dim=1)


def gen_log_mask_shrinked(
    query,
    s,
    video_token_num,
    num_frame,
    block_size=64,
    sparse_type="tra",
    decay_factor=0.5,
    model_type=None,
    mask_strategy=None,
    frame_h=None,
    frame_w=None,
    num_heads=None,
    layout_info=None,
    key=None,
):
    token_per_frame = video_token_num // num_frame
    video_text_border = _ceil_div(video_token_num, block_size)
    num_blocks = _ceil_div(s, block_size)

    col_indices = torch.arange(0, token_per_frame, device=query.device).view(1, -1)
    row_indices = torch.arange(0, token_per_frame, device=query.device).view(-1, 1)

    if layout_info is not None:
        row_y = layout_info["row_y"]
        row_x = layout_info["row_x"]
        col_y = row_y.transpose(0, 1)
        col_x = row_x.transpose(0, 1)
    else:
        row_y = row_x = col_y = col_x = None

    entropy = None
    if (
        mask_strategy is not None
        and isinstance(mask_strategy, SpatioEntropyMaskStrategy)
        and mask_strategy.enable_entropy
    ):
        entropy = EntropyCache.get_entropy(query, num_frame, token_per_frame)
        # Reorder cached entropy (original frame-major order) to match layout
        # token order (spatial-tile-major).  Without this, entropy-based
        # radius/distance lookups use the wrong token's entropy value.
        if entropy is not None and layout_info is not None:
            H = entropy.shape[0]
            ent_3d = entropy.view(H, num_frame, token_per_frame)
            ent_3d = ent_3d[:, :, layout_info["layout_to_orig"]]
            entropy = ent_3d.reshape(H, -1)
    local_mask_buffer = torch.empty(
        (token_per_frame, token_per_frame), device=query.device, dtype=torch.bool
    )
    max_all_length = ((token_per_frame - 1) // block_size + 2) * block_size
    padded_local_mask_buffer = torch.zeros(
        (max_all_length, max_all_length), device=query.device, dtype=torch.bool
    )

    def _build_single_mask(head_idx=None):
        mask = torch.zeros(
            (num_blocks, num_blocks), device=query.device, dtype=torch.bool
        )
        mask[video_text_border:] = True
        mask[:, video_text_border:] = True

        for i in range(num_frame):
            for j in range(num_frame):
                if j == 0 and model_type == "wan":
                    local_mask_buffer.fill_(True)
                elif mask_strategy is not None:
                    distance = mask_strategy.compute_distance(
                        row_indices,
                        col_indices,
                        i,
                        j,
                        token_per_frame,
                        entropy=entropy,
                        frame_h=frame_h,
                        frame_w=frame_w,
                        head_idx=head_idx,
                        row_y=row_y,
                        row_x=row_x,
                        col_y=col_y,
                        col_x=col_x,
                    )
                    threshold = mask_strategy.compute_threshold(
                        i,
                        j,
                        token_per_frame,
                        num_frame,
                        decay_factor,
                        block_size,
                        model_type,
                        entropy=entropy,
                        frame_h=frame_h,
                        frame_w=frame_w,
                        head_idx=head_idx,
                        token_indices=row_indices,
                    )
                    torch.le(distance, threshold, out=local_mask_buffer)
                else:
                    if layout_info is not None:
                        distance = torch.sqrt(
                            (row_y - col_y) ** 2 + (row_x - col_x) ** 2
                        )
                    else:
                        distance = torch.abs(col_indices - row_indices)
                    threshold = get_window_width(
                        i,
                        j,
                        token_per_frame,
                        sparse_type,
                        num_frame,
                        decay_factor=decay_factor,
                        block_size=block_size,
                        model_type=model_type,
                    )
                    # When using spatial distances (layout_info is not None),
                    # scale the threshold from 1D sequence range down to 2D
                    # grid range.  get_window_width produces thresholds
                    # designed for 1D distances [0, token_per_frame-1], but
                    # spatial distances max at ≈ sqrt((H-1)²+(W-1)²).
                    if (
                        layout_info is not None
                        and threshold < token_per_frame
                        and frame_h
                        and frame_w
                    ):
                        max_1d = float(token_per_frame - 1)
                        max_2d = math.sqrt((frame_h - 1) ** 2 + (frame_w - 1) ** 2)
                        threshold = threshold * (max_2d / max_1d)
                    torch.le(distance, threshold, out=local_mask_buffer)
                    split_mask = get_diagonal_split_mask(
                        i, j, token_per_frame, sparse_type, query
                    )
                    local_mask_buffer.logical_and_(split_mask)

                remainder_row = (i * token_per_frame) % block_size
                remainder_col = (j * token_per_frame) % block_size
                all_length_row = (
                    remainder_row
                    + ((token_per_frame - 1) // block_size + 1) * block_size
                )
                all_length_col = (
                    remainder_col
                    + ((token_per_frame - 1) // block_size + 1) * block_size
                )

                padded_local_mask_buffer.zero_()
                padded_local_mask_buffer[
                    remainder_row : remainder_row + token_per_frame,
                    remainder_col : remainder_col + token_per_frame,
                ] = local_mask_buffer

                block_mask = shrinkMaskStrict(
                    padded_local_mask_buffer[:all_length_row, :all_length_col],
                    block_size=block_size,
                )

                # Same spatial block attends to itself across frames
                if mask_strategy is not None:
                    diag_len = min(block_mask.shape[0], block_mask.shape[1])
                    if diag_len > 0:
                        block_mask[
                            torch.arange(diag_len, device=query.device),
                            torch.arange(diag_len, device=query.device),
                        ] = True
                block_row_start = (i * token_per_frame) // block_size
                block_col_start = (j * token_per_frame) // block_size
                block_row_end = min(block_row_start + block_mask.shape[0], num_blocks)
                block_col_end = min(block_col_start + block_mask.shape[1], num_blocks)
                mask[
                    block_row_start:block_row_end, block_col_start:block_col_end
                ].logical_or_(
                    block_mask[
                        : block_row_end - block_row_start,
                        : block_col_end - block_col_start,
                    ]
                )
        # Enforce block-level diagonal on the assembled mask:
        # each block attends to itself (self-position attention).
        diag_len = min(mask.shape[0], mask.shape[1])
        if diag_len > 0:
            mask[
                torch.arange(diag_len, device=query.device),
                torch.arange(diag_len, device=query.device),
            ] = True
        return mask

    if mask_strategy is not None and num_heads is not None:
        head_masks = []
        for h in range(num_heads):
            head_masks.append(_build_single_mask(head_idx=h))
        final_log_mask = torch.stack(head_masks, dim=0)
        sparsity_val = 1 - final_log_mask.float().sum() / final_log_mask.numel()
        MaskMap._mask_sparsity = float(sparsity_val)
        print(f"per-head mask sparsity: {sparsity_val:.4f}")
    else:
        final_log_mask = _build_single_mask(head_idx=None)
        sparsity_val = 1 - final_log_mask.sum() / final_log_mask.numel()
        MaskMap._mask_sparsity = float(sparsity_val)
        print(f"mask sparsity: {sparsity_val}")
    return final_log_mask


class MaskMap:
    _log_mask = {}  # layer_idx -> mask, one per layer for per-layer entropy
    _mask_sparsity = None

    def __init__(
        self,
        video_token_num=25440,
        num_frame=16,
        mask_strategy=None,
        frame_h=None,
        frame_w=None,
        per_head=False,
        layout_mode=None,
        layout_block_size=128,
    ):
        self.video_token_num = video_token_num
        self.num_frame = num_frame
        self.mask_strategy = mask_strategy
        self.frame_h = frame_h
        self.frame_w = frame_w
        self.per_head = per_head
        self.layout_mode = layout_mode
        self.layout_block_size = layout_block_size
        self._layout_cache = {}

    def get_layout_info(self, device):
        if self.mask_strategy is None:
            return None
        if self.layout_mode != "spatial_tile":
            return None
        if self.frame_h is None or self.frame_w is None:
            return None

        cache_key = (str(device), self.layout_block_size)
        if cache_key not in self._layout_cache:
            layout_info = build_spatial_tile_layout(
                self.frame_h, self.frame_w, self.layout_block_size, device
            )
            if layout_info is None:
                logger.warning(
                    "Spatial tile layout unavailable for frame %dx%d with block_size=%d; falling back to original order",
                    self.frame_h,
                    self.frame_w,
                    self.layout_block_size,
                )
            else:
                logger.info(
                    "Using spatial tile layout for mask/order: tile=%dx%d, frame=%dx%d, block_size=%d",
                    layout_info["tile_h"],
                    layout_info["tile_w"],
                    self.frame_h,
                    self.frame_w,
                    self.layout_block_size,
                )
            self._layout_cache[cache_key] = layout_info
        return self._layout_cache[cache_key]

    def queryLogMask(
        self,
        query,
        sparse_type,
        block_size=64,
        decay_factor=0.5,
        model_type=None,
        key=None,
    ):
        layer = EntropyCache._context_layer
        if layer is None:
            layer = -1  # fallback key when context not set
        if layer not in MaskMap._log_mask:
            mask = _try_build_cuda_mask(
                query, self, sparse_type, block_size, decay_factor, model_type
            )
            if mask is None:
                seq_len = query.shape[1]
                num_heads = (
                    query.shape[2]
                    if (self.mask_strategy is not None and self.per_head)
                    else None
                )
                mask = gen_log_mask_shrinked(
                    query,
                    seq_len,
                    self.video_token_num,
                    self.num_frame,
                    sparse_type=sparse_type,
                    decay_factor=decay_factor,
                    model_type=model_type,
                    block_size=block_size,
                    mask_strategy=self.mask_strategy,
                    frame_h=self.frame_h,
                    frame_w=self.frame_w,
                    num_heads=num_heads,
                    layout_info=self.get_layout_info(query.device),
                    key=key,
                )
            MaskMap._log_mask[layer] = mask
        return MaskMap._log_mask[layer]


def _try_build_cuda_mask(
    query, mask_map, sparse_type, block_size, decay_factor, model_type
):
    """Try to build spatio-entropy mask via CUDA kernel. Returns None if unavailable."""
    if sparse_type != "tra":
        return None
    ms = mask_map.mask_strategy
    if ms is None or not isinstance(ms, SpatioEntropyMaskStrategy):
        return None
    if not ms.enable_entropy:
        return None
    try:
        from ..mask_kernel import is_available, build_spatio_entropy_mask_cuda

        if not is_available():
            return None
    except ImportError:
        return None

    token_per_frame = mask_map.video_token_num // mask_map.num_frame
    entropy = EntropyCache.get_entropy(query, mask_map.num_frame, token_per_frame)
    if entropy is None:
        return None
    if not hasattr(_try_build_cuda_mask, "_logged"):
        _try_build_cuda_mask._logged = True
        print(
            f"[Mask] CUDA kernel ENABLED (model={model_type}, block={block_size}, tokens={mask_map.video_token_num})",
            flush=True,
        )

    video_text_border = _ceil_div(mask_map.video_token_num, block_size)
    per_head = mask_map.per_head
    layout_info = mask_map.get_layout_info(query.device)
    if block_size > 128:
        return None

    try:
        return build_spatio_entropy_mask_cuda(
            entropy=entropy,
            mask_strategy=ms,
            num_frame=mask_map.num_frame,
            token_per_frame=token_per_frame,
            block_size=block_size,
            video_token_num=mask_map.video_token_num,
            video_text_border=video_text_border,
            seq_len=query.shape[1],
            per_head=per_head,
            decay_factor=decay_factor,
            spatial_weight=getattr(ms, "spatial_weight", 1.0),
            entropy_weight=getattr(ms, "entropy_weight", 0.0),
            frame_h=mask_map.frame_h,
            frame_w=mask_map.frame_w,
            model_type=model_type,
            layout_info=layout_info,
        )
    except Exception as e:
        logger.warning("CUDA mask failed, falling back to Python: %s", e)
        return None
