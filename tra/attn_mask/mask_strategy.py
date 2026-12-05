import logging
import math

import torch


logger = logging.getLogger(__name__)


def get_window_width(
    i,
    j,
    token_per_frame,
    sparse_type,
    num_frame,
    decay_factor=1,
    block_size=64,
    model_type=None,
):
    from .state import _normalize_attention_mode

    sparse_type = _normalize_attention_mode(sparse_type)
    if sparse_type != "tra":
        raise ValueError(f"Unsupported sparse_type: {sparse_type}")
    dist = abs(i - j)
    if model_type == "wan":
        if dist < 1:
            return token_per_frame
        if dist == 1:
            return token_per_frame
    elif model_type == "hunyuan":
        if dist <= 1:
            return token_per_frame
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    group = dist.bit_length()
    decay_length = 2 ** token_per_frame.bit_length() / 2**group * decay_factor
    threshold = block_size
    if decay_length >= threshold:
        return decay_length
    return threshold


class MaskStrategy:
    """基类：distance < threshold 判定框架，默认行为等价原始逻辑"""

    def compute_distance(
        self, row_indices, col_indices, frame_i, frame_j, token_per_frame, **kwargs
    ):
        return torch.abs(col_indices - row_indices).float()

    def compute_threshold(
        self,
        frame_i,
        frame_j,
        token_per_frame,
        num_frame,
        decay_factor,
        block_size,
        model_type,
        **kwargs,
    ):
        return get_window_width(
            frame_i,
            frame_j,
            token_per_frame,
            "tra",
            num_frame,
            decay_factor,
            block_size,
            model_type,
        )


class SpatioEntropyMaskStrategy(MaskStrategy):
    """Map per-token entropy to spatial radii, then decay radii across frames."""

    def __init__(
        self,
        *,
        lut,
        spatial_weight=1.0,
        entropy_weight=0.0,
        initial_radius=None,
        lut_radius_scale=1.0,
    ):
        self.spatial_weight = spatial_weight
        self.entropy_weight = entropy_weight
        self.initial_radius = initial_radius
        self.enable_entropy = True
        self.lut_radius_scale = float(lut_radius_scale)
        if self.lut_radius_scale <= 0:
            raise ValueError("radius_scale must be positive")
        self._lut_edges = lut["ENTROPY_EDGES"]
        radii = lut["ENTROPY_RADII"]
        self._shared_lut = not isinstance(radii[0], (tuple, list))
        self._lut_radii = self._scale_lut_radii(radii)
        self._lut_kratio = lut.get("ENTROPY_KRATIO")
        self._lut_kratio_edges = lut.get("KRATIO_EDGES")
        self._lut_kratio_radii = (
            self._scale_lut_radii(lut["KRATIO_RADII"])
            if "KRATIO_RADII" in lut
            else None
        )

    def _scale_lut_radii(self, radii):
        if isinstance(radii[0], (list, tuple)):
            return [self._scale_lut_radii(row) for row in radii]
        return [float(value) * self.lut_radius_scale for value in radii]

    def _get_entropy_val(
        self, entropy, head_idx, frame_idx, token_per_frame, token_indices=None
    ):
        offset = frame_idx * token_per_frame
        if token_indices is not None:
            global_indices = offset + token_indices
            if head_idx is not None:
                return entropy[head_idx, global_indices]
            return entropy[:, global_indices].mean(dim=0)
        if head_idx is not None:
            return entropy[head_idx, offset : offset + token_per_frame].mean()
        return entropy[:, offset : offset + token_per_frame].mean()

    def compute_distance(
        self,
        row_indices,
        col_indices,
        frame_i,
        frame_j,
        token_per_frame,
        entropy=None,
        frame_h=None,
        frame_w=None,
        head_idx=None,
        row_y=None,
        row_x=None,
        col_y=None,
        col_x=None,
        **kwargs,
    ):
        if row_y is None or row_x is None or col_y is None or col_x is None:
            if frame_w is None:
                return torch.abs(col_indices - row_indices).float()
            row_y = (row_indices // frame_w).float()
            row_x = (row_indices % frame_w).float()
            col_y = (col_indices // frame_w).float()
            col_x = (col_indices % frame_w).float()
        euclidean = torch.sqrt(
            torch.abs(row_y - col_y) ** 2 + torch.abs(row_x - col_x) ** 2
        )
        dist = self.spatial_weight * euclidean

        if entropy is not None:
            entropy_row = self._get_entropy_val(
                entropy, head_idx, frame_i, token_per_frame, token_indices=row_indices
            )
            entropy_col = self._get_entropy_val(
                entropy, head_idx, frame_j, token_per_frame, token_indices=col_indices
            )
            entropy_dist = torch.abs(entropy_row - entropy_col)
            dist = dist + self.entropy_weight * entropy_dist
        return dist

    def _get_decayed_radius(
        self,
        frame_i,
        frame_j,
        frame_h,
        frame_w,
        decay_factor,
        block_size,
        initial_radius=None,
        head_idx=None,
    ):
        dist = abs(frame_i - frame_j)

        if initial_radius is not None:
            radius = initial_radius
        elif self.initial_radius is not None:
            radius = self.initial_radius
        else:
            radius = (
                math.sqrt((frame_h - 1) ** 2 + (frame_w - 1) ** 2)
                if (frame_h and frame_w)
                else block_size
            )
        if dist <= 1:
            if torch.is_tensor(radius):
                return torch.clamp(radius, min=1.0)
            return max(radius, 1.0)
        group = dist.bit_length()
        decayed = radius / (2 ** (group - 1)) * decay_factor
        if torch.is_tensor(decayed):
            decayed = torch.minimum(decayed, radius)
            return torch.maximum(
                decayed, torch.tensor(1.0, device=decayed.device, dtype=decayed.dtype)
            )
        decayed = min(decayed, radius)
        return max(decayed, 1.0)

    def _lookup_radius(self, entropy_val, head_idx, device, dtype):
        """Look up radius from the entropy-radius LUT (per-head or shared)."""
        if self._lut_edges is None or self._lut_radii is None:
            return None
        edges = torch.tensor(self._lut_edges, device=device, dtype=dtype)
        if self._shared_lut:
            radii_vals = self._lut_radii
        else:
            h = 0 if head_idx is None else min(head_idx, len(self._lut_radii) - 1)
            radii_vals = self._lut_radii[h]
        radii = torch.tensor(radii_vals, device=device, dtype=dtype)
        bin_ids = torch.bucketize(entropy_val, edges)
        bin_ids = bin_ids.clamp(max=len(radii) - 1)
        return radii[bin_ids]

    def _lookup_kratio(self, entropy_val, head_idx, device, dtype):
        """Look up k_ratio from the entropy-kratio LUT (per-head or shared)."""
        if self._lut_edges is None or self._lut_kratio is None:
            return None
        edges = torch.tensor(self._lut_edges, device=device, dtype=dtype)
        if self._shared_lut:
            kratio_vals = self._lut_kratio
        else:
            h = 0 if head_idx is None else min(head_idx, len(self._lut_kratio) - 1)
            kratio_vals = self._lut_kratio[h]
        kratios = torch.tensor(kratio_vals, device=device, dtype=dtype)
        bin_ids = torch.bucketize(entropy_val, edges)
        bin_ids = bin_ids.clamp(max=len(kratios) - 1)
        return kratios[bin_ids]

    def _lookup_radius_from_kratio(self, k_ratio, device, dtype):
        """Look up radius from the shared k_ratio→radius LUT (all heads same)."""
        if self._lut_kratio_edges is None or self._lut_kratio_radii is None:
            return None
        edges = torch.tensor(self._lut_kratio_edges, device=device, dtype=dtype)
        radii = torch.tensor(self._lut_kratio_radii, device=device, dtype=dtype)
        bin_ids = torch.bucketize(k_ratio, edges)
        bin_ids = bin_ids.clamp(max=len(radii) - 1)
        return radii[bin_ids]

    def compute_threshold(
        self,
        frame_i,
        frame_j,
        token_per_frame,
        num_frame,
        decay_factor,
        block_size,
        model_type,
        entropy=None,
        frame_h=None,
        frame_w=None,
        head_idx=None,
        token_indices=None,
        **kwargs,
    ):
        initial_radius = None
        if entropy is not None:
            token_entropy = self._get_entropy_val(
                entropy, head_idx, frame_i, token_per_frame, token_indices=token_indices
            )
            if self._lut_kratio_radii is not None and self._lut_kratio is not None:
                # Two-step: entropy → k_ratio (shared LUT) → radius (KRATIO_RADII, simulated mask)
                k_ratio = self._lookup_kratio(
                    token_entropy, head_idx, token_entropy.device, token_entropy.dtype
                )
                if k_ratio is not None:
                    initial_radius = self._lookup_radius_from_kratio(
                        k_ratio, token_entropy.device, token_entropy.dtype
                    )
            else:
                # Fallback: entropy → radius directly
                initial_radius = self._lookup_radius(
                    token_entropy, head_idx, token_entropy.device, token_entropy.dtype
                )
        base = self._get_decayed_radius(
            frame_i,
            frame_j,
            frame_h,
            frame_w,
            decay_factor,
            block_size,
            initial_radius=initial_radius,
            head_idx=head_idx,
        )
        return base
