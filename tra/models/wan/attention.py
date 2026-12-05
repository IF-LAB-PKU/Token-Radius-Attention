from typing import Optional, Tuple

import torch
import torch.nn.functional as F
import torch.distributed as dist
from diffusers.models.attention_dispatch import dispatch_attention_fn
from diffusers.models.transformers.transformer_wan import (
    WanAttention,
    _get_added_kv_projections,
    _get_qkv_projections,
)
from einops import rearrange
from torch.nn.attention import SDPBackend, sdpa_kernel

from ...attn_mask import (
    EntropyCache,
    token_radius_attention,
    resolve_numeral_timestep,
    should_compute_entropy_on_final_dense_step,
)

try:
    from xfuser.core.distributed import get_ulysses_parallel_world_size
    from xfuser.model_executor.layers.usp import (
        _ft_c_input_all_to_all,
        _ft_c_output_all_to_all,
    )
except Exception:
    get_ulysses_parallel_world_size = None
    _ft_c_input_all_to_all = None
    _ft_c_output_all_to_all = None


class WanSparseAttnProcessor:
    _attention_backend = None
    mask_map = None
    dense_timestep = 0
    dense_block = 0
    decay_factor = 1.0
    block_size = 64
    dense_block_size = None
    sparse_type = "tra"

    def __init__(self, layer_idx: int):
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(
                "WanAttnProcessor requires PyTorch 2.0. To use it, please upgrade PyTorch to version 2.0 or higher."
            )
        self.layer_idx = layer_idx
        self.use_sp = False

        if (
            dist.is_initialized()
            and get_ulysses_parallel_world_size is not None
            and get_ulysses_parallel_world_size() > 1
        ):
            self.use_sp = True

    def __call__(
        self,
        attn: "WanAttention",
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        numeral_timestep: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        numeral_timestep = resolve_numeral_timestep(numeral_timestep)
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if rotary_emb is not None:

            def apply_rotary_emb(
                hidden_states: torch.Tensor,
                freqs_cos: torch.Tensor,
                freqs_sin: torch.Tensor,
            ):
                x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
                cos = freqs_cos[..., 0::2]
                sin = freqs_sin[..., 1::2]
                out = torch.empty_like(hidden_states)
                out[..., 0::2] = x1 * cos - x2 * sin
                out[..., 1::2] = x1 * sin + x2 * cos
                return out.type_as(hidden_states)

            query = apply_rotary_emb(query, *rotary_emb)
            key = apply_rotary_emb(key, *rotary_emb)

        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(
                attn, encoder_hidden_states_img
            )
            key_img = attn.norm_added_k(key_img)
            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))
            hidden_states_img = dispatch_attention_fn(
                query,
                key_img,
                value_img,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
                backend=self._attention_backend,
            )
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        if attn.cross_attention_dim_head is not None:
            with sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
                hidden_states = F.scaled_dot_product_attention(
                    query, key, value, dropout_p=0.0, is_causal=False
                )
        else:
            batch_size = query.shape[0]
            EntropyCache.set_context(numeral_timestep, self.layer_idx)

            if self.use_sp:
                if _ft_c_input_all_to_all is None or _ft_c_output_all_to_all is None:
                    raise RuntimeError("xfuser all_to_all helpers are not available")
                query = rearrange(query, "b s h d -> b h s d").contiguous()
                key = rearrange(key, "b s h d -> b h s d").contiguous()
                value = rearrange(value, "b s h d -> b h s d").contiguous()
                query = _ft_c_input_all_to_all(query)
                key = _ft_c_input_all_to_all(key)
                value = _ft_c_input_all_to_all(value)
                query = rearrange(query, "b h s d -> (b s) h d").contiguous()
                key = rearrange(key, "b h s d -> (b s) h d").contiguous()
                value = rearrange(value, "b h s d -> (b s) h d").contiguous()
            else:
                query = rearrange(query, "b s h d -> (b s) h d")
                key = rearrange(key, "b s h d -> (b s) h d")
                value = rearrange(value, "b s h d -> (b s) h d")

            merge_entropy = (
                self.mask_map is not None
                and self.mask_map.mask_strategy is not None
                and should_compute_entropy_on_final_dense_step(
                    numeral_timestep, self.dense_timestep
                )
                and getattr(self.mask_map.mask_strategy, "enable_entropy", True)
            )

            if (
                numeral_timestep < self.dense_timestep
                or self.layer_idx < self.dense_block
                or self.sparse_type == "dense"
            ):
                if merge_entropy:
                    EntropyCache.set_context(numeral_timestep, self.layer_idx)
                hidden_states = token_radius_attention(
                    query=query,
                    key=key,
                    value=value,
                    mask_map=self.mask_map,
                    sparsity_type="dense",
                    block_size=self.block_size,
                    decay_factor=self.decay_factor,
                    model_type="wan",
                    pre_defined_mask=None,
                    batch_size=batch_size,
                    dense_block_size=self.dense_block_size,
                    numeral_timestep=numeral_timestep,
                    layer_idx=self.layer_idx,
                    compute_entropy=merge_entropy,
                )
                if (
                    self.mask_map is not None
                    and self.mask_map.mask_strategy is not None
                    and should_compute_entropy_on_final_dense_step(
                        numeral_timestep, self.dense_timestep
                    )
                    and getattr(self.mask_map.mask_strategy, "enable_entropy", True)
                    and not merge_entropy
                ):
                    EntropyCache.set_context(numeral_timestep, self.layer_idx)
                    EntropyCache.get_entropy(
                        query.reshape(batch_size, -1, *query.shape[1:]),
                        self.mask_map.num_frame,
                        self.mask_map.video_token_num // self.mask_map.num_frame,
                        key=key.reshape(batch_size, -1, *key.shape[1:]),
                    )
            else:
                hidden_states = token_radius_attention(
                    query=query,
                    key=key,
                    value=value,
                    mask_map=self.mask_map,
                    sparsity_type=self.sparse_type,
                    block_size=self.block_size,
                    decay_factor=self.decay_factor,
                    model_type="wan",
                    pre_defined_mask=None,
                    batch_size=batch_size,
                    dense_block_size=self.dense_block_size,
                    numeral_timestep=numeral_timestep,
                    layer_idx=self.layer_idx,
                )

            if self.use_sp:
                hidden_states = rearrange(
                    hidden_states.contiguous(), "(b s) h d -> b h s d", b=batch_size
                ).contiguous()
                hidden_states = _ft_c_output_all_to_all(hidden_states)
                hidden_states = rearrange(
                    hidden_states, "b h s d -> b s h d", b=batch_size
                ).contiguous()
            else:
                hidden_states = rearrange(
                    hidden_states, "(b s) h d -> b s h d", b=batch_size
                )

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)
        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states
