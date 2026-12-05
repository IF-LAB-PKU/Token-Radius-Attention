import logging
import os
from contextlib import nullcontext

import torch
import torch.nn.functional as F

from einops import rearrange

from .mask_gen import apply_video_layout
from .utils import (
    _ceil_div,
    get_indptr_from_mask,
    get_indices_from_mask,
)
from .entropy import EntropyCache
import flashinfer
from .state import _normalize_attention_mode
from .flashinfer_patch import apply_flashinfer_patch, flashinfer_patch_enabled

logger = logging.getLogger(__name__)
_fi_patch_ctx = None  # flashinfer_patch_enabled context manager, lazy-loaded
_fi_wrapper_cache: dict = {"device": None, "workspace": None, "wrappers": {}}
_fi_wrapper_cache_max_entries = int(os.environ.get("FLASHINFER_PLAN_CACHE_SIZE", "1"))


def configure_flashinfer_plan_cache_size(max_entries=None):
    """Set the bounded per-layer VariableBlockSparse plan cache at runtime."""
    global _fi_wrapper_cache_max_entries
    if max_entries is None:
        max_entries = os.environ.get("FLASHINFER_PLAN_CACHE_SIZE", "1")
    _fi_wrapper_cache_max_entries = max(1, int(max_entries))
    return _fi_wrapper_cache_max_entries


# Opt-in diagnostic: dense-attention probability mass reachable through the actual
# FlashInfer block mask, measured after layout reorder.
def _plan_context():
    global _fi_patch_ctx
    if _fi_patch_ctx is None:
        _fi_patch_ctx = (
            flashinfer_patch_enabled
            if apply_flashinfer_patch(logger=logger)
            else nullcontext
        )
    return _fi_patch_ctx()


def FlashInferBackend(
    query, key, value, mask_map=None, pre_defined_mask=None, bsr_wrapper=None
):

    batch_size = query.shape[0]
    video_token_num = (
        query.shape[1] if pre_defined_mask is None else mask_map.video_token_num
    )
    query_shd = rearrange(query, "b s h d -> (b s) h d")
    key_shd = rearrange(key, "b s h d -> (b s) h d")
    value_shd = rearrange(value, "b s h d -> (b s) h d")

    if pre_defined_mask is not None:
        video_video_o, video_video_o_lse = bsr_wrapper.run(
            query_shd[:video_token_num, :, :],
            key_shd[:video_token_num, :, :],
            value_shd[:video_token_num, :, :],
            return_lse=True,
        )
        video_text_o, video_text_o_lse = flashinfer.single_prefill_with_kv_cache(
            q=query_shd[:video_token_num, :, :],
            k=key_shd[video_token_num:, :, :],
            v=value_shd[video_token_num:, :, :],
            causal=False,
            return_lse=True,
            custom_mask=pre_defined_mask[:video_token_num, video_token_num:],
        )
        o_video, _ = flashinfer.merge_state(
            v_a=video_video_o,
            s_a=video_video_o_lse,
            v_b=video_text_o,
            s_b=video_text_o_lse,
        )

        o_text = flashinfer.single_prefill_with_kv_cache(
            q=query_shd[video_token_num:, :, :],
            k=key_shd,
            v=value_shd,
            causal=False,
            return_lse=False,
            custom_mask=pre_defined_mask[video_token_num:, :],
        )

        output = torch.cat([o_video, o_text], dim=0)
        return rearrange(output, "(b s) h d -> b s (h d)", b=batch_size)

    o = bsr_wrapper.run(
        query_shd[:video_token_num, :, :],
        key_shd[:video_token_num, :, :],
        value_shd[:video_token_num, :, :],
    )
    return rearrange(o, "(b s) h d -> b s (h d)", b=batch_size)


def token_radius_attention(
    query,
    key,
    value,
    mask_map=None,
    sparsity_type="tra",
    block_size=64,
    decay_factor=1,
    model_type=None,
    pre_defined_mask=None,
    batch_size=None,
    dense_block_size=None,
    numeral_timestep=None,
    layer_idx=None,
    compute_entropy=False,
    dense_force_flashinfer=False,
    dense_use_sdpa=False,
):

    sparsity_type = _normalize_attention_mode(sparsity_type)
    if query.dim() == 3:
        if batch_size is None:
            raise ValueError(
                "token_radius_attention requires batch_size when query is 3-D"
            )
        total_seq = query.shape[0]
        seq_len = total_seq // batch_size
        num_head = query.shape[1]
        hidden_dim = query.shape[2]
        query = query.view(batch_size, seq_len, num_head, hidden_dim)
        key = key.view(batch_size, seq_len, num_head, hidden_dim)
        value = value.view(batch_size, seq_len, num_head, hidden_dim)
    else:
        batch_size, seq_len, num_head, hidden_dim = query.shape

    effective_block_size = (
        dense_block_size
        if (sparsity_type == "dense" and dense_block_size is not None)
        else block_size
    )

    layout_info = (
        mask_map.get_layout_info(query.device) if mask_map is not None else None
    )
    if layout_info is not None and sparsity_type != "dense":
        query = apply_video_layout(
            query,
            mask_map.video_token_num,
            mask_map.num_frame,
            layout_info,
            inverse=False,
        )
        key = apply_video_layout(
            key,
            mask_map.video_token_num,
            mask_map.num_frame,
            layout_info,
            inverse=False,
        )
        value = apply_video_layout(
            value,
            mask_map.video_token_num,
            mask_map.num_frame,
            layout_info,
            inverse=False,
        )

    original_video_token_num = (
        mask_map.video_token_num if mask_map is not None else seq_len
    )
    attention_video_token_num = original_video_token_num

    if sparsity_type == "dense":
        query_shd = rearrange(query, "b s h d -> (b s) h d")
        key_shd = rearrange(key, "b s h d -> (b s) h d")
        value_shd = rearrange(value, "b s h d -> (b s) h d")
        total_seq_len = query_shd.shape[
            0
        ]  # actual seq len (may include text for MMDiT)

        do_merge = (
            compute_entropy
            and layer_idx is not None
            and layer_idx not in EntropyCache._entropy
        )
        use_flashinfer_dense = (
            dense_force_flashinfer
            and flashinfer is not None
            and pre_defined_mask is not None
        )
        if do_merge:
            from flash_attn.flash_attn_interface import flash_attn_func_with_entropy

            if not hasattr(token_radius_attention, "_entropy_kernel_logged"):
                token_radius_attention._entropy_kernel_logged = True
                print(
                    f"[Entropy] flash_attn_func_with_entropy (fast path) at layer={layer_idx}",
                    flush=True,
                )
            q_nhd = query[:, :total_seq_len, :, :].contiguous()
            k_nhd = key[:, :total_seq_len, :, :].contiguous()
            v_nhd = value[:, :total_seq_len, :, :].contiguous()
            o_nhd, ent = flash_attn_func_with_entropy(q_nhd, k_nhd, v_nhd)
            EntropyCache._entropy[layer_idx] = ent[0].float()
            # flash_attn_func_with_entropy already returns (B, S, H, D), the same
            # layout expected by the dense SDPA branch below.  Transposing S/H here
            # corrupts the final dense denoising step when reshaped as (B, S, H*D).
            o = o_nhd
        elif use_flashinfer_dense:
            # Trim to valid tokens (prefix mask) and use FlashInfer for speed
            dense_mask = pre_defined_mask[0].to(torch.bool)
            dense_seq_len = int(dense_mask.sum().item())
            if (
                dense_seq_len > 0
                and dense_seq_len <= total_seq_len
                and bool(dense_mask[:dense_seq_len].all().item())
                and not bool(dense_mask[dense_seq_len:].any().item())
            ):
                q_valid = query[:, :dense_seq_len, :, :].contiguous()
                k_valid = key[:, :dense_seq_len, :, :].contiguous()
                v_valid = value[:, :dense_seq_len, :, :].contiguous()
                o_valid = flashinfer.single_prefill_with_kv_cache(
                    q=rearrange(q_valid, "b s h d -> (b s) h d"),
                    k=rearrange(k_valid, "b s h d -> (b s) h d"),
                    v=rearrange(v_valid, "b s h d -> (b s) h d"),
                    causal=False,
                    return_lse=False,
                )
                o = rearrange(o_valid, "(b s) h d -> b s h d", b=batch_size)
                pad_seq_len = total_seq_len - dense_seq_len
                if pad_seq_len > 0:
                    o = torch.cat(
                        [o, o.new_zeros(batch_size, pad_seq_len, num_head, hidden_dim)],
                        dim=1,
                    )
            else:
                # Non-prefix masks: fall back to SDPA
                q_sdpa = query[:, :total_seq_len, :, :].transpose(1, 2)
                k_sdpa = key[:, :total_seq_len, :, :].transpose(1, 2)
                v_sdpa = value[:, :total_seq_len, :, :].transpose(1, 2)
                o = F.scaled_dot_product_attention(
                    q_sdpa, k_sdpa, v_sdpa, dropout_p=0.0, is_causal=False
                )
                o = o.transpose(1, 2)
        else:
            q_sdpa = query[:, :total_seq_len, :, :].transpose(1, 2)
            k_sdpa = key[:, :total_seq_len, :, :].transpose(1, 2)
            v_sdpa = value[:, :total_seq_len, :, :].transpose(1, 2)
            o = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa, dropout_p=0.0, is_causal=False
            )
            o = o.transpose(1, 2)  # (b, vs, h, d)
        output = o.reshape(batch_size, total_seq_len, num_head * hidden_dim)

        output = output.reshape(batch_size, output.shape[1], num_head, hidden_dim)
        if layout_info is not None and sparsity_type != "dense":
            output = apply_video_layout(
                output,
                original_video_token_num,
                mask_map.num_frame,
                layout_info,
                inverse=True,
            )
        out_s = output.shape[1]  # keep full output (may include text for MMDiT)
        output = output[:, :out_s, :, :].reshape(
            batch_size, out_s, num_head * hidden_dim
        )
        if output.dim() == 3:
            if output.shape[1] == num_head and output.shape[2] == hidden_dim:
                return output
            if output.shape[1] == out_s and output.shape[2] == num_head * hidden_dim:
                return rearrange(
                    output,
                    "b s (h d) -> (b s) h d",
                    b=batch_size,
                    h=num_head,
                    d=hidden_dim,
                )
        raise RuntimeError(f"Unexpected dense output shape: {output.shape}")

    if mask_map:
        video_mask = mask_map.queryLogMask(
            query,
            sparsity_type,
            block_size=block_size,
            decay_factor=decay_factor,
            model_type=model_type,
            key=key,
        )
    else:
        video_mask = None

    if video_mask.dim() == 3:
        # Per-head masks with VariableBlockSparseAttentionWrapper.
        num_vblocks = _ceil_div(original_video_token_num, effective_block_size)
        video_token_num = original_video_token_num

        last_block_sz = (
            original_video_token_num - (num_vblocks - 1) * effective_block_size
        )
        block_row_sz = torch.full(
            (num_head, num_vblocks),
            effective_block_size,
            dtype=torch.int32,
            device=query.device,
        )
        if last_block_sz != effective_block_size:
            block_row_sz[:, -1] = last_block_sz
        block_col_sz = block_row_sz

        block_mask_map = video_mask[:, :num_vblocks, :num_vblocks]

        q_hnd = rearrange(query, "b s h d -> (b h) s d").contiguous()
        k_hnd = rearrange(key, "b s h d -> (b h) s d").contiguous()
        v_hnd = rearrange(value, "b s h d -> (b h) s d").contiguous()
        total_heads = batch_size * num_head

        if batch_size > 1:
            block_mask_map = (
                block_mask_map.unsqueeze(0)
                .expand(batch_size, -1, -1, -1)
                .reshape(total_heads, num_vblocks, num_vblocks)
                .contiguous()
            )
            block_row_sz = (
                block_row_sz.unsqueeze(0)
                .expand(batch_size, -1, -1)
                .reshape(total_heads, num_vblocks)
                .contiguous()
            )
            block_col_sz = (
                block_col_sz.unsqueeze(0)
                .expand(batch_size, -1, -1)
                .reshape(total_heads, num_vblocks)
                .contiguous()
            )
        # A VariableBlockSparse plan owns expanded KV-index tensors.  At 720p
        # each plan is ~2.4 GiB, so retaining one plan per Transformer layer
        # exhausts H200 memory during the first sparse step.  Keep only a
        # bounded recent plan and evict it *before* allocating the next one.
        # Set FLASHINFER_PLAN_CACHE_SIZE>1 only when the resolution permits it.
        device_key = str(query.device)
        if _fi_wrapper_cache["device"] != device_key:
            _fi_wrapper_cache["device"] = device_key
            _fi_wrapper_cache["workspace"] = torch.empty(
                128 * 1024 * 1024, dtype=torch.uint8, device=query.device
            )
            _fi_wrapper_cache["wrappers"].clear()

        cache_key = (
            video_mask.data_ptr(),
            total_heads,
            num_vblocks,
            hidden_dim,
            str(query.dtype),
            str(key.dtype),
        )
        wrappers = _fi_wrapper_cache["wrappers"]
        wrapper = wrappers.get(cache_key)
        if wrapper is None:
            if len(wrappers) >= _fi_wrapper_cache_max_entries:
                wrappers.clear()
            wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(
                _fi_wrapper_cache["workspace"], backend="auto"
            )
            with _plan_context():
                wrapper.plan(
                    block_mask_map=block_mask_map,
                    block_row_sz=block_row_sz,
                    block_col_sz=block_col_sz,
                    num_qo_heads=total_heads,
                    num_kv_heads=total_heads,
                    head_dim=hidden_dim,
                    q_data_type=query.dtype,
                    kv_data_type=key.dtype,
                )
            wrappers[cache_key] = wrapper

        if pre_defined_mask is None:
            o_video = wrapper.run(
                q_hnd[:, :video_token_num, :],
                k_hnd[:, :video_token_num, :],
                v_hnd[:, :video_token_num, :],
            )

            output = rearrange(
                o_video, "(b h) s d -> b s (h d)", b=batch_size, h=num_head
            )
        else:
            o_vv, o_vv_lse = wrapper.run(
                q_hnd[:, :video_token_num, :],
                k_hnd[:, :video_token_num, :],
                v_hnd[:, :video_token_num, :],
                return_lse=True,
            )
            q_nhd = rearrange(q_hnd, "n s d -> s n d").contiguous()
            k_nhd = rearrange(k_hnd, "n s d -> s n d").contiguous()
            v_nhd = rearrange(v_hnd, "n s d -> s n d").contiguous()
            o_vv_nhd = rearrange(o_vv, "n s d -> s n d").contiguous()
            o_vv_lse_nhd = rearrange(o_vv_lse, "n s -> s n").contiguous()

            o_vt, o_vt_lse = flashinfer.single_prefill_with_kv_cache(
                q=q_nhd[:video_token_num, :, :],
                k=k_nhd[video_token_num:, :, :],
                v=v_nhd[video_token_num:, :, :],
                causal=False,
                return_lse=True,
                custom_mask=pre_defined_mask[:video_token_num, video_token_num:],
            )
            o_video_nhd, _ = flashinfer.merge_state(
                v_a=o_vv_nhd,
                s_a=o_vv_lse_nhd,
                v_b=o_vt,
                s_b=o_vt_lse,
            )
            o_text = flashinfer.single_prefill_with_kv_cache(
                q=q_nhd[video_token_num:, :, :],
                k=k_nhd,
                v=v_nhd,
                causal=False,
                return_lse=False,
                custom_mask=pre_defined_mask[video_token_num:, :],
            )
            o_all = torch.cat([o_video_nhd, o_text], dim=0)
            output = rearrange(
                o_all, "s (b h) d -> b s (h d)", b=batch_size, h=num_head
            )
    else:
        # 2D (shared) mask: BlockSparseAttentionWrapper
        padded_token_num = (
            _ceil_div(attention_video_token_num, effective_block_size)
            * effective_block_size
        )
        pad_len = padded_token_num - attention_video_token_num
        q_padded, k_padded, v_padded = query, key, value
        if pad_len > 0:
            pad_shape = (batch_size, pad_len, num_head, hidden_dim)
            q_padded = torch.cat(
                [query, torch.zeros(pad_shape, device=query.device, dtype=query.dtype)],
                dim=1,
            )
            k_padded = torch.cat(
                [key, torch.zeros(pad_shape, device=key.device, dtype=key.dtype)], dim=1
            )
            v_padded = torch.cat(
                [value, torch.zeros(pad_shape, device=value.device, dtype=value.dtype)],
                dim=1,
            )

        video_mask = video_mask[
            : _ceil_div(padded_token_num, effective_block_size),
            : _ceil_div(padded_token_num, effective_block_size),
        ]
        workspace_buffer = torch.empty(
            128 * 1024 * 1024, device=query.device, dtype=torch.uint8
        )
        bsr_wrapper = flashinfer.BlockSparseAttentionWrapper(
            workspace_buffer, backend="fa2"
        )

        indptr = get_indptr_from_mask(video_mask, query)
        indices = get_indices_from_mask(video_mask, query)

        bsr_wrapper.plan(
            indptr=indptr,
            indices=indices,
            M=padded_token_num,
            N=padded_token_num,
            R=effective_block_size,
            C=effective_block_size,
            num_qo_heads=num_head,
            num_kv_heads=num_head,
            head_dim=hidden_dim,
            q_data_type=query.dtype,
            kv_data_type=key.dtype,
        )

        output = FlashInferBackend(
            q_padded, k_padded, v_padded, mask_map, pre_defined_mask, bsr_wrapper
        )
    output = output.reshape(batch_size, output.shape[1], num_head, hidden_dim)
    if layout_info is not None and sparsity_type != "dense":
        output = apply_video_layout(
            output,
            original_video_token_num,
            mask_map.num_frame,
            layout_info,
            inverse=True,
        )

    out_seq_len = output.shape[1]
    # For MMDiT models (hunyuan), output includes text tokens beyond video tokens
    if out_seq_len > original_video_token_num:
        output = output[:, :out_seq_len, :, :].reshape(
            batch_size, out_seq_len, num_head * hidden_dim
        )
    else:
        output = output[:, :original_video_token_num, :, :].reshape(
            batch_size, original_video_token_num, num_head * hidden_dim
        )

    if output.dim() == 3:
        if output.shape[1] == num_head and output.shape[2] == hidden_dim:
            return output
        if output.shape[1] == out_seq_len and output.shape[2] == num_head * hidden_dim:
            return rearrange(
                output, "b s (h d) -> (b s) h d", b=batch_size, h=num_head, d=hidden_dim
            )
    raise RuntimeError(
        f"Unexpected token_radius_attention output shape: {output.shape}"
    )
