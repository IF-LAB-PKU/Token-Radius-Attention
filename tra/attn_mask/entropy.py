"""Per-layer token entropy used to build TRA masks."""

import torch
from flash_attn.flash_attn_interface import flash_attn_func_with_entropy


class EntropyCache:
    _entropy = {}
    _context_layer = None
    _context_step = None

    @classmethod
    def set_context(cls, numeral_timestep=None, layer_idx=None):
        if numeral_timestep is not None:
            cls._context_step = int(numeral_timestep)
        if layer_idx is not None:
            cls._context_layer = int(layer_idx)

    @classmethod
    def get_entropy(cls, query, num_frame, token_per_frame, key=None):
        layer = cls._context_layer
        if layer in cls._entropy:
            return cls._entropy[layer]
        video_tokens = num_frame * token_per_frame
        key = query if key is None else key
        query = (
            query.reshape(-1, video_tokens, *query.shape[-2:])
            if query.ndim == 3
            else query
        )
        key = key.reshape(-1, video_tokens, *key.shape[-2:]) if key.ndim == 3 else key
        with torch.no_grad():
            q = query[:, :video_tokens].contiguous()
            k = key[:, :video_tokens].contiguous()
            _, entropy = flash_attn_func_with_entropy(q, k, k)
        result = entropy[0]
        if layer is not None:
            cls._entropy[layer] = result
        return result
