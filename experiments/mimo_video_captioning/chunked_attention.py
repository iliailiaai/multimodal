"""Exact full attention evaluated in query blocks to bound MPS temporary buffers."""

import torch
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


QUERY_BLOCK_SIZE = 256
ATTENTION_NAME = "caprl_mps_chunked_sdpa"


def chunked_sdpa_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:

    if dropout != 0:
        raise ValueError("The caption worker supports inference with zero attention dropout only")
    query_length, key_length = query.shape[-2], key.shape[-2]
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    if is_causal is None:
        is_causal = query_length > 1 and attention_mask is None and module.is_causal
    if is_causal and attention_mask is not None:
        raise ValueError("Pass either a causal flag or an explicit attention mask")

    output = torch.empty_like(query)
    key_positions = torch.arange(key_length, device=query.device) if is_causal else None
    for start in range(0, query_length, QUERY_BLOCK_SIZE):
        end = min(start + QUERY_BLOCK_SIZE, query_length)
        mask = attention_mask
        if is_causal:
            # A block's row indices still refer to the complete query sequence.
            query_positions = torch.arange(start, end, device=query.device)
            mask = query_positions[:, None] >= key_positions[None, :]
        elif mask is not None:
            mask = mask[..., :key_length]
            if mask.shape[-2] != 1:
                mask = mask[..., start:end, :]
        if query.device.type == "mps" and end - start <= 8 and mask is None:
            # PyTorch 2.8's two-pass MPS vector kernel can read out of bounds (#174861).
            # An additive zero mask selects the general kernel without changing attention.
            mask = torch.zeros((end - start, key_length), dtype=query.dtype, device=query.device)
        output[..., start:end, :] = torch.nn.functional.scaled_dot_product_attention(
            query[..., start:end, :].contiguous(), key, value,
            attn_mask=mask, dropout_p=0.0, is_causal=False, scale=scaling,
        )
        if query.device.type == "mps":
            # Retiring each command buffer also bounds Metal's temporary scratch storage.
            torch.mps.synchronize()

    return output.transpose(1, 2).contiguous(), None


def install_chunked_attention(model: torch.nn.Module) -> None:

    ALL_ATTENTION_FUNCTIONS.register(ATTENTION_NAME, chunked_sdpa_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(ATTENTION_NAME, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    language_model = model.model.language_model
    language_model.config._attn_implementation = ATTENTION_NAME
    for layer in language_model.layers:
        if layer.self_attn.config is not language_model.config:
            raise ValueError("Unexpected Qwen3-VL text-attention configuration ownership")
