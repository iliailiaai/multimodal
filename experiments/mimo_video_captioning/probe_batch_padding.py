"""Reproduce left-padding behavior in MPS attention without loading model weights."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from chunked_attention import chunked_sdpa_attention


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.mps.set_per_process_memory_fraction(2 * 1024**3 / torch.mps.recommended_max_memory())
    generator = torch.Generator().manual_seed(54)
    query = torch.randn(2, 8, 529, 128, generator=generator).bfloat16()
    key = torch.randn(2, 2, 547, 128, generator=generator).bfloat16()
    value = torch.randn(2, 2, 547, 128, generator=generator).bfloat16()
    positions = torch.arange(547)
    allowed = positions[None, :] <= torch.arange(529)[:, None]
    mask = allowed[None, None, :, :].repeat(2, 1, 1, 1)
    mask[0, :, :, :133] = False
    module = SimpleNamespace(num_key_value_groups=4, is_causal=True)

    cpu = torch.nn.functional.scaled_dot_product_attention(
        query.float(), key.float(), value.float(), attn_mask=mask, enable_gqa=True,
    ).transpose(1, 2)
    query, key, value = query.to('mps'), key.to('mps'), value.to('mps')
    results = []
    for name, case_mask in (
        ('original_left_padding', mask),
        ('all_masked_queries_temporarily_allowed', mask | ~mask.any(dim=-1, keepdim=True)),
    ):
        actual, _ = chunked_sdpa_attention(module, query, key, value, case_mask.to('mps'))
        actual = actual.cpu().float()
        valid_queries = mask.any(dim=-1).squeeze(1)
        valid_values = actual[valid_queries]
        reference = cpu[valid_queries]
        results.append({
            'case': name,
            'all_finite': bool(torch.isfinite(actual).all()),
            'valid_queries_finite': bool(torch.isfinite(valid_values).all()),
            'nonfinite_query_rows_per_batch': (~torch.isfinite(actual).all(dim=(-2, -1))).sum(dim=-1).tolist(),
            'max_absolute_error_valid_queries': float((valid_values - reference).abs().max()),
            'within_bfloat16_tolerance_on_valid_queries': bool(torch.allclose(valid_values, reference, atol=0.015, rtol=0.03)),
        })
        torch.mps.empty_cache()

    report = {'model_loaded': False, 'dtype': 'bfloat16', 'batch_size': 2, 'query_length': 529, 'key_length': 547, 'left_padding': [133, 0], 'results': results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
