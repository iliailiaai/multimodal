"""Compare attention semantics across query blocks, masks and cached decoding."""

from types import SimpleNamespace
import unittest

import torch

from chunked_attention import chunked_sdpa_attention


class ChunkedAttentionTests(unittest.TestCase):
    def compare(self, query_length: int, key_length: int, mask: torch.Tensor | None, causal: bool) -> None:

        generator = torch.Generator().manual_seed(71)
        query = torch.randn(1, 4, query_length, 32, generator=generator)
        key = torch.randn(1, 2, key_length, 32, generator=generator)
        value = torch.randn(1, 2, key_length, 32, generator=generator)
        expected = torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=causal, enable_gqa=True, scale=0.17,
        ).transpose(1, 2)
        actual, _ = chunked_sdpa_attention(
            SimpleNamespace(num_key_value_groups=2, is_causal=True),
            query, key, value, mask, scaling=0.17, is_causal=causal,
        )
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_causal_prefill_preserves_cross_block_keys(self):
        self.compare(529, 529, None, True)

    def test_noncausal_prefill(self):
        self.compare(529, 547, None, False)

    def test_cached_decode_with_broadcast_padding_mask(self):

        mask = torch.ones(1, 1, 1, 547, dtype=torch.bool)
        mask[..., -7:] = False
        self.compare(1, 547, mask, False)

    def test_additive_mask_slices_correct_query_rows(self):

        allowed = torch.arange(547)[None, :] <= torch.arange(529)[:, None] + 18
        mask = torch.zeros(529, 547).masked_fill(~allowed, float("-inf"))
        self.compare(529, 547, mask[None, None, :, :], False)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS hardware is required")
    def test_long_bfloat16_decode_matches_cpu_without_nonfinite_values(self):

        generator = torch.Generator().manual_seed(54)
        query = torch.randn(1, 4, 1, 128, generator=generator).bfloat16()
        key = torch.randn(1, 2, 8325, 128, generator=generator).bfloat16()
        value = torch.randn(1, 2, 8325, 128, generator=generator).bfloat16()
        reference = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float(), enable_gqa=True,
        ).transpose(1, 2)
        module = SimpleNamespace(num_key_value_groups=2, is_causal=True)
        for _ in range(3):
            actual, _ = chunked_sdpa_attention(
                module, query.to("mps"), key.to("mps"), value.to("mps"), None,
            )
            actual = actual.cpu().float()
            self.assertTrue(torch.isfinite(actual).all().item())
            torch.testing.assert_close(actual, reference, atol=1e-3, rtol=0.03)
            torch.mps.empty_cache()


if __name__ == "__main__":
    unittest.main()
