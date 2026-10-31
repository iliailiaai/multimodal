"""Check batched EOS accounting against the pinned model's generation config."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from caption_video_batch import BatchProgress, batch_padded_attention, trim_at_eos


ROOT = Path(__file__).resolve().parents[2]
GENERATION_CONFIG = ROOT / 'models/CapRL-Video-4B/generation_config.json'


class BatchEosTests(unittest.TestCase):
    def test_both_configured_end_tokens_are_recognized(self):

        config = json.loads(GENERATION_CONFIG.read_text())
        eos_ids = set(config['eos_token_id'])
        for eos_id in eos_ids:
            with self.subTest(eos_id=eos_id):
                self.assertEqual(trim_at_eos([42, eos_id, 73], eos_ids), ([42, eos_id], True))
        self.assertEqual(trim_at_eos([42, 73], eos_ids), ([42, 73], False))

    def test_rows_finish_independently_and_ignore_later_padding(self):

        config = json.loads(GENERATION_CONFIG.read_text())
        eos_first, eos_second = config['eos_token_id']
        pad_token = config['pad_token_id']
        captioner = SimpleNamespace(
            model=SimpleNamespace(generation_config=SimpleNamespace(**config)),
            processor=SimpleNamespace(tokenizer=SimpleNamespace(decode=Mock(return_value='A complete caption.'))),
            protocol={'test_fixture': True},
        )
        videos = [{'occurrence_id': '88:2'}, {'occurrence_id': '89:1'}]

        with tempfile.TemporaryDirectory() as temporary, ExitStack() as mocks:
            for name in ('synchronize', 'empty_cache', 'current_allocated_memory', 'driver_allocated_memory'):
                mocks.enter_context(patch(f'caption_video_batch.torch.mps.{name}', return_value=0))
            mocks.enter_context(patch('caption_video_batch.physical_footprint', return_value=0))
            directory = Path(temporary)
            progress = BatchProgress(directory, 1, captioner, videos)

            progress(torch.tensor([[100, 41], [100, 51]]), None)
            progress(torch.tensor([[100, 41, eos_first], [100, 51, 52]]), None)
            progress(torch.tensor([[100, 41, eos_first, pad_token], [100, 51, 52, eos_second]]), None)

            first = json.loads((directory / 'items/88-2.json').read_text())
            second = json.loads((directory / 'items/89-1.json').read_text())
            self.assertEqual(progress.finished_counts, [2, 3])
            self.assertEqual(first['generated_ids'], [41, eos_first])
            self.assertEqual(second['generated_ids'], [51, 52, eos_second])
            self.assertEqual(captioner.processor.tokenizer.decode.call_count, 2)
            self.assertTrue(first['eos_finished'] and second['eos_finished'])
            self.assertFalse(first['accepted_as_benchmark_caption'])


@unittest.skipUnless(torch.backends.mps.is_available(), 'MPS hardware is required')
class BatchPaddingTests(unittest.TestCase):
    def compare_with_cpu(self, batch_size: int, query_length: int, key_length: int) -> None:

        generator = torch.Generator().manual_seed(54)
        query = torch.randn(batch_size, 8, query_length, 128, generator=generator).bfloat16()
        key = torch.randn(batch_size, 2, key_length, 128, generator=generator).bfloat16()
        value = torch.randn(batch_size, 2, key_length, 128, generator=generator).bfloat16()
        query_positions = torch.arange(query_length) + (key_length - 18 if query_length == 1 else 0)
        mask = (torch.arange(key_length)[None, :] <= query_positions[:, None])[None, None].repeat(batch_size, 1, 1, 1)
        for row, padding in enumerate([133, 0, 17, 29][:batch_size]):
            mask[row, :, :, :padding] = False

        expected = torch.nn.functional.scaled_dot_product_attention(
            query.float(), key.float(), value.float(), attn_mask=mask, enable_gqa=True,
        ).transpose(1, 2)
        actual, _ = batch_padded_attention(
            SimpleNamespace(num_key_value_groups=4, is_causal=True),
            query.to('mps'), key.to('mps'), value.to('mps'), mask.to('mps'),
        )
        actual = actual.cpu().float()
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual, expected, atol=0.015, rtol=0.03)
        empty_queries = ~mask.any(dim=-1).squeeze(1)
        self.assertEqual(torch.count_nonzero(actual[empty_queries]).item(), 0)
        torch.mps.empty_cache()

    def test_two_videos_with_different_lengths(self):
        self.compare_with_cpu(2, 529, 547)

    def test_four_videos_with_different_lengths(self):
        self.compare_with_cpu(4, 529, 547)

    def test_four_videos_cached_decode(self):
        self.compare_with_cpu(4, 1, 8325)


if __name__ == '__main__':
    unittest.main()
