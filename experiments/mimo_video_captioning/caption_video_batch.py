"""Run an isolated batch of two or four videos without publishing benchmark records."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from transformers import StaticCache, StoppingCriteria
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from caption_video import PROMPT, VideoCaptioner, atomic_json, decode_video
from chunked_attention import chunked_sdpa_attention
from memory_guard import GIB, physical_footprint


GENERATION_BUDGET = 4096
BATCH_ATTENTION_NAME = 'caprl_mps_batch_padded_sdpa'
BATCH_EXECUTION = {
    'attention': BATCH_ATTENTION_NAME,
    'padding_side': 'left',
    'empty_query_rows': 'Temporarily unmask empty attention rows, then zero their outputs; preserve all nonempty rows',
}


def batch_padded_attention(module, query, key, value, attention_mask, **kwargs):

    if attention_mask is None:
        return chunked_sdpa_attention(module, query, key, value, None, **kwargs)
    if attention_mask.dtype != torch.bool:
        raise ValueError('The pinned batch backend requires the Transformers boolean SDPA mask')

    # MPS produces NaN for fully masked padding queries. Keep their mathematical
    # zero output without ever feeding an empty row to the affected kernel.
    valid_queries = attention_mask.any(dim=-1, keepdim=True)
    safe_mask = attention_mask | ~valid_queries
    output, _ = chunked_sdpa_attention(module, query, key, value, safe_mask, **kwargs)
    output.masked_fill_(~valid_queries.transpose(1, 2), 0)

    return output, None


def install_batch_attention(captioner: VideoCaptioner) -> None:

    ALL_ATTENTION_FUNCTIONS.register(BATCH_ATTENTION_NAME, batch_padded_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(BATCH_ATTENTION_NAME, ALL_MASK_ATTENTION_FUNCTIONS['sdpa'])
    captioner.model.model.language_model.config._attn_implementation = BATCH_ATTENTION_NAME


def trim_at_eos(token_ids: list[int], eos_token_ids: set[int]) -> tuple[list[int], bool]:

    for index, token in enumerate(token_ids):
        if token in eos_token_ids:
            return token_ids[:index + 1], True

    return token_ids, False


def prepare_inputs(captioner: VideoCaptioner, videos: list[Path], directory: Path):

    frames = []
    video_info = []
    processor_metadata = []
    for path in videos:
        decoded, metadata = decode_video(path)
        media = json.loads(path.with_suffix('.json').read_text())
        identity = hashlib.sha256(path.read_bytes()).hexdigest()
        if identity != media['video_sha256']:
            raise ValueError(f'Prepared video changed: {path.name}')

        indices = list(range(len(decoded)))
        if len(decoded) == 1:
            decoded = decoded.repeat(2, axis=0)
            indices = [0, 0]
        frames.append(decoded)
        video_info.append({
            'occurrence_id': media['occurrence_id'],
            'video_path': str(path),
            'input_identity': identity,
            'decoded_video': metadata,
        })
        processor_metadata.append({
            'total_num_frames': metadata['frames'],
            'fps': metadata['fps'],
            'duration': metadata['duration_seconds'],
            'frames_indices': indices,
        })

    messages = [{'role': 'user', 'content': [
        {'type': 'video'},
        {'type': 'text', 'text': PROMPT},
    ]}]
    prompt = captioner.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    captioner.processor.tokenizer.padding_side = 'left'
    inputs = captioner.processor(
        text=[prompt for _ in videos],
        videos=frames,
        video_metadata=processor_metadata,
        do_sample_frames=False,
        padding=True,
        return_tensors='pt',
    )

    # Verify batching changes only padding, not either video's frames or prompt tokens.
    pixel_offset = 0
    for index in range(len(videos)):
        single = captioner.processor(
            text=[prompt],
            videos=[frames[index]],
            video_metadata=[processor_metadata[index]],
            do_sample_frames=False,
            return_tensors='pt',
        )
        unpadded_ids = inputs.input_ids[index][inputs.attention_mask[index].bool()]
        if not torch.equal(unpadded_ids, single.input_ids[0]):
            raise ValueError('Batching changed the unpadded prompt tokens')
        if not torch.equal(inputs.video_grid_thw[index], single.video_grid_thw[0]):
            raise ValueError('Batching changed a video grid')

        pixel_count = single.pixel_values_videos.shape[0]
        batched_pixels = inputs.pixel_values_videos[pixel_offset:pixel_offset + pixel_count]
        if not torch.equal(batched_pixels, single.pixel_values_videos):
            raise ValueError('Batching changed the processed video pixels')
        pixel_offset += pixel_count
        video_info[index]['captioner_input_tokens'] = single.input_ids.shape[-1]
        video_info[index]['captioner_video_grid_thw'] = single.video_grid_thw.tolist()
        del single

    if pixel_offset != inputs.pixel_values_videos.shape[0]:
        raise ValueError('Unexpected extra video patches in the batch')
    atomic_json(directory / 'input_validation.json', {
        'passed': True,
        'batch_size': len(videos),
        'same_unpadded_tokens_as_single': True,
        'same_processed_pixels_and_grids_as_single': True,
        'padded_input_length': inputs.input_ids.shape[-1],
        'videos': video_info,
    })

    return inputs.to('mps'), video_info


class BatchProgress(StoppingCriteria):
    def __init__(self, directory: Path, input_length: int, captioner: VideoCaptioner, videos: list[dict]):

        self.directory = directory
        self.input_length = input_length
        self.captioner = captioner
        self.videos = videos
        self.eos_token_ids = set(captioner.model.generation_config.eos_token_id)
        self.finished_counts = [None for _ in videos]
        self.first_token_seconds = None
        self.started = self.last_update = time.monotonic()

    def save_finished_row(self, index: int, input_ids, seconds: float) -> None:

        token_ids = input_ids[index, self.input_length:].tolist()
        token_ids, eos = trim_at_eos(token_ids, self.eos_token_ids)
        caption = self.captioner.processor.tokenizer.decode(token_ids, skip_special_tokens=True).strip()
        if not eos or not caption:
            raise ValueError('Cannot save an empty or unfinished caption')

        occurrence = self.videos[index]['occurrence_id'].replace(':', '-')
        atomic_json(self.directory / 'items' / f'{occurrence}.json', {
            **self.videos[index],
            'caption': caption,
            'eos_finished': True,
            'captioner_output_tokens': len(token_ids),
            'generated_ids': token_ids,
            'seconds_until_row_eos': seconds,
            'accepted_as_benchmark_caption': False,
            'batch_size': len(self.videos),
            'batch_row': index,
            'base_protocol': self.captioner.protocol,
            'batch_execution': BATCH_EXECUTION,
            'batch_worker_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })

    def __call__(self, input_ids, scores, **kwargs):

        step = input_ids.shape[-1] - self.input_length
        last_tokens = input_ids[:, -1].tolist()
        now = time.monotonic()
        elapsed = now - self.started
        if step == 1:
            self.first_token_seconds = elapsed

        newly_finished = False
        for index, token in enumerate(last_tokens):
            if self.finished_counts[index] is None and token in self.eos_token_ids:
                self.finished_counts[index] = step
                self.save_finished_row(index, input_ids, elapsed)
                newly_finished = True

        if step == 1 or step % 8 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if step == 1 or newly_finished or now - self.last_update >= 20:
            counts = [count if count is not None else step for count in self.finished_counts]
            decode_seconds = elapsed - self.first_token_seconds
            record = {
                'phase': 'generating',
                'batch_size': len(self.videos),
                'occurrences': [video['occurrence_id'] for video in self.videos],
                'generated_tokens_per_video': counts,
                'eos_finished_per_video': [count is not None for count in self.finished_counts],
                'generated_tokens_total': sum(counts),
                'decode_steps': step,
                'elapsed_seconds': elapsed,
                'first_token_seconds': self.first_token_seconds,
                'total_tokens_per_second': sum(counts) / elapsed,
                'decode_tokens_per_second': (sum(counts) - len(self.videos)) / decode_seconds if decode_seconds > 0 else None,
                'physical_footprint_gib': physical_footprint(os.getpid()) / GIB,
                'mps_live_gib': torch.mps.current_allocated_memory() / GIB,
                'mps_driver_gib': torch.mps.driver_allocated_memory() / GIB,
                'updated_at': datetime.now(timezone.utc).isoformat(),
            }
            atomic_json(self.directory / 'progress.json', record)
            with (self.directory / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            self.last_update = now

        return False


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.videos) not in (2, 4):
        parser.error('This trial supports exactly two or four videos')
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / 'progress.json', {
        'phase': 'loading_model',
        'batch_size': len(args.videos),
        'updated_at': datetime.now(timezone.utc).isoformat(),
    })

    captioner = VideoCaptioner()
    install_batch_attention(captioner)
    atomic_json(args.output / 'model_memory.json', {
        'physical_footprint_gib': physical_footprint(os.getpid()) / GIB,
        'mps_live_gib': torch.mps.current_allocated_memory() / GIB,
        'mps_driver_gib': torch.mps.driver_allocated_memory() / GIB,
    })
    inputs, videos = prepare_inputs(captioner, args.videos, args.output)
    input_length = inputs.input_ids.shape[-1]
    cache = StaticCache(
        config=captioner.model.config,
        max_cache_len=input_length + GENERATION_BUDGET,
    )
    progress = BatchProgress(args.output, input_length, captioner, videos)
    atomic_json(args.output / 'progress.json', {
        'phase': 'prefill',
        'batch_size': len(videos),
        'input_tokens_per_video': [video['captioner_input_tokens'] for video in videos],
        'padded_input_length': input_length,
        'max_new_tokens': GENERATION_BUDGET,
        'updated_at': datetime.now(timezone.utc).isoformat(),
    })

    started = time.monotonic()
    progress.started = progress.last_update = started
    with torch.inference_mode():
        outputs = captioner.model.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=GENERATION_BUDGET,
            past_key_values=cache,
            stopping_criteria=[progress],
        )
    torch.mps.synchronize()

    rows = [trim_at_eos(row, progress.eos_token_ids) for row in outputs[:, input_length:].tolist()]
    elapsed = time.monotonic() - started
    atomic_json(args.output / 'result.json', {
        'batch_size': len(videos),
        'occurrences': [video['occurrence_id'] for video in videos],
        'all_eos_finished': all(finished for _, finished in rows),
        'output_tokens_per_video': [len(tokens) for tokens, _ in rows],
        'generation_seconds': elapsed,
        'first_token_seconds': progress.first_token_seconds,
        'total_tokens_per_second': sum(len(tokens) for tokens, _ in rows) / elapsed,
        'generation_budget': GENERATION_BUDGET,
        'accepted_as_benchmark_captions': False,
        'base_protocol': captioner.protocol,
        'batch_execution': BATCH_EXECUTION,
        'batch_worker_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'finished_at': datetime.now(timezone.utc).isoformat(),
    })
    if not all(finished for _, finished in rows):
        raise RuntimeError('Batch trial reached its token limit without EOS for every video; no automatic retry')


if __name__ == '__main__':
    main()
