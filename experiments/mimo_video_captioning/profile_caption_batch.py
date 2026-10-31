"""Compare one shared-model batch with two single synthetic video generations."""

import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import StaticCache, StoppingCriteria

from caption_video import PROMPT, ROOT, VideoCaptioner, atomic_json, decode_video
from memory_guard import GIB, physical_footprint


TOKEN_LIMIT = 64
CACHE_GENERATION_CAPACITY = 4096


class BatchProgress(StoppingCriteria):
    def __init__(self, directory: Path, input_length: int, batch_size: int):

        self.directory = directory
        self.input_length = input_length
        self.batch_size = batch_size
        self.started = time.monotonic()
        self.first_token_seconds = None
        self.generated_steps = 0

    def __call__(self, input_ids, scores, **kwargs):

        self.generated_steps = input_ids.shape[-1] - self.input_length
        if self.generated_steps == 1:
            self.first_token_seconds = time.monotonic() - self.started

        if self.generated_steps == 1 or self.generated_steps % 8 == 0:
            torch.mps.synchronize()
            torch.mps.empty_cache()
            atomic_json(self.directory / "progress.json", {
                "phase": "diagnostic_generation",
                "batch_size": self.batch_size,
                "generated_steps": self.generated_steps,
                "elapsed_seconds": time.monotonic() - self.started,
                "first_token_seconds": self.first_token_seconds,
                "footprint_gib": physical_footprint(os.getpid()) / GIB,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })

        return False


def prepare_inputs(captioner: VideoCaptioner, case: str):

    video = ROOT / "OmniGAIA/outputs/mimo_caprl_video_fixed130/caption_preparation/smoke/synthetic.mp4"
    frames, metadata = decode_video(video)
    if metadata["frames"] != 128:
        raise ValueError("The probe requires the saved full 128-frame synthetic video")

    # A mirrored second input checks two independent batch rows without using benchmark videos.
    variants = {"a": frames, "b": np.flip(frames, axis=2).copy()}
    labels = ["a", "b"] if case == "batch" else [case]
    messages = [{"role": "user", "content": [
        {"type": "video"},
        {"type": "text", "text": PROMPT},
    ]}]
    prompt = captioner.processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    captioner.processor.tokenizer.padding_side = "left"
    video_metadata = {
        "total_num_frames": metadata["frames"],
        "fps": metadata["fps"],
        "duration": metadata["duration_seconds"],
        "frames_indices": list(range(metadata["frames"])),
    }
    inputs = captioner.processor(
        text=[prompt for _ in labels],
        videos=[variants[label] for label in labels],
        video_metadata=[dict(video_metadata) for _ in labels],
        do_sample_frames=False,
        padding=True,
        return_tensors="pt",
    ).to("mps")

    return inputs, labels, metadata, hashlib.sha256(video.read_bytes()).hexdigest()


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("a", "b", "batch"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()
    captioner = VideoCaptioner()
    inputs, labels, metadata, video_sha256 = prepare_inputs(captioner, args.case)
    input_length = inputs.input_ids.shape[-1]
    cache = StaticCache(
        config=captioner.model.config,
        max_cache_len=input_length + CACHE_GENERATION_CAPACITY,
    )
    trace = BatchProgress(args.output, input_length, len(labels))
    atomic_json(args.output / "progress.json", {
        "phase": "prefill",
        "batch_size": len(labels),
        "input_tokens_per_row": inputs.attention_mask.sum(-1).tolist(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    })

    generation_started = time.monotonic()
    with torch.inference_mode():
        outputs = captioner.model.generate(
            **inputs,
            do_sample=False,
            use_cache=True,
            max_new_tokens=TOKEN_LIMIT,
            past_key_values=cache,
            stopping_criteria=[trace],
        )
    torch.mps.synchronize()
    generation_seconds = time.monotonic() - generation_started
    generated_ids = outputs[:, input_length:].tolist()

    atomic_json(args.output / "result.json", {
        "diagnostic_only": True,
        "accepted_as_benchmark_caption": False,
        "case": args.case,
        "labels": labels,
        "batch_size": len(labels),
        "generation_token_limit": TOKEN_LIMIT,
        "static_cache_generation_capacity": CACHE_GENERATION_CAPACITY,
        "input_tokens_per_row": inputs.attention_mask.sum(-1).tolist(),
        "video_grid": inputs.video_grid_thw.tolist(),
        "decoded_video": metadata,
        "synthetic_source_sha256": video_sha256,
        "generated_ids": generated_ids,
        "generated_tokens_total": sum(len(row) for row in generated_ids),
        "first_token_seconds": trace.first_token_seconds,
        "generation_seconds": generation_seconds,
        "total_seconds": time.monotonic() - started,
        "physical_footprint_gib_at_end": physical_footprint(os.getpid()) / GIB,
        "protocol": captioner.protocol,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })


if __name__ == "__main__":
    main()
