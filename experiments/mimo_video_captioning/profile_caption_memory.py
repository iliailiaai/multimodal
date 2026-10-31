"""Bounded synthetic-only diagnostic; never publishes a benchmark caption or calls APIs."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import torch
from transformers import StaticCache, StoppingCriteria

from caption_video import PROMPT, ROOT, VideoCaptioner, atomic_json, decode_video
from chunked_attention import install_chunked_attention
from memory_guard import GIB, physical_footprint


class MemoryTrace(StoppingCriteria):
    def __init__(self, directory: Path, release_cache: bool):

        self.directory = directory
        self.started = time.monotonic()
        self.forward_count = 0
        self.input_length = 0
        self.release_cache = release_cache

    def record(self, phase: str, **fields) -> None:

        record = {
            "phase": phase, "seconds": round(time.monotonic() - self.started, 3),
            "footprint_gib": round(physical_footprint(os.getpid()) / GIB, 4),
            "mps_live_gib": round(torch.mps.current_allocated_memory() / GIB, 4),
            "mps_driver_gib": round(torch.mps.driver_allocated_memory() / GIB, 4),
            **fields,
        }
        with (self.directory / "stages.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    def before_forward(self, module, args, kwargs) -> None:

        self.forward_count += 1
        if self.forward_count <= 2:
            self.record("before_forward", call=self.forward_count,
                        query_tokens=kwargs["input_ids"].shape[-1],
                        has_video=kwargs.get("pixel_values_videos") is not None)

    def after_forward(self, module, args, output) -> None:

        if not torch.isfinite(output.logits).all().item():
            self.record("non_finite_logits", call=self.forward_count)
            raise FloatingPointError("Non-finite logits from the synthetic video diagnostic")
        if self.forward_count <= 2:
            cache_length = int(output.past_key_values.get_seq_length()) if output.past_key_values is not None else None
            self.record("after_forward", call=self.forward_count, cache_length=cache_length)

    def __call__(self, input_ids, scores, **kwargs):

        generated = input_ids.shape[-1] - self.input_length
        if generated == 1 or generated % 8 == 0:
            self.record("decoding", generated_tokens=generated)
            if self.release_cache:
                torch.mps.synchronize()
                torch.mps.empty_cache()
                self.record("cache_released", generated_tokens=generated)

        return False


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=(8, 32, 128), required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--chunked-attention", action="store_true")
    parser.add_argument("--release-cache", action="store_true")
    parser.add_argument("--static-cache", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.mps.set_per_process_memory_fraction(20 * GIB / torch.mps.recommended_max_memory())
    trace = MemoryTrace(args.output, args.release_cache)
    trace.record("before_model")
    captioner = VideoCaptioner(optimized=False)
    if args.chunked_attention:
        install_chunked_attention(captioner.model)
    trace.record("after_model")
    captioner.model.register_forward_pre_hook(trace.before_forward, with_kwargs=True)
    captioner.model.register_forward_hook(trace.after_forward)
    captioner.model.visual.register_forward_pre_hook(lambda module, inputs: trace.record("before_vision"))
    captioner.model.visual.register_forward_hook(lambda module, inputs, output: trace.record("after_vision"))

    video = ROOT / "OmniGAIA/outputs/mimo_caprl_video_fixed130/caption_preparation/smoke/synthetic.mp4"
    frames, metadata = decode_video(video)
    frames = frames[:args.frames]
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}]
    text = captioner.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = captioner.processor(
        text=[text], videos=[frames], return_tensors="pt", do_sample_frames=False,
        video_metadata=[{"total_num_frames": args.frames, "fps": metadata["fps"],
                         "duration": args.frames / metadata["fps"], "frames_indices": list(range(args.frames))}],
    ).to("mps")
    trace.input_length = inputs.input_ids.shape[-1]
    trace.record("after_processor", input_tokens=trace.input_length, video_grid=inputs.video_grid_thw.tolist())
    started = time.monotonic()
    cache_options = {}
    if args.static_cache:
        cache_options["past_key_values"] = StaticCache(
            config=captioner.model.config,
            max_cache_len=trace.input_length + args.tokens,
        )
    with torch.inference_mode():
        output = captioner.model.generate(
            **inputs, do_sample=False, use_cache=True, max_new_tokens=args.tokens,
            stopping_criteria=[trace],
            **cache_options,
        )
    torch.mps.synchronize()
    token_ids = output[0, trace.input_length:].tolist()
    trace.record("finished", generated_tokens=len(token_ids))
    atomic_json(args.output / "result.json", {
        "diagnostic_only": True, "frames": args.frames, "token_limit": args.tokens,
        "chunked_attention": args.chunked_attention,
        "release_cache": args.release_cache,
        "static_cache": args.static_cache,
        "input_tokens": trace.input_length, "generated_ids": token_ids,
        "text": captioner.processor.tokenizer.decode(token_ids, skip_special_tokens=True),
        "seconds": round(time.monotonic() - started, 3), "runtime": captioner.runtime,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    })


if __name__ == "__main__":
    main()
