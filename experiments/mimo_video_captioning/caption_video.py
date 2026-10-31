"""Offline CapRL video generation and pinned MiMo token counterfactuals."""

from datetime import datetime, timezone
import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
from tokenizers import Tokenizer
import torch
from transformers import AutoProcessor, Qwen2VLImageProcessor, Qwen3VLForConditionalGeneration, StaticCache
from transformers import StoppingCriteria

from chunked_attention import ATTENTION_NAME, QUERY_BLOCK_SIZE, install_chunked_attention
from memory_guard import GIB, physical_footprint


ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/CapRL-Video-4B"
COUNTER_DIR = ROOT / "models/MiMo-V2.6-Flash-tokenizer"
PROMPT = "Please describe this video in detail."
REVISION = "d932a039f2a7f580abf9d9e07dabe60a18eb1960"
BUDGETS = (4096, 8192)
MPS_MEMORY_LIMIT_GIB = 20


def assert_finite_logits(module, args, output) -> None:

    if not torch.isfinite(output.logits).all().item():
        raise FloatingPointError("CapRL produced NaN/Inf logits; the caption must not be accepted")


def atomic_json(path: Path, value: dict) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def decode_video(path: Path) -> tuple[np.ndarray, dict]:

    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,duration", "-of", "json", str(path),
    ])
    stream = json.loads(output)["streams"][0]
    numerator, denominator = map(int, stream["avg_frame_rate"].split("/"))
    fps = numerator / denominator
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-map", "0:v:0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "2", "-",
    ])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, stream["height"], stream["width"], 3).copy()
    if len(frames) < 1 or len(frames) > 128 or fps != 2:
        raise ValueError("Expected the baseline's 1..128 frames at 2 FPS")
    metadata = {"frames": len(frames), "height": stream["height"], "width": stream["width"],
                "fps": fps, "duration_seconds": len(frames) / fps}

    return frames, metadata


class MiMoVideoCounter:
    def __init__(self):

        image_manifest = json.loads((ROOT / "OmniGAIA/data/mimo_caprl_fixed130/manifest.json").read_text())
        expected = image_manifest["protocol"]["counter_files_sha256"]
        for name, digest in expected.items():
            if hashlib.sha256((COUNTER_DIR / name).read_bytes()).hexdigest() != digest:
                raise ValueError("MiMo tokenizer/processor changed")
        self.tokenizer = Tokenizer.from_file(str(COUNTER_DIR / "tokenizer.json"))
        config = json.loads((COUNTER_DIR / "preprocessor_config.json").read_text())
        self.processor = Qwen2VLImageProcessor(**config)
        self.provenance = {
            "repo": "XiaomiMiMo/MiMo-V2.6-Flash-RL",
            "revision": "f657ba2f7d24c9adc5730675baaa2d34de878a49", "files_sha256": expected,
            "processor_class": "Qwen2VLImageProcessor", "processor_config": config,
            "processor_source_sha256": hashlib.sha256(Path(inspect.getfile(Qwen2VLImageProcessor)).read_bytes()).hexdigest(),
            "frame_sampling": "All decoded frames of baseline MP4, 2 FPS; temporal patch padding from processor",
            "block": "<|vision_start|> + <|video_pad|> repeated grid.prod()/merge_size^2 + <|vision_end|>",
            "timestamps": "No textual timestamps in the pinned MiMo video template; second_per_grid_ts=1.0",
            "provider_preprocessing_verified": False,
            "note": "Local hypothetical MiMo video tokens, separate from API usage and CapRL tokens",
        }

    def count_text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def count_video(self, frames: np.ndarray) -> dict:

        processed = self.processor(images=None, videos=[frames], return_tensors="pt")
        grid = processed["video_grid_thw"][0].tolist()
        visual = int(np.prod(grid)) // self.processor.merge_size**2
        block = "<|vision_start|>" + "<|video_pad|>" * visual + "<|vision_end|>"
        ids = self.tokenizer.encode(block, add_special_tokens=False).ids
        if ids.count(self.tokenizer.token_to_id("<|video_pad|>")) != visual:
            raise ValueError("MiMo visual token expansion disagrees with its tokenizer")

        return {"mimo_video_grid_thw": grid, "video_visual_tokens": visual,
                "video_tokens_single": len(ids), "video_counter_api_verified": False,
                "second_per_grid_ts": 1.0}

    def validate(self) -> list[dict]:

        checks = []
        for count in (3, 8, 128):
            result = self.count_video(np.zeros((count, 224, 224, 3), dtype=np.uint8))
            expected = ((count + 1) // 2) * 7 * 7
            if result["video_visual_tokens"] != expected or result["video_tokens_single"] != expected + 2:
                raise ValueError("MiMo video count failed short/odd/long-frame validation")
            checks.append({"frames": count, **result})

        return checks


class GenerationProgress(StoppingCriteria):
    def __init__(self, path: Path, input_length: int, budget: int, identity: str, release_cache: bool):

        self.path, self.input_length, self.budget, self.identity = path, input_length, budget, identity
        self.started = self.last_update = time.monotonic()
        self.release_cache = release_cache

    def __call__(self, input_ids, scores, **kwargs):

        now = time.monotonic()
        generated = input_ids.shape[-1] - self.input_length
        if self.release_cache and (generated == 1 or generated % 8 == 0):
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if generated == 1 or now - self.last_update >= 20:
            atomic_json(self.path, {
                "phase": "generating", "identity": self.identity,
                "generated_tokens": generated, "max_new_tokens": self.budget,
                "elapsed_seconds": round(now - self.started, 2),
                "physical_footprint_bytes": physical_footprint(os.getpid()),
                "mps_live_bytes": torch.mps.current_allocated_memory(),
                "mps_driver_bytes": torch.mps.driver_allocated_memory(),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            self.last_update = now

        return False


class VideoCaptioner:
    def __init__(self, *, optimized: bool = True):

        self.optimized = optimized
        provenance = json.loads((MODEL_DIR / "provenance.json").read_text())
        if provenance["revision"] != REVISION:
            raise ValueError("CapRL-Video revision changed")
        if not torch.backends.mps.is_available():
            raise RuntimeError("The approved local CapRL backend requires MPS")
        torch.mps.set_per_process_memory_fraction(
            MPS_MEMORY_LIMIT_GIB * GIB / torch.mps.recommended_max_memory())
        torch.set_num_threads(4)
        # Transformers 4.57.6 misidentifies local Qwen configs saved by 4.57.3 as Mistral.
        # Keep the checkpoint's Qwen tokenizer unchanged instead of applying the Mistral regex patch.
        self.processor = AutoProcessor.from_pretrained(
            MODEL_DIR, local_files_only=True, fix_mistral_regex=False)
        raw_tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        if self.processor.tokenizer.encode(PROMPT, add_special_tokens=False) != raw_tokenizer.encode(PROMPT, add_special_tokens=False).ids:
            raise ValueError("CapRL prompt tokenization differs from the pinned checkpoint")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_DIR, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to("mps").eval()
        if optimized:
            install_chunked_attention(self.model)
        self.model.register_forward_hook(assert_finite_logits)
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None
        self.runtime = {
            "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
            "tokenizers": importlib.metadata.version("tokenizers"), "numpy": np.__version__,
            "backend": "mps", "device": "Apple M4 Pro", "dtype": "bfloat16",
            "attention": ATTENTION_NAME if optimized else "sdpa",
            "vision_attention": "sdpa", "kv_cache": "StaticCache" if optimized else "DynamicCache",
            "query_block_size": QUERY_BLOCK_SIZE if optimized else None,
            "mps_allocator_limit_gib": MPS_MEMORY_LIMIT_GIB,
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        }
        self.protocol = {
            "model": "internlm/CapRL-Video-4B", "revision": REVISION, "prompt": PROMPT,
            "generation": {"do_sample": False, "budgets": list(BUDGETS), "eos_required": True},
            "model_files": provenance["files"], "runtime": self.runtime,
            "worker_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "attention_source_sha256": hashlib.sha256(Path(__file__).with_name("chunked_attention.py").read_bytes()).hexdigest(),
            "tokenizer_regex": "Unmodified checkpoint Qwen2 tokenizer; fix_mistral_regex=False",
            "video_processor_config": json.loads((MODEL_DIR / "video_preprocessor_config.json").read_text()),
            "frame_sampling": "All baseline MP4 frames; do_sample_frames=False; explicit original 2 FPS metadata",
            "single_frame_padding": "Repeat the same sole frame once when necessary for temporal_patch_size=2",
        }

    def generate(self, frames: np.ndarray, metadata: dict, output_dir: Path, identity: str) -> dict:

        output_dir.mkdir(parents=True, exist_ok=True)
        frame_indices = list(range(len(frames)))
        if len(frames) == 1:
            frames = np.repeat(frames, 2, axis=0)
            frame_indices = [0, 0]
        messages = [{"role": "user", "content": [
            {"type": "video"}, {"type": "text", "text": PROMPT}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[prompt], videos=[frames], return_tensors="pt", do_sample_frames=False,
            video_metadata=[{"total_num_frames": metadata["frames"], "fps": metadata["fps"],
                             "duration": metadata["duration_seconds"], "frames_indices": frame_indices}],
        ).to("mps")
        grid = inputs.video_grid_thw.tolist()
        input_length = inputs.input_ids.shape[-1]
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids)
        attempts = []
        for budget in BUDGETS:
            atomic_json(output_dir / "progress.json", {
                "phase": "prefill", "identity": identity, "input_tokens": input_length,
                "max_new_tokens": budget, "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            started = time.monotonic()
            progress = GenerationProgress(output_dir / "progress.json", input_length, budget, identity, self.optimized)
            cache_options = {}
            if self.optimized:
                cache_options["past_key_values"] = StaticCache(
                    config=self.model.config, max_cache_len=input_length + budget)
            with torch.inference_mode():
                output = self.model.generate(
                    **inputs, do_sample=False, use_cache=True, max_new_tokens=budget,
                    stopping_criteria=[progress],
                    **cache_options,
                )
            torch.mps.synchronize()
            generated = output[0, input_length:].tolist()
            finished = bool(generated) and generated[-1] in eos_ids
            caption = self.processor.tokenizer.decode(generated, skip_special_tokens=True).strip()
            attempt = {"max_new_tokens": budget, "eos_finished": finished,
                       "generated_tokens": len(generated), "seconds": round(time.monotonic() - started, 3)}
            atomic_json(output_dir / f"attempt-{budget}.json", {
                **attempt, "caption": caption, "generated_ids": generated, "identity": identity})
            attempts.append(attempt)
            del output
            cache_options.clear()
            torch.mps.empty_cache()
            if finished:
                if not caption:
                    raise ValueError("CapRL returned an empty caption")
                result = {
                    "input_identity": identity,
                    "caption": caption, "eos_finished": True, "generation_attempts": attempts,
                    "captioner_input_tokens": input_length, "captioner_video_grid_thw": grid,
                    "captioner_video_tokens": int(np.prod(grid[0])) // self.processor.video_processor.merge_size**2,
                    "captioner_output_tokens": len(generated), "protocol": self.protocol,
                    "decoded_video": metadata,
                    "mps_allocated_bytes_after_generation": torch.mps.current_allocated_memory(),
                }
                atomic_json(output_dir / "result.json", result)
                del inputs
                torch.mps.empty_cache()

                return result
        raise RuntimeError("CapRL did not reach EOS at 4096 or 8192 tokens; no truncated caption is accepted")


def main() -> None:

    parser = argparse.ArgumentParser(description="Caption one prepared MP4 under an external memory_guard.py supervisor")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "result.json").exists():
        raise FileExistsError("An existing caption must be validated and reused, not overwritten")
    frames, metadata = decode_video(args.video)
    identity = hashlib.sha256(args.video.read_bytes()).hexdigest()
    result = VideoCaptioner().generate(frames, metadata, args.output, identity)
    print(json.dumps({"eos_finished": result["eos_finished"], "tokens": result["captioner_output_tokens"]}), flush=True)


if __name__ == "__main__":
    main()
