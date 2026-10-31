"""Run one technical smoke, freeze all video captions, then validate the bundle."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from caption_video import PROMPT, REVISION, ROOT, MiMoVideoCounter, atomic_json, decode_video
from chunked_attention import ATTENTION_NAME
from memory_guard import run_guarded


DATA = ROOT / "OmniGAIA/data/mimo_caprl_video_fixed130"
OUTPUT = ROOT / "OmniGAIA/outputs/mimo_caprl_video_fixed130"
CONTROL = ROOT / "OmniGAIA/outputs/mimo_caprl_fixed130"
IMAGE_INPUTS = ROOT / "OmniGAIA/data/mimo_caprl_fixed130"
PAIRED_FIELDS = (
    "backend", "model", "judge", "item_ids", "dataset_revision", "input_sha256",
    "active_perception", "tools", "media_preprocessing", "agent_protocol", "model_api_adaptations",
    "evaluation_protocol", "max_turns", "max_tokens", "sampling", "jina_reader_mode",
    "concurrency", "tokenizer", "jina_reader_rpm_ceiling", "image_mode",
)


def status(phase: str, **fields) -> None:

    atomic_json(OUTPUT / "preparation.json", {
        "phase": phase, "pid": os.getpid(), "updated_at": datetime.now(timezone.utc).isoformat(), **fields,
    })
    print(json.dumps({"phase": phase, **fields}), flush=True)


def make_smoke_video(path: Path) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "512x512", "-r", "2", "-i", "-", "-c:v", "mpeg4", "-threads", "2", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for index in range(128):
        frame = np.zeros((512, 512, 3), dtype=np.uint8)
        frame[:, :, 2] = 80
        left = 20 + index * 2
        frame[200:280, left:left + 80, :2] = [255, 100]
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("Could not create synthetic non-benchmark video")


def run_caption_worker(video: Path, work: Path) -> dict:

    # Exiting after each video releases process-global Metal graphs as well as tensor caches.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    guard_directory = work / "resource_checks" / stamp
    command = [sys.executable, "-u", str(Path(__file__).with_name("caption_video.py")),
               "--video", str(video), "--output", str(work)]
    exit_code = run_guarded(command, guard_directory, limit_gib=24, timeout_seconds=3600)
    if exit_code != 0:
        raise RuntimeError(f"Video caption worker failed; see {guard_directory}")

    return json.loads((work / "result.json").read_text())


def validate_smoke_protocol(smoke: dict) -> None:

    protocol = smoke["protocol"]
    source = Path(__file__).with_name("caption_video.py")
    attention = Path(__file__).with_name("chunked_attention.py")
    expected = {
        "revision": REVISION,
        "prompt": PROMPT,
        "worker_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "attention_source_sha256": hashlib.sha256(attention.read_bytes()).hexdigest(),
    }
    if any(protocol[key] != value for key, value in expected.items()):
        raise ValueError("Synthetic smoke belongs to another caption worker or protocol")
    runtime = protocol["runtime"]
    if runtime["attention"] != ATTENTION_NAME or runtime["kv_cache"] != "StaticCache":
        raise ValueError("The memory-safe caption backend was not validated")
    if not smoke["eos_finished"]:
        raise ValueError("Synthetic smoke did not reach EOS")


def freeze_bundle(video_protocol: dict, counter: MiMoVideoCounter, checks: list[dict]) -> None:

    media = json.loads((DATA / "media_manifest.json").read_text())
    control = json.loads((CONTROL / "manifest.json").read_text())
    original = json.loads((IMAGE_INPUTS / "manifest.json").read_text())
    image_dir = DATA / "images"
    image_dir.mkdir(exist_ok=True)
    for filename in ["manifest.json", *original["files_sha256"]]:
        source = IMAGE_INPUTS / filename
        target = image_dir / filename
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("Frozen image caption was changed")
        shutil.copy2(source, target)
    video_files = [f"video_records/{row['item_id']:03d}-{row['index']}.json" for row in media["videos"]]
    video_records = [json.loads((DATA / name).read_text()) for name in video_files]
    image_records = [row for name in original["files_sha256"]
                     for row in json.loads((image_dir / name).read_text())["images"]]
    native_hashes = {
        str(item_id): json.loads((CONTROL / "caption_inputs" / f"{item_id:03d}.json").read_text())["other_media_sha256_before"]
        for item_id in control["item_ids"]
    }
    video_by_occurrence = {row["occurrence_id"]: row for row in media["videos"]}
    for item_id in {row["item_id"] for row in video_records}:
        parts = []
        occurrences = sorted((row for row in media["videos"] if row["item_id"] == item_id),
                             key=lambda row: row["index"])
        for row in occurrences:
            video = base64.b64encode((DATA / row["video_file"]).read_bytes()).decode()
            audio = base64.b64encode((DATA / row["audio_file"]).read_bytes()).decode()
            parts.extend([
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + video}},
                {"type": "input_audio", "input_audio": {"data": audio, "format": row["audio_format"]}},
            ])
        digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
        if digest != native_hashes[str(item_id)]:
            raise ValueError(f"Native video/audio bytes differ from control for item {item_id}")
    for row in video_records:
        if row["protocol"] != video_protocol:
            raise ValueError("Saved video caption protocol changed")
        if row["input_identity"] != video_by_occurrence[row["occurrence_id"]]["video_sha256"]:
            raise ValueError("Saved caption belongs to different video bytes")
    validation = {
        "passed": len(video_records) == 56 and all(row["eos_finished"] for row in video_records),
        "item_count": 130, "video_task_count": 46, "video_occurrences": len(video_records),
        "image_occurrences": len(image_records), "mimo_processor_checks": checks,
        "native_video_audio_hashes_match_control_for_all_46_tasks": True,
        "counter_provenance": counter.provenance,
        "images": {"native_tokens_once": sum(row["image_tokens_single"] for row in image_records),
                   "caption_tokens_once": sum(row["caption_tokens_single"] for row in image_records)},
        "videos": {"native_tokens_once": sum(row["video_tokens_single"] for row in video_records),
                   "caption_tokens_once": sum(row["caption_tokens_single"] for row in video_records)},
        "note": "Local MiMo counts; runtime ledgers record every resend separately from API usage",
    }
    if not validation["passed"]:
        raise ValueError("Video captions are incomplete")
    atomic_json(DATA / "validation.json", validation)
    filenames = ["media_manifest.json", "validation.json", "images/manifest.json", *video_files]
    filenames += ["images/" + name for name in original["files_sha256"]]
    filenames += [row[key] for row in media["videos"] for key in ("video_file", "audio_file")]
    control_scores = {}
    for item_id in control["item_ids"]:
        result = json.loads((CONTROL / "items" / f"{item_id:03d}.json").read_text())
        if result["status"] != "completed" or result["llm_equal"] is None:
            raise ValueError("The image-caption control must be completely judged")
        failed = any(call["name"] == "web_search" and isinstance(call["result"], list)
                     and any(str(row.get("error", "")).startswith("Search failed:") for row in call["result"])
                     for call in result.get("tool_calls", []))
        control_scores[str(item_id)] = None if failed else result["llm_equal"]
    atomic_json(DATA / "reference_scores.json", control_scores)
    filenames.append("reference_scores.json")
    manifest = {
        "model": control["model"], "input_sha256": control["input_sha256"],
        "item_ids": control["item_ids"], "video_record_files": video_files,
        "video_item_ids": sorted({row["item_id"] for row in video_records}),
        "protocol": {"image": original["protocol"], "video": video_protocol,
                     "video_counter": counter.provenance},
        "baseline_protocol": {key: control[key] for key in PAIRED_FIELDS},
        "control_manifest_sha256": hashlib.sha256((CONTROL / "manifest.json").read_bytes()).hexdigest(),
        "control_native_media_hashes": native_hashes,
        "image_caption_manifest_sha256": hashlib.sha256((IMAGE_INPUTS / "manifest.json").read_bytes()).hexdigest(),
        "files_sha256": {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest() for name in filenames},
    }
    atomic_json(DATA / "manifest.json", manifest)
    atomic_json(OUTPUT / "caption_generation_usage.json", {
        "backend": "local_mps", "benchmark_video_captions": len(video_records),
        "generation_attempts": sum(len(row["generation_attempts"]) for row in video_records),
        "accepted_output_caprl_tokens": sum(row["captioner_output_tokens"] for row in video_records),
        "all_attempt_output_caprl_tokens": sum(attempt["generated_tokens"] for row in video_records
                                               for attempt in row["generation_attempts"]),
        "generation_seconds": sum(attempt["seconds"] for row in video_records for attempt in row["generation_attempts"]),
        "scope": "CapRL tokenizer and local computation; not MiMo tokens, API usage or billing; technical smoke excluded",
    })


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    status("checking_counter")
    counter = MiMoVideoCounter()
    checks = counter.validate()
    status("preparing_isolated_video_workers")
    smoke_dir = OUTPUT / "caption_preparation/smoke"
    smoke_result = smoke_dir / "result.json"
    if not smoke_result.exists():
        status("technical_smoke", frames=128)
        make_smoke_video(smoke_dir / "synthetic.mp4")
        run_caption_worker(smoke_dir / "synthetic.mp4", smoke_dir)
    smoke = json.loads(smoke_result.read_text())
    validate_smoke_protocol(smoke)
    video_protocol = smoke["protocol"]
    if args.smoke_only:
        status("smoke_passed", generated_tokens=smoke["captioner_output_tokens"])
        return
    items = json.loads((ROOT / "OmniGAIA/data/omnigaia_fixed130/metadata.json").read_text())
    identities = [(item["id"], index) for item in items
                  for index, _ in enumerate([m for m in item["omni_modal_input"] if m["type"] == "video"], 1)]
    for ordinal, (item_id, index) in enumerate(identities, 1):
        prepared_media = DATA / "media" / f"{item_id:03d}-{index}.json"
        record_path = DATA / "video_records" / f"{item_id:03d}-{index}.json"
        while not prepared_media.exists():
            state = subprocess.check_output([
                "docker", "--context", "colima-multimodal-mimo", "inspect",
                "omnigaia-mimo-caprl-video-prepare", "--format", "{{.State.Running}}",
            ], text=True).strip()
            if state != "true":
                raise RuntimeError("Media preparation stopped before the required video was ready")
            status("waiting_for_media", captions_completed=ordinal - 1, next_item=item_id)
            time.sleep(20)
        media = json.loads(prepared_media.read_text())
        work = OUTPUT / "caption_preparation" / f"{item_id:03d}-{index}"
        if (work / "result.json").exists():
            result = json.loads((work / "result.json").read_text())
            if result["protocol"] != video_protocol or not result["eos_finished"] or result["input_identity"] != media["video_sha256"]:
                raise ValueError("Saved caption protocol changed")
        else:
            status("captioning", captions_completed=ordinal - 1, expected=56,
                   current_occurrence=media["occurrence_id"])
            result = run_caption_worker(DATA / media["video_file"], work)
            if result["protocol"] != video_protocol or result["input_identity"] != media["video_sha256"]:
                raise ValueError("The isolated video worker changed protocol or input")
        if not record_path.exists():
            frames, _ = decode_video(DATA / media["video_file"])
            counts = counter.count_video(frames)
            block = f"[Video {index} description]\n{result['caption']}\n[/Video {index} description]"
            record = {**media, **result, **counts, "caption_block": block,
                      "caption_text_tokens_single": counter.count_text(result["caption"]),
                      "caption_tokens_single": counter.count_text(block)}
            atomic_json(record_path, record)
        status("caption_ready", captions_completed=ordinal, expected=56,
               current_occurrence=media["occurrence_id"], output_tokens=result["captioner_output_tokens"])
    freeze_bundle(video_protocol, counter, checks)
    status("ready", captions_completed=56, expected=56)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("stopped", error_type=type(error).__name__, error=str(error))
        raise
