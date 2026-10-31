"""Freeze the baseline's exact video/audio preprocessing inside its pinned image."""

import asyncio
import base64
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "/app/OmniGAIA/src")
from openrouter_baseline import MediaPreparation, atomic_json
from run_caption_experiment import FIXED_SHA256, REVISION


async def main() -> None:

    root = Path("/prepared")
    dataset = Path("/app/OmniGAIA/data/omnigaia_fixed130/metadata.json")
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != FIXED_SHA256:
        raise ValueError("Frozen dataset changed")
    items = json.loads(dataset.read_text())
    media = MediaPreparation(REVISION, cache_limit_mb=2048)
    records = []
    try:
        for item in items:
            sources = [part for part in item["omni_modal_input"] if part["type"] == "video"]
            for index, source in enumerate(sources, 1):
                occurrence = f"{item['id']}:{index}"
                record_path = root / "media" / f"{item['id']:03d}-{index}.json"
                if record_path.exists():
                    record = json.loads(record_path.read_text())
                    for kind in ("video", "audio"):
                        raw = (root / record[f"{kind}_file"]).read_bytes()
                        if hashlib.sha256(raw).hexdigest() != record[f"{kind}_sha256"]:
                            raise ValueError("Prepared media failed checksum")
                    records.append(record)
                    continue
                parts = await media.prepare({"omni_modal_input": [source]})
                if [part["type"] for part in parts] != ["video_url", "input_audio"]:
                    raise ValueError("Expected one prepared video and its original soundtrack")
                video = base64.b64decode(parts[0]["video_url"]["url"].split(",", 1)[1], validate=True)
                audio = base64.b64decode(parts[1]["input_audio"]["data"], validate=True)
                video_file = f"media/{item['id']:03d}-{index}.mp4"
                audio_file = f"media/{item['id']:03d}-{index}.mp3"
                record_path.parent.mkdir(parents=True, exist_ok=True)
                (root / video_file).write_bytes(video)
                (root / audio_file).write_bytes(audio)
                record = {
                    "occurrence_id": occurrence, "item_id": item["id"], "index": index,
                    "source_path": source["path"], "video_file": video_file, "audio_file": audio_file,
                    "video_sha256": hashlib.sha256(video).hexdigest(),
                    "audio_sha256": hashlib.sha256(audio).hexdigest(),
                    "audio_format": parts[1]["input_audio"]["format"],
                }
                atomic_json(record_path, record)
                records.append(record)
                atomic_json(root / "media_progress.json", {"prepared": len(records), "expected": 56})
                print(f"Prepared video {len(records)}/56: {occurrence}", flush=True)
    finally:
        await media.close()
    if len(records) != 56 or len({row["item_id"] for row in records}) != 46:
        raise ValueError("Unexpected video coverage")
    atomic_json(root / "media_manifest.json", {
        "dataset_revision": REVISION, "input_sha256": FIXED_SHA256, "videos": records,
        "base_image": "sha256:3a8a558df38d8b5143a67d2ce509b84bc316ac8bd870ab38f980279ae3d17b6f",
    })


if __name__ == "__main__":
    asyncio.run(main())
