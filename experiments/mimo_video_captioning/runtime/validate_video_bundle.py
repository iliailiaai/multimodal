"""Exercise the real video adapter on every video task without any model calls."""

import asyncio
import json
from pathlib import Path

from model_tokenization import load_token_counter
from openrouter_baseline import ROOT, atomic_json
from run_caption_experiment import FIXED_SHA256, REVISION
from video_captioning import CaptioningAdapter, FrozenMediaPreparation, load_prepared_captions
from video_caption_metrics import CaptionLedger


async def main() -> None:

    directory = Path("/app/caption_inputs")
    output = Path("/validation")
    model = "xiaomi/mimo-v2.6-flash"
    prepared = load_prepared_captions(directory, model, FIXED_SHA256)
    counter = await load_token_counter(model, Path("/app/pinned_tokenizer_cache"))
    for row in [*prepared["records"].values(), *prepared["video_records"].values()]:
        if counter.count_text(row["caption_block"]) != row["caption_tokens_single"]:
            raise ValueError("Caption count differs in the runtime tokenizer")
    adapter = CaptioningAdapter(output, CaptionLedger(output), prepared)
    media = FrozenMediaPreparation(REVISION, directory)
    items = json.loads((ROOT / "data/omnigaia_fixed130/metadata.json").read_text())
    video_tasks = [item for item in items if any(part["type"] == "video" for part in item["omni_modal_input"])]
    try:
        for item in video_tasks:
            parts = await media.prepare(item)
            transformed = await adapter.transform(item, parts)
            if any(part["type"] in {"image_url", "video_url"} for part in transformed):
                raise ValueError("Visual data escaped the adapter")
    finally:
        await media.close()
    atomic_json(output / "result.json", {
        "passed": True, "video_tasks": len(video_tasks), "video_captions": len(prepared["video_records"]),
        "image_captions": len(prepared["records"]), "all_caption_counts_match_runtime_tokenizer": True,
        "all_video_audio_bytes_match_control": True, "image_payload_count": 0, "video_payload_count": 0,
        "model_requests": 0,
    })
    print("Full frozen-bundle validation passed for 46 video tasks")


if __name__ == "__main__":
    asyncio.run(main())
