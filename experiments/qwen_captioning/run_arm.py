"""Запускается внутри Linux-контейнера с архивным src Qwen."""
import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from frozen_inputs import FrozenInputs, digest, validate_pair


ROOT = Path("/app/OmniGAIA")
sys.path.insert(0, str(ROOT / "src"))

sys.path.insert(0, "/experiment_jina")

import openrouter_baseline as baseline
import run_openrouter_baseline as runner


async def experiment(arm: str, allow_reencoded: bool) -> None:

    inputs = FrozenInputs(ROOT, Path("/media_cache"))
    audit = validate_pair(inputs)
    output = Path("/results") / arm
    output.mkdir(exist_ok=False)

    baseline.atomic_json(output / "input_validation.json", audit)
    if audit["historical_size_differences"] and not allow_reencoded:
        raise ValueError("Медиа отличаются от размеров в архиве Qwen. Требуется решение по протоколу.")

    baseline.load_env_file(Path("/run/secrets/services.env"))
    os.environ["JINA_READER_MODE"] = "anonymous"
    client = baseline.OpenRouterClient(os.environ["OPENROUTER_API_KEY"], output / "preflight_requests.jsonl")
    protocol = inputs.protocol

    source_hashes = dict(protocol["source_sha256"])
    source_hashes.update({
        "src/run_openrouter_baseline.py": "ab5b936561b0783256c93b1b025755b42070bbf8d7232a29c6780f6fe6f1300c",
        "src/tools/web_tools.py": "763a3603a6d2dc2e562719fda33469046566722ddf04af09cc0aa14336849d88",
    })
    jina_helper = Path("/experiment_jina/jina_access.py")
    if digest(jina_helper) != "c51c73ef2a614d374821f2bf856bb21389bc006bc6813afc1d7d3750aa8c6833":
        raise ValueError("Изменился код доступа к Jina Reader.")

    for filename, expected in source_hashes.items():
        if digest(ROOT / filename) != expected:
            raise ValueError(f"Содержимое контейнера отличается от архива Qwen: {filename}")

    class PreparedMedia:
        def __init__(self, revision: str):
            if revision != protocol["dataset_revision"]:
                raise ValueError("Неожиданная ревизия медиа.")

        async def prepare(self, item: dict) -> list[dict]:
            return inputs.parts(item, arm == "images_and_video")

        async def close(self) -> None:
            pass

    args = SimpleNamespace(
        model=protocol["model"],
        judge=protocol["judge"],
        max_tokens=protocol["max_tokens"],
        max_turns=protocol["max_turns"],
        concurrency=protocol["concurrency"],
        item_timeout=36000,
        run_dir=output,
        input_file=inputs.metadata,
    )
    runner.MediaPreparation = PreparedMedia
    manifest = {key: value for key, value in protocol.items() if key != "imported_results"}
    manifest.update(
        created_at=datetime.now(timezone.utc).isoformat(),
        item_ids=inputs.subset["item_ids"],
        input_sha256=digest(inputs.metadata),
        image_mode="frozen_caption",
        video_mode="frozen_caption" if arm == "images_and_video" else "native",
        source_sha256=source_hashes,
        jina_helper_sha256=digest(jina_helper),
        jina_reader_mode="anonymous",
        media_audit="input_validation.json",
        baseline_manifest_sha256=digest(inputs.control / "original_full_run_manifest.json"),
        wrapper_sha256=digest(Path(__file__)),
        adapter_sha256=digest(Path(__file__).with_name("frozen_inputs.py")),
        frozen_caption_manifest_sha256=audit["bundle_sha256"],
        historical_size_difference_accepted=allow_reencoded,
    )

    try:
        models = await runner.catalog(client)
        if args.model not in models or args.judge not in models:
            raise RuntimeError("Точная модель Qwen или судья недоступны.")

        await runner.validate_web_tools(client)
        baseline.atomic_json(output / "manifest.json", manifest)
        await runner.preflight(args, client, inputs.items, models)

        client.request_log = output / "requests.jsonl"
        await runner.run(args, client, inputs.items, models)
    finally:
        await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("images", "images_and_video"))
    parser.add_argument("--allow-reencoded-media", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    asyncio.run(experiment(args.arm, args.allow_reencoded_media))
