"""Freeze existing CapRL descriptions and recount them for MiMo, without API calls."""

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "OmniGAIA/src"))

from caption_protocol import protocol as nemotron_protocol
from model_tokenization import tokenizer_spec
from openrouter_baseline import atomic_json

MODEL = "xiaomi/mimo-v2.6-flash"
PAIRED_FIELDS = (
    "backend", "model", "judge", "item_ids", "dataset_revision", "input_sha256",
    "active_perception", "tools", "media_preprocessing", "agent_protocol",
    "model_api_adaptations", "evaluation_protocol", "max_turns", "max_tokens",
    "sampling", "jina_reader_mode", "concurrency", "tokenizer", "jina_reader_rpm_ceiling",
)


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path,
                        default=ROOT / "OmniGAIA/outputs/openrouter_nemotron_caprl_mps_fixed130")
    parser.add_argument("--output", type=Path, default=ROOT / "OmniGAIA/data/mimo_caprl_fixed130")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Prepared inputs already exist; refusing to overwrite")

    from PIL import Image
    from tokenizers import Tokenizer
    from transformers import Qwen2VLImageProcessor, Qwen2_5_VLProcessor

    spec = tokenizer_spec(MODEL)
    tokenizer_dir = ROOT / "models/MiMo-V2.6-Flash-tokenizer"
    for name, digest in spec["sha256"].items():
        if hashlib.sha256((tokenizer_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError("MiMo tokenizer file failed verification: " + name)
    tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    config = json.loads((tokenizer_dir / "preprocessor_config.json").read_text())
    processor = Qwen2VLImageProcessor(**config)

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    for token in ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]:
        if count(token) != 1 or tokenizer.token_to_id(token) is None:
            raise ValueError("Unexpected MiMo image special token")

    # Compare the dimension-only helper with real preprocessing, including both
    # resize limits. Pixel values do not determine the patch grid.
    checks = []
    for width, height in [(427, 640), (640, 426), (32, 32), (3072, 3072)]:
        grid = processor(images=Image.new("RGB", (width, height)), return_tensors="np")["image_grid_thw"][0]
        patches = processor.get_number_of_image_patches(height, width, {})
        if patches != int(grid.prod()):
            raise ValueError("Image-size helper disagrees with actual preprocessing")
        checks.append({"width": width, "height": height, "grid_thw": grid.tolist(),
                       "visual_tokens": patches // processor.merge_size**2})

    source_manifest = json.loads((args.source_run / "manifest.json").read_text())
    native_manifest = json.loads((ROOT / "OmniGAIA/outputs/mimo_native_fixed130/manifest.json").read_text())
    dataset = ROOT / "OmniGAIA/data/omnigaia_fixed130/metadata.json"
    dataset_sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
    items = json.loads(dataset.read_text())
    if dataset_sha != source_manifest["input_sha256"] or dataset_sha != native_manifest["input_sha256"]:
        raise ValueError("Caption source and native baseline must share the same dataset")
    if source_manifest["caption_protocol"] != nemotron_protocol():
        raise ValueError("Source captions use an unexpected protocol")
    if [item["id"] for item in items] != native_manifest["item_ids"]:
        raise ValueError("Task order differs from the native baseline")

    counter_protocol = {
        **nemotron_protocol(),
        "counter_model": spec["repo"],
        "counter_api_model": MODEL,
        "counter_revision": spec["revision"],
        "counter_files_sha256": spec["sha256"],
        "counter_method": "Qwen2VLImageProcessor patch grid / merge_size^2; MiMo tokenizer of expanded image block and complete caption block",
        "counter_version": 2,
        "counter_libraries": {"transformers": version("transformers"), "tokenizers": version("tokenizers")},
        "counter_source_sha256": {
            "image_processor": hashlib.sha256(Path(inspect.getfile(Qwen2VLImageProcessor)).read_bytes()).hexdigest(),
            "processor": hashlib.sha256(Path(inspect.getfile(Qwen2_5_VLProcessor)).read_bytes()).hexdigest(),
        },
        "counter_note": "Local HF preprocessing estimate; the provider's image resizing/token billing is not verified. Video/audio excluded.",
    }
    files, source_files, totals = {}, {}, Counter()
    dimensions, image_hashes = set(), set()
    retained = [
        "occurrence_id", "source_path", "image_sha256", "width", "height",
        "caption", "caption_block", "eos_finished", "generation_attempts",
        "captioner_input_tokens", "captioner_image_grid_thw", "runtime",
    ]
    args.output.mkdir(parents=True)
    for item in items:
        name = f"{item['id']:03d}.json"
        source_path = args.source_run / "caption_inputs" / name
        source_files[name] = hashlib.sha256(source_path.read_bytes()).hexdigest()
        source = json.loads(source_path.read_text())
        expected_paths = [m["path"] for m in item["omni_modal_input"] if m["type"] == "image"]
        if [row["source_path"] for row in source["images"]] != expected_paths:
            raise ValueError("Caption coverage differs from dataset: " + name)
        records = []
        for index, row in enumerate(source["images"], start=1):
            if row["protocol"] != nemotron_protocol() or not row["eos_finished"]:
                raise ValueError("Invalid CapRL description: " + name)
            block = f"[Image {index} description]\n{row['caption']}\n[/Image {index} description]"
            if not row["caption"].strip() or block != row["caption_block"]:
                raise ValueError("Description text or formatting changed: " + name)
            patches = processor.get_number_of_image_patches(row["height"], row["width"], {})
            visual_tokens = patches // processor.merge_size**2
            image_block = "<|vision_start|>" + "<|image_pad|>" * visual_tokens + "<|vision_end|>"
            record = {
                **{key: row[key] for key in retained},
                "cache_hit": True, "image_visual_tokens": visual_tokens,
                "image_tokens_single": count(image_block),
                "caption_text_tokens_single": count(row["caption"]),
                "caption_tokens_single": count(block),
                "image_counter_api_verified": False, "protocol": counter_protocol,
            }
            records.append(record)
            totals["image_occurrences"] += 1
            totals["image_tokens_once"] += record["image_tokens_single"]
            totals["caption_tokens_once"] += record["caption_tokens_single"]
            image_hashes.add(row["image_sha256"])
            dimensions.add((row["width"], row["height"]))
        path = args.output / name
        atomic_json(path, {"item_id": item["id"], "images": records})
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    atomic_json(args.output / "validation.json", {
        "passed": True, "processor_checks": checks,
        "unique_dimensions": len(dimensions), "unique_images": len(image_hashes),
        **dict(totals),
        "note": "Each dataset image occurrence counted once; runtime ledger also counts repeated sends and retries.",
    })
    atomic_json(args.output / "manifest.json", {
        "model": MODEL, "input_sha256": dataset_sha,
        "dataset_revision": native_manifest["dataset_revision"],
        "item_ids": native_manifest["item_ids"], "protocol": counter_protocol,
        "baseline_protocol": {key: native_manifest[key] for key in PAIRED_FIELDS},
        "image_occurrences": totals["image_occurrences"], "files_sha256": files,
        "source_run": str(args.source_run), "source_files_sha256": source_files,
        "caption_source": "Unmodified, EOS-complete CapRL MPS captions from the same frozen dataset; no question or answer supplied to CapRL",
        "native_baseline_manifest_sha256": hashlib.sha256(
            (ROOT / "OmniGAIA/outputs/mimo_native_fixed130/manifest.json").read_bytes()
        ).hexdigest(),
    })
    print(json.dumps({"output": str(args.output), **dict(totals)}))


if __name__ == "__main__":
    main()
