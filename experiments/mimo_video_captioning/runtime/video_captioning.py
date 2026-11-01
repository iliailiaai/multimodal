"""Frozen image/video captions with byte-for-byte checks against the control run."""

import base64
import hashlib
import json
from pathlib import Path

from image_captioning import load_prepared_captions as load_image_captions
from openrouter_baseline import MediaPreparation, atomic_json
from video_caption_metrics import assert_no_visual_media, audio_hash


def protocol() -> dict:
    raise ValueError("This experiment requires a frozen image/video caption bundle")


def native_media_hash(parts: list[dict]) -> str:

    native = [part for part in parts if part["type"] in {"video_url", "input_audio"}]

    return hashlib.sha256(json.dumps(native, sort_keys=True).encode()).hexdigest()


def load_prepared_captions(directory: Path, model: str, input_sha256: str) -> dict:

    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["model"] != model or manifest["input_sha256"] != input_sha256:
        raise ValueError("Caption bundle belongs to a different model or dataset")
    for filename, expected in manifest["files_sha256"].items():
        path = directory / filename
        if path.resolve().is_relative_to(directory.resolve()) is False:
            raise ValueError("Caption bundle path escapes its directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Caption bundle checksum mismatch: " + filename)
    images = load_image_captions(directory / "images", model, input_sha256)
    if images["manifest_sha256"] != manifest["image_caption_manifest_sha256"]:
        raise ValueError("Original image caption manifest changed")
    videos = {}
    for filename in manifest["video_record_files"]:
        record = json.loads((directory / filename).read_text())
        if record["occurrence_id"] in videos or not record["eos_finished"] or not record["caption"].strip():
            raise ValueError("Duplicate, empty or unfinished video caption")
        if record["protocol"] != manifest["protocol"]["video"]:
            raise ValueError("Video caption generation protocol changed")
        videos[record["occurrence_id"]] = record
    if len(videos) != 56 or len({row["item_id"] for row in videos.values()}) != 46:
        raise ValueError("Video caption coverage is incomplete")

    return {
        **images, "directory": directory, "video_records": videos,
        "native_media_hashes": manifest["control_native_media_hashes"],
        "protocol": manifest["protocol"], "baseline_protocol": manifest["baseline_protocol"],
        "control_manifest_sha256": manifest["control_manifest_sha256"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    }


def validate_paired_protocol(
    manifest: dict, baseline_protocol: dict, *, allow_jina_mode_change: bool = False,
) -> dict:

    differences = {key: {"control": value, "new": manifest[key]}
                   for key, value in baseline_protocol.items() if manifest[key] != value}
    allowed = {"concurrency": {"control": 1, "new": 4}}
    if allow_jina_mode_change and "jina_reader_mode" in differences:
        allowed["jina_reader_mode"] = {"control": "authenticated", "new": "anonymous"}
    if differences != allowed:
        raise ValueError("Unexpected difference from the image-caption control: " + str(differences))

    return {
        "passed": True, "matched_fields": [key for key in baseline_protocol if key not in differences],
        "authorized_parameter_changes": differences,
        "input_change": "Prepared videos replaced by EOS-complete CapRL-Video-4B captions",
        "image_captions": "Reused byte for byte; original manifest verified",
        "audio": "Native bytes, order and count verified before every main-model attempt",
    }


class FrozenMediaPreparation:
    """Use baseline-produced MP4/MP3 bytes; leave all other preparation unchanged."""

    def __init__(self, revision: str, directory: Path):

        self.directory = directory
        self.base = MediaPreparation(revision)
        media = json.loads((directory / "media_manifest.json").read_text())
        if media["dataset_revision"] != revision:
            raise ValueError("Prepared video revision differs from the dataset")
        self.records = {row["occurrence_id"]: row for row in media["videos"]}

    async def prepare(self, item: dict) -> list[dict]:

        parts = []
        index = 0
        for source in item["omni_modal_input"]:
            if source["type"] != "video":
                parts.extend(await self.base.prepare({"omni_modal_input": [source]}))
                continue
            index += 1
            record = self.records[f"{item['id']}:{index}"]
            if record["source_path"] != source["path"]:
                raise ValueError("Video source ordering changed")
            encoded = {}
            for kind in ("video", "audio"):
                raw = (self.directory / record[f"{kind}_file"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != record[f"{kind}_sha256"]:
                    raise ValueError("Prepared media bytes changed")
                encoded[kind] = base64.b64encode(raw).decode()
            parts.extend([
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + encoded["video"]}},
                {"type": "input_audio", "input_audio": {
                    "data": encoded["audio"], "format": record["audio_format"]}},
            ])

        return parts

    async def close(self) -> None:
        await self.base.close()


class CaptioningAdapter:
    def __init__(self, run_dir: Path, ledger, prepared_captions: dict):

        self.root = run_dir
        self.ledger = ledger
        self.prepared = prepared_captions

    async def transform(self, item: dict, parts: list[dict]) -> list[dict]:

        baseline_hash = self.prepared["native_media_hashes"][str(item["id"])]
        if native_media_hash(parts) != baseline_hash:
            raise ValueError("Native video/audio differs from the frozen control input")
        result, images, videos = [], [], []
        sources = {kind: [row["path"] for row in item["omni_modal_input"] if row["type"] == kind]
                   for kind in ("image", "video")}
        indices = {"image": 0, "video": 0}
        for part in parts:
            if part["type"] not in {"image_url", "video_url"}:
                result.append(part)
                continue
            kind = "image" if part["type"] == "image_url" else "video"
            indices[kind] += 1
            occurrence = f"{item['id']}:{indices[kind]}"
            records = self.prepared["records" if kind == "image" else "video_records"]
            record = records[occurrence]
            header, payload = part[f"{kind}_url"]["url"].split(",", 1)
            if not header.startswith(f"data:{kind}/") or not header.endswith(";base64"):
                raise ValueError("Expected original inline media")
            digest = hashlib.sha256(base64.b64decode(payload, validate=True)).hexdigest()
            if digest != record[f"{kind}_sha256"] or record["source_path"] != sources[kind][indices[kind] - 1]:
                raise ValueError("Caption does not match the actual media")
            if not record["eos_finished"] or not record["caption"].strip():
                raise ValueError("Incomplete caption; native visual fallback is forbidden")
            (images if kind == "image" else videos).append(record)
            result.append({"type": "text", "text": record["caption_block"]})
        if any(indices[kind] != len(sources[kind]) for kind in indices):
            raise ValueError("Media occurrence count changed")
        assert_no_visual_media(result)
        before, after = audio_hash(parts), audio_hash(result)
        if before != after:
            raise ValueError("Audio bytes, ordering or count changed")
        atomic_json(self.root / "caption_inputs" / f"{item['id']:03d}.json", {
            "item_id": item["id"], "images": images, "videos": videos,
            "image_payload_count": 0, "video_payload_count": 0,
            "audio_sha256_before": before, "audio_sha256_after": after,
            "control_native_media_sha256": baseline_hash,
        })
        self.ledger.register(item["id"], images, videos, before)

        return result

    async def close(self) -> None:
        pass
