"""Local image/video counterfactuals, audited for every actual HTTP attempt."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import uuid


def assert_no_visual_media(value) -> None:

    if isinstance(value, dict):
        forbidden = {"image_url", "input_image", "image", "video_url", "input_video", "video"}
        if value.get("type") in forbidden or {"image_url", "video_url"} & value.keys():
            raise ValueError("Image/video payload is forbidden in the main model context")
        for child in value.values():
            assert_no_visual_media(child)
    elif isinstance(value, list):
        for child in value:
            assert_no_visual_media(child)
    elif isinstance(value, str) and ("data:image/" in value or "data:video/" in value):
        raise ValueError("Visual bytes reached the main model context")


def audio_hash(parts: list[dict]) -> str:

    audio = [part for part in parts if part["type"] == "input_audio"]

    return hashlib.sha256(json.dumps(audio, sort_keys=True).encode()).hexdigest()


class CaptionLedger:
    def __init__(self, run_dir: Path):

        self.root = Path(run_dir)
        self.path = self.root / "caption_transmissions.jsonl"
        self.records = {}

    def register(self, item_id, images: list[dict], videos: list[dict] | None = None,
                 expected_audio_hash: str | None = None) -> None:

        self.records[str(item_id)] = {
            "images": images, "videos": videos or [],
            "audio_sha256": expected_audio_hash or audio_hash([]),
        }

    def append(self, event: dict) -> None:

        self.root.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), **event}) + "\n")

    def before_send(self, item_id, messages: list[dict], attempt: int) -> str:

        assert_no_visual_media(messages)
        registered = self.records[str(item_id)]
        parts = [part for message in messages if message["role"] == "user"
                 if isinstance(message.get("content"), list) for part in message["content"]]
        all_parts = [part for message in messages if isinstance(message.get("content"), list)
                     for part in message["content"]]
        if audio_hash(all_parts) != registered["audio_sha256"]:
            raise ValueError("Native audio changed before an HTTP attempt")
        blocks = Counter(part["text"] for part in parts if part["type"] == "text")
        request_id = str(uuid.uuid4())
        event = {"event": "send", "request_id": request_id, "item_id": item_id,
                 "attempt": attempt, "image_payload_count": 0, "video_payload_count": 0,
                 "audio_payload_count": sum(part["type"] == "input_audio" for part in all_parts),
                 "audio_sha256": registered["audio_sha256"]}
        for kind in ("image", "video"):
            event[kind + "s"] = []
            for record in registered[kind + "s"]:
                if blocks[record["caption_block"]] != 1:
                    raise ValueError("Caption is absent, modified or duplicated")
                event[kind + "s"].append({key: record[key] for key in (
                    "occurrence_id", f"{kind}_sha256", f"{kind}_tokens_single", "caption_tokens_single")})
        self.append(event)

        return request_id

    def received(self, request_id: str, body: dict) -> None:

        self.append({"event": "response", "request_id": request_id,
                     "generation_id": body.get("id"), "usage": body.get("usage", {}),
                     "has_error": bool(body.get("error"))})


def summarize_caption_tokens(run_dir: Path, expected_images: int | None = None) -> dict:

    root = Path(run_dir)
    records = {"image": {}, "video": {}}
    for path in sorted((root / "caption_inputs").glob("*.json")):
        item = json.loads(path.read_text())
        for kind in records:
            for row in item[kind + "s"]:
                records[kind][row["occurrence_id"]] = {
                    key: row[key] for key in ("occurrence_id", f"{kind}_tokens_single", "caption_tokens_single")}
    counts = {kind: Counter() for kind in records}
    sends, responses = 0, 0
    path = root / "caption_transmissions.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["event"] == "response":
                responses += 1
                continue
            sends += 1
            if row["image_payload_count"] or row["video_payload_count"]:
                raise ValueError("Visual payload violation in the ledger")
            for kind in counts:
                counts[kind].update(record["occurrence_id"] for record in row[kind + "s"])
    result = {"main_request_attempts": sends, "responses_with_json": responses,
              "image_payload_count": 0, "video_payload_count": 0,
              "note": "Local MiMo estimates, not API usage; every attempted transmission included, including retries."}
    for kind, occurrences in records.items():
        result[kind + "s"] = {
            "prepared_occurrences": len(occurrences),
            "transmissions": sum(counts[kind].values()),
            "native_tokens_once": sum(row[f"{kind}_tokens_single"] for row in occurrences.values()),
            "caption_tokens_once": sum(row["caption_tokens_single"] for row in occurrences.values()),
            "native_tokens_total": sum(row[f"{kind}_tokens_single"] * counts[kind][key]
                                       for key, row in occurrences.items()),
            "caption_tokens_total": sum(row["caption_tokens_single"] * counts[kind][key]
                                        for key, row in occurrences.items()),
        }

    return result
