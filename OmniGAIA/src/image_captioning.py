"""Замена отдельных изображений описаниями локального CapRL; видео и аудио сохраняются."""
import asyncio
import base64
import hashlib
import json
from pathlib import Path

from openrouter_baseline import ROOT, atomic_json
from caption_metrics import assert_no_images
from caption_protocol import protocol


def load_prepared_captions(directory: Path, model: str, input_sha256: str) -> dict:
    """Verify a frozen, model-specific caption bundle before any API requests."""

    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["model"] != model or manifest["input_sha256"] != input_sha256:
        raise ValueError("Prepared captions belong to another model or dataset")
    records = {}
    for name, digest in manifest["files_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Invalid prepared caption filename")
        path = directory / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Prepared caption file failed verification: " + name)
        for record in json.loads(path.read_text())["images"]:
            occurrence = record["occurrence_id"]
            if occurrence in records or record["protocol"] != manifest["protocol"]:
                raise ValueError("Duplicate caption or inconsistent counting protocol")
            records[occurrence] = record
    if len(records) != manifest["image_occurrences"]:
        raise ValueError("Prepared caption coverage is incomplete")

    return {
        "protocol": manifest["protocol"], "records": records,
        "baseline_protocol": manifest["baseline_protocol"],
        "manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
    }


def validate_paired_protocol(manifest: dict, baseline_protocol: dict) -> dict:

    differences = [key for key, value in baseline_protocol.items() if manifest[key] != value]
    if differences:
        raise ValueError("Caption experiment differs from native baseline: " + ", ".join(differences))

    return {"passed": True, "matched_fields": list(baseline_protocol),
            "intentional_change": "Only still-image payloads replaced by fixed CapRL captions; accounting is observational"}


class CaptioningAdapter:
    def __init__(self, run_dir, ledger, prepared_captions=None):
        self.root = Path(run_dir)
        self.ledger = ledger
        self.prepared_captions = prepared_captions
        self.process = None
        self.lock = asyncio.Lock()
        self.log = None

    async def request(self, data):
        async with self.lock:
            if self.process is None:
                self.root.mkdir(parents=True, exist_ok=True)
                self.log = (self.root / "caption_worker.log").open("a")
                self.process = await asyncio.create_subprocess_exec(
                    str(ROOT.parent / ".venv-caption/bin/python"), "-u", str(ROOT / "src/caption_worker.py"),
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=self.log,
                    limit=4 * 1024**2)
            try:
                self.process.stdin.write((json.dumps(data) + "\n").encode())
                await self.process.stdin.drain()
                line = await self.process.stdout.readline()
            except BaseException:
                # После таймаута нельзя прочитать ответ старого изображения как новый.
                await self.close()
                raise
            if not line:
                await self.close()
                raise RuntimeError("Процесс captioner завершился; см. caption_worker.log")
            result = json.loads(line)
            if "error" in result:
                raise RuntimeError("Captioner: " + result["error"])
            return result

    async def transform(self, item, parts):
        result, images = [], []
        sources = [m["path"] for m in item["omni_modal_input"] if m["type"] == "image"]
        index = 0
        for part in parts:
            if part.get("type") != "image_url":
                result.append(part)
                continue
            index += 1
            if self.prepared_captions is None:
                record = await self.request({"image": part["image_url"]["url"], "index": index})
            else:
                record = dict(self.prepared_captions["records"][f"{item['id']}:{index}"])
                header, encoded = part["image_url"]["url"].split(",", 1)
                if not header.startswith("data:image/") or not header.endswith(";base64"):
                    raise ValueError("Expected the original inline image")
                digest = hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()
                if digest != record["image_sha256"] or sources[index - 1] != record["source_path"]:
                    raise ValueError("Prepared caption does not match the actual image")
            record.update(occurrence_id=f"{item['id']}:{index}", source_path=sources[index - 1])
            if not record.get("eos_finished") or not record.get("caption", "").strip():
                raise RuntimeError("Caption не завершён или пуст; исходное изображение запрещено")
            images.append(record)
            result.append({"type": "text", "text": record["caption_block"]})
        if index != len(sources):
            raise RuntimeError("Число заменённых изображений не совпало с метаданными")
        assert_no_images(result)
        def other_media_hash(value):
            media = [p for p in value if p.get("type") in {"video_url", "input_audio"}]
            return hashlib.sha256(json.dumps(media, sort_keys=True).encode()).hexdigest()
        before, after = other_media_hash(parts), other_media_hash(result)
        if before != after:
            raise RuntimeError("Видео или аудио изменились при captioning")
        atomic_json(self.root / "caption_inputs" / f"{item['id']:03d}.json", {
            "item_id": item["id"], "images": images, "image_payloads_after": 0,
            "other_media_sha256_before": before, "other_media_sha256_after": after})
        self.ledger.register(item["id"], images)
        return result

    async def close(self):
        if self.process:
            if self.process.returncode is None:
                self.process.stdin.close()
                try:
                    await asyncio.wait_for(self.process.wait(), 20)
                except asyncio.TimeoutError:
                    self.process.terminate()
                    await self.process.wait()
            self.log.close()
            self.process = None
            self.log = None
