"""Проверка и сборка входов двух прогонов Qwen из сохранённых медиа."""
import base64
import hashlib
import json
from pathlib import Path


def read(path: Path):
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenInputs:
    def __init__(self, root: Path, media_cache: Path):

        self.root = root
        self.cache = media_cache
        self.bundle = root / "data/mimo_caprl_video_fixed130"
        self.control = root / "outputs/openrouter_qwen38_fixed130"
        self.manifest = read(self.bundle / "manifest.json")
        self.protocol = read(self.control / "original_full_run_manifest.json")
        self.subset = read(self.control / "subset_manifest.json")
        self.metadata = root / "data/omnigaia_fixed130/metadata.json"
        self.items = read(self.metadata)

        if [item["id"] for item in self.items] != self.subset["item_ids"] or len(self.items) != 130:
            raise ValueError("Изменился состав или порядок 130 задач.")
        if digest(self.metadata) != self.subset["metadata_sha256"] or digest(self.metadata) != self.manifest["input_sha256"]:
            raise ValueError("Изменились данные задач.")
        if self.protocol["dataset_revision"] != self.subset["dataset_revision"]:
            raise ValueError("Изменилась ревизия датасета.")

        for name, expected in self.protocol["source_sha256"].items():
            if digest(self.control / "source_snapshot" / name) != expected:
                raise ValueError(f"Изменился исходный код контроля: {name}")

        for name, expected in self.manifest["files_sha256"].items():
            path = (self.bundle / name).resolve()
            if not path.is_relative_to(self.bundle.resolve()) or digest(path) != expected:
                raise ValueError(f"Изменился файл подготовленного набора: {name}")

        self.videos = {}
        for name in self.manifest["video_record_files"]:
            record = read(self.bundle / name)
            self.videos[record["occurrence_id"]] = record

    def audio(self, source: dict) -> dict:

        relative = "audios/" + Path(source["path"]).name
        identity = f"gemini-preprocess-v1:{self.protocol['dataset_revision']}:{relative}:audio"
        key = hashlib.sha256(identity.encode()).hexdigest()
        part, = read(self.cache / (key + ".json"))

        if part["type"] != "input_audio":
            raise ValueError("В кэше отсутствует исходное аудио.")

        return part

    def parts(self, item: dict, video_captions: bool) -> list[dict]:

        item_id = item["id"]
        images = iter(read(self.bundle / "images" / f"{item_id:03}.json")["images"])
        result = []
        video_index = 0

        for source in item["omni_modal_input"]:
            kind = source["type"]

            if kind == "audio":
                part = self.audio(source)
                result.append(part)
                continue

            if kind == "image":
                record = next(images)
            elif kind == "video":
                video_index += 1
                record = self.videos[f"{item_id}:{video_index}"]
            else:
                raise ValueError(f"Неизвестный тип входа: {kind}")

            if record["source_path"] != source["path"] or not record["eos_finished"] or not record["caption"].strip():
                raise ValueError(f"Описание не соответствует медиа задачи {item_id}")
            block = {"type": "text", "text": record["caption_block"]}

            if kind == "image":
                result.append(block)
                continue

            video = base64.b64encode((self.bundle / record["video_file"]).read_bytes()).decode()
            audio = base64.b64encode((self.bundle / record["audio_file"]).read_bytes()).decode()
            video_part = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + video}}
            audio_part = {"type": "input_audio", "input_audio": {"data": audio, "format": record["audio_format"]}}
            result.extend([block if video_captions else video_part, audio_part])

        if next(images, None) is not None:
            raise ValueError(f"Лишние описания изображений: {item_id}")

        return result


def validate_pair(inputs: FrozenInputs) -> dict:

    image_count = video_count = audio_count = 0
    mismatches = []
    for item in inputs.items:
        first = inputs.parts(item, False)
        second = inputs.parts(item, True)
        historical = read(inputs.control / "items" / f"{item['id']:03}.json")
        original = historical["messages"][1]["content"][1:]

        for old, left, right in zip(original, first, second, strict=True):
            kind = left["type"]
            if kind in {"video_url", "input_audio"}:
                field = "url" if kind == "video_url" else "data"
                payload = left[kind][field]
                if old[kind][field] != f"<media:{len(payload)} characters>" and old[kind][field] != payload:
                    mismatches.append({"item_id": item["id"], "part": kind})
            elif old["type"] != "image_url":
                raise ValueError("Изменился порядок отдельных изображений.")

            if left["type"] == "video_url":
                if right["type"] != "text":
                    raise ValueError("Ожидалось описание видео.")
                video_count += 1
            elif left != right or left["type"] not in {"input_audio", "text"}:
                raise ValueError("Между вариантами изменилось что-то кроме видео.")
            elif left["type"] == "text":
                image_count += 1
            else:
                audio_count += 1

    if (image_count, video_count, audio_count) != (100, 56, 150):
        raise ValueError("Неполное покрытие медиа.")

    return {"tasks": 130, "image_captions": image_count, "videos": video_count,
            "identical_audio_parts": audio_count, "historical_size_differences": mismatches,
            "bundle_sha256": digest(inputs.bundle / "manifest.json")}
