"""Pinned HF tokenizers for local text estimates, separate from API usage."""

import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import httpx


REGISTRY = Path(__file__).with_name("model_tokenizers.json")


def tokenizer_spec(model: str) -> dict:

    registry = json.loads(REGISTRY.read_text())
    if model not in registry:
        raise ValueError(f"No verified HF tokenizer mapping for API model {model}")

    return registry[model]


async def load_token_counter(model: str, cache: Path):

    spec = tokenizer_spec(model)
    directory = cache / spec["repo"].replace("/", "--") / spec["revision"]
    directory.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        for name, expected in spec["sha256"].items():
            path = directory / name
            if not path.exists():
                url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{name}"
                response = await client.get(url)
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != expected:
                    raise ValueError(f"Downloaded tokenizer file failed hash check: {name}")
                temporary = path.with_suffix(path.suffix + ".partial")
                temporary.write_bytes(response.content)
                temporary.replace(path)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Cached tokenizer file failed hash check: {path.name}")

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    return ModelTokenCounter(model, tokenizer, spec)


class ModelTokenCounter:
    def __init__(self, model, tokenizer, spec):

        self.model = model
        self.tokenizer = tokenizer
        self.provenance = {
            "api_model": model, **spec, "library": "tokenizers",
            "library_version": version("tokenizers"),
            "method": "Encode each visible text block without added special tokens; compact JSON for tool schemas",
            "scope": "Local text estimates only. Chat-template overhead and image/audio/video tokens are not estimated. API usage is authoritative.",
            "provider_tokenizer_verified": False,
        }

    def count_text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def message_counts(self, message: dict) -> dict:

        result = {"text_tokens": 0, "image_parts": 0, "audio_parts": 0, "video_parts": 0}
        content = message.get("content")
        if isinstance(content, str):
            result["text_tokens"] += self.count_text(content)
        elif content is not None:
            for part in content:
                kind = part["type"]
                if kind == "text":
                    result["text_tokens"] += self.count_text(part["text"])
                elif kind in {"image_url", "input_audio", "video_url"}:
                    field = {"image_url": "image_parts", "input_audio": "audio_parts", "video_url": "video_parts"}[kind]
                    result[field] += 1
                else:
                    raise ValueError(f"Unsupported content part for token accounting: {kind}")

        reasoning = message.get("reasoning_content") or message.get("reasoning")
        if reasoning:
            result["text_tokens"] += self.count_text(reasoning)
        for call in message.get("tool_calls", []):
            result["text_tokens"] += self.count_text(call["function"]["name"])
            result["text_tokens"] += self.count_text(call["function"]["arguments"])

        return result

    def count_input(self, messages: list, tools: list | None) -> dict:

        totals = {"text_tokens": 0, "image_parts": 0, "audio_parts": 0, "video_parts": 0}
        for message in messages:
            for field, count in self.message_counts(message).items():
                totals[field] += count
        schemas = json.dumps(tools, ensure_ascii=False, separators=(",", ":")) if tools else ""
        totals["tool_schema_tokens"] = self.count_text(schemas)
        totals["media_tokens"] = None
        totals["chat_template_tokens"] = None

        return totals

    def count_output(self, message: dict) -> dict:
        return self.message_counts(message)
