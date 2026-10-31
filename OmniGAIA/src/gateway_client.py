"""MiMo through Gateway; the existing OpenRouter judge is kept unchanged."""

import asyncio
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx

from openrouter_baseline import OpenRouterClient
from service_access import ServiceAccessError, check_service_access

MODEL = "xiaomi/mimo-v2.6-flash"


class GatewayClient:
    def __init__(self, token: str, pool: str, judge_key: str, request_log: Path,
                 *, api_base: str, model: str = MODEL, token_counter=None):

        self.token = token
        self.pool = pool
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.token_counter = token_counter
        if token_counter is not None and token_counter.model != model:
            raise ValueError("API model and tokenizer model must match")
        self.request_log = request_log
        self.http = httpx.AsyncClient(timeout=600, follow_redirects=True)
        self.judge = OpenRouterClient(judge_key, request_log)
        self.service_error = None
        self.caption_ledger = None

    def headers(self) -> dict[str, str]:
        result = {
            "Authorization": "Bearer " + self.token,
            "Host": urlsplit(self.api_base).hostname,
        }
        if self.pool:
            result["Ya-Pool"] = self.pool

        return result

    def redact(self, text: str) -> str:

        for secret in [self.token, self.pool, self.judge.key]:
            if secret:
                text = text.replace(secret, "<redacted>")

        return text

    async def close(self):

        await self.http.aclose()
        await self.judge.close()

    async def complete(self, model, messages, *, tools=None, tool_choice="auto",
                       max_tokens=20480, judge=False, item_id=None):

        if self.service_error:
            raise self.service_error
        if judge:
            return await self.judge.complete(
                model, messages, judge=True, max_tokens=max_tokens, item_id=item_id,
            )
        if model != self.model:
            raise ValueError("Request model differs from the configured model and tokenizer")

        payload = {
            "model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": 0.6, "top_p": 0.95,
        }
        if tools:
            payload.update(tools=tools, tool_choice=tool_choice)
        local_input = self.token_counter.count_input(messages, tools) if self.token_counter else None

        for attempt in range(4):
            started = time.monotonic()
            record = {"item_id": item_id, "model": model, "backend": "gateway",
                      "judge": False, "attempt": attempt + 1}
            if local_input is not None:
                record["local_token_estimate"] = {"input": local_input}
            caption_request = (
                self.caption_ledger.before_send(item_id, messages, attempt + 1)
                if self.caption_ledger is not None else None
            )
            try:
                response = await self.http.post(
                    self.api_base + "/chat/completions", headers=self.headers(), json=payload,
                )
            except httpx.TransportError as exc:
                self.record({**record, "error_type": type(exc).__name__, "usage_reported": False})
                if attempt == 3:
                    raise RuntimeError("Gateway transport failed after four attempts") from None
                await asyncio.sleep(2 ** (attempt + 1))
                continue

            record.update(http_status=response.status_code,
                          elapsed_seconds=round(time.monotonic() - started, 3))
            if response.status_code != 200:
                detail = self.redact(response.text)[:2000]
                self.record({**record, "error": detail, "usage_reported": False})
                check_service_access("Gateway", response.status_code)
                if response.status_code == 429 and "quota exceeded" in detail.lower():
                    raise ServiceAccessError("Gateway quota", 429)
                if response.status_code in {429, 500, 502, 503, 504} and attempt < 3:
                    await asyncio.sleep(max(10, 10 * (attempt + 1)))
                    continue
                raise RuntimeError(f"Gateway HTTP {response.status_code}: {detail}")

            body = response.json()
            if caption_request is not None:
                self.caption_ledger.received(caption_request, body)
            if body.get("error") or not body.get("choices"):
                self.record({**record, "error": self.redact(str(body.get("error"))), "usage_reported": False})
                raise RuntimeError("Gateway returned an error or no choices")
            choice = body["choices"][0]
            record.update(id=body.get("id"), usage=body.get("usage", {}),
                          usage_reported=bool(body.get("usage")),
                          finish_reason=choice.get("finish_reason"))
            if self.token_counter:
                record["local_token_estimate"]["output"] = self.token_counter.count_output(choice["message"])
            self.record(record)
            if choice.get("finish_reason") == "error" or choice.get("error"):
                raise RuntimeError("Gateway provider returned an error finish reason")

            return choice["message"], record

    def record(self, record: dict):

        self.request_log.parent.mkdir(parents=True, exist_ok=True)
        with self.request_log.open("a") as stream:
            stream.write(self.redact(json.dumps(record, ensure_ascii=False)) + "\n")
