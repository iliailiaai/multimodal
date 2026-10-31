"""Gateway routing, native media preservation, and quota stop conditions."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gateway_client import GatewayClient, MODEL
from service_access import ServiceAccessError
from run_mimo_experiment import usage_by_service


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_media_and_tools_are_preserved(self):

        with tempfile.TemporaryDirectory() as directory:
            client = GatewayClient("gateway-secret", "pool-secret", "judge-secret", Path(directory) / "requests.jsonl", api_base="https://api.example.test/v1")
            await client.http.aclose()
            sent = []

            def respond(request):
                sent.append(request)
                return httpx.Response(200, json={
                    "choices": [{"finish_reason": "stop", "message": {"content": "OK"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3},
                })

            client.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            parts = [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA"}},
                {"type": "input_audio", "input_audio": {"data": "AA", "format": "mp3"}},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}},
            ]
            try:
                await client.complete(MODEL, [{"role": "user", "content": parts}], tools=[{"type": "function"}])
                payload = json.loads(sent[0].content)
                self.assertEqual(payload["messages"][0]["content"], parts)
                self.assertEqual(sent[0].headers["Ya-Pool"], "pool-secret")
                self.assertNotIn("provider", payload)
                self.assertNotIn("top_k", payload)
                usage = usage_by_service(client.request_log)["gateway_agent"]
                self.assertEqual(usage["input_tokens"], 12)
                self.assertEqual(usage["requests_without_cost"], 1)
            finally:
                await client.close()

    async def test_exhausted_quota_stops_without_retry_or_secret_leak(self):

        with tempfile.TemporaryDirectory() as directory:
            client = GatewayClient("gateway-secret", "pool-secret", "judge-secret", Path(directory) / "requests.jsonl", api_base="https://api.example.test/v1")
            await client.http.aclose()
            client.http = httpx.AsyncClient(transport=httpx.MockTransport(
                lambda request: httpx.Response(429, json={"error": "Quota exceeded gateway-secret pool-secret"})
            ))
            try:
                with patch("gateway_client.asyncio.sleep", new_callable=AsyncMock) as sleep:
                    with self.assertRaises(ServiceAccessError):
                        await client.complete(MODEL, [])
                    sleep.assert_not_called()
                log = client.request_log.read_text()
                self.assertNotIn("gateway-secret", log)
                self.assertNotIn("pool-secret", log)
                self.assertEqual(len(log.splitlines()), 1)
            finally:
                await client.close()

    async def test_judge_stays_on_openrouter(self):

        with tempfile.TemporaryDirectory() as directory:
            client = GatewayClient("token", "pool", "judge-key", Path(directory) / "requests.jsonl", api_base="https://api.example.test/v1")
            try:
                client.judge.complete = AsyncMock(return_value=({"content": "Correct"}, {}))
                await client.complete("deepseek/deepseek-v3.2", [], judge=True)
                client.judge.complete.assert_awaited_once()
            finally:
                await client.close()
