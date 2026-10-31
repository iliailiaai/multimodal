"""Frozen caption identity and Gateway image exclusion on every HTTP attempt."""

import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from caption_metrics import CaptionLedger, summarize_caption_tokens
from gateway_client import GatewayClient, MODEL
from image_captioning import CaptioningAdapter, load_prepared_captions, validate_paired_protocol
from openrouter_baseline import atomic_json


class MimoCaptionTests(unittest.IsolatedAsyncioTestCase):
    async def test_gateway_guards_retries_and_tool_steps_but_excludes_judge(self):

        with tempfile.TemporaryDirectory() as directory:
            ledger = CaptionLedger(directory)
            row = {"occurrence_id": "8:1", "image_sha256": "sha", "caption_block": "A bird.",
                   "image_tokens_single": 262, "caption_tokens_single": 3}
            ledger.register(8, [row])
            client = GatewayClient("fake", "", "fake", Path(directory) / "requests.jsonl",
                                   api_base="https://example.test/v1")
            await client.http.aclose()
            calls = []

            def respond(request):
                calls.append(json.loads(request.content))
                if len(calls) == 1:
                    return httpx.Response(503)
                return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

            client.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            client.caption_ledger = ledger
            messages = [{"role": "user", "content": [{"type": "text", "text": "A bird."}]}]
            try:
                with patch("gateway_client.asyncio.sleep", new_callable=AsyncMock):
                    await client.complete(MODEL, messages, item_id=8)
                    await client.complete(MODEL, messages + [{"role": "assistant", "content": "step"}], item_id=8)
                client.judge.complete = AsyncMock(return_value=({}, {}))
                await client.complete("judge", [], judge=True)
                with self.assertRaises(ValueError):
                    await client.complete(MODEL, [{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.test/image.png"}}
                    ]}], item_id=8)
                self.assertEqual(len(calls), 3)
                stats = summarize_caption_tokens(directory, 1)
                self.assertEqual(stats["main_request_attempts"], 3)
                self.assertEqual(stats["image_tokens_total"], 786)
                self.assertEqual(stats["caption_tokens_total"], 9)
            finally:
                await client.close()

    async def test_prepared_caption_checks_image_bytes_and_preserves_other_media(self):

        raw = b"original-image"
        row = {"occurrence_id": "8:1", "source_path": "images/a.jpg",
               "image_sha256": hashlib.sha256(raw).hexdigest(), "caption": "A bird.",
               "caption_block": "Image 1: A bird.", "eos_finished": True}
        image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}}
        video = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AA"}}
        audio = {"type": "input_audio", "input_audio": {"data": "AA", "format": "mp3"}}
        item = {"id": 8, "omni_modal_input": [{"type": "image", "path": "images/a.jpg"}]}
        with tempfile.TemporaryDirectory() as directory:
            adapter = CaptioningAdapter(directory, CaptionLedger(directory), {"records": {"8:1": row}})
            adapter.request = AsyncMock(side_effect=AssertionError("Frozen captions must not be regenerated"))
            result = await adapter.transform(item, [image, video, audio])
            self.assertEqual(result[0], {"type": "text", "text": row["caption_block"]})
            self.assertIs(result[1], video)
            self.assertIs(result[2], audio)
            image["image_url"]["url"] = "data:image/jpeg;base64,Y2hhbmdlZA=="
            with self.assertRaisesRegex(ValueError, "actual image"):
                await adapter.transform(item, [image])

    def test_modified_frozen_file_rejected_before_run(self):

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "008.json"
            atomic_json(path, {"images": []})
            atomic_json(root / "manifest.json", {
                "model": MODEL, "input_sha256": "dataset", "image_occurrences": 0,
                "protocol": {}, "baseline_protocol": {},
                "files_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
            })
            self.assertEqual(load_prepared_captions(root, MODEL, "dataset")["records"], {})
            path.write_text('{"images": [1]}')
            with self.assertRaisesRegex(ValueError, "verification"):
                load_prepared_captions(root, MODEL, "dataset")

    def test_pairing_rejects_a_generation_change_but_allows_caption_mode(self):

        baseline = {"model": MODEL, "max_tokens": 20480, "active_perception": False}
        candidate = {**baseline, "image_mode": "image_captioning"}
        self.assertTrue(validate_paired_protocol(candidate, baseline)["passed"])
        candidate["max_tokens"] = 4096
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            validate_paired_protocol(candidate, baseline)


if __name__ == "__main__":
    unittest.main()
