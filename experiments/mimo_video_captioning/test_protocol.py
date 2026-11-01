"""Contract checks for media removal, audio preservation, retries and exclusions."""

import asyncio
import base64
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "OmniGAIA/outputs/mimo_caprl_fixed130/source_snapshot/src"))
sys.path.insert(0, str(Path(__file__).with_name("runtime")))

from video_captioning import CaptioningAdapter, native_media_hash, validate_paired_protocol
from video_caption_metrics import CaptionLedger, summarize_caption_tokens
from video_comparison import compare_results


class VideoProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):

        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.item = {"id": 7, "omni_modal_input": [
            {"type": "image", "path": "images/a.jpg"},
            {"type": "video", "path": "videos/b.mp4"}]}
        self.parts = [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b"image").decode()}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b"video").decode()}},
            {"type": "input_audio", "input_audio": {"data": "YWJj", "format": "mp3"}},
        ]
        self.image = {"occurrence_id": "7:1", "source_path": "images/a.jpg", "eos_finished": True,
                      "caption": "image description", "caption_block": "[Image 1 description]\nimage description\n[/Image 1 description]",
                      "image_sha256": hashlib.sha256(b"image").hexdigest(),
                      "image_tokens_single": 20, "caption_tokens_single": 15}
        self.video = {"occurrence_id": "7:1", "source_path": "videos/b.mp4", "eos_finished": True,
                      "caption": "video description", "caption_block": "[Video 1 description]\nvideo description\n[/Video 1 description]",
                      "video_sha256": hashlib.sha256(b"video").hexdigest(),
                      "video_tokens_single": 1000, "caption_tokens_single": 500}
        self.prepared = {"records": {"7:1": self.image}, "video_records": {"7:1": self.video},
                         "native_media_hashes": {"7": native_media_hash(self.parts)}}
        self.ledger = CaptionLedger(self.root)
        self.adapter = CaptioningAdapter(self.root, self.ledger, self.prepared)

    async def asyncTearDown(self):
        self.temp.cleanup()

    async def test_transform_and_each_attempt_preserve_audio_and_count_separately(self):

        parts = await self.adapter.transform(self.item, self.parts)
        self.assertEqual([row["type"] for row in parts], ["text", "text", "input_audio"])
        self.assertEqual(parts[-1], self.parts[-1])
        messages = [{"role": "user", "content": parts}, {"role": "user", "content": "Give final answer."}]
        self.ledger.before_send(7, messages, 1)
        self.ledger.before_send(7, messages, 2)
        metrics = summarize_caption_tokens(self.root)
        self.assertEqual(metrics["images"]["native_tokens_total"], 40)
        self.assertEqual(metrics["videos"]["native_tokens_total"], 2000)
        self.assertEqual(metrics["videos"]["caption_tokens_total"], 1000)
        self.assertEqual(metrics["video_payload_count"], 0)

    async def test_tool_returned_visual_payload_is_blocked_before_http(self):

        parts = await self.adapter.transform(self.item, self.parts)
        for original in self.parts[:2]:
            messages = [{"role": "user", "content": parts}, {"role": "tool", "content": [original]}]
            with self.assertRaisesRegex(ValueError, "payload is forbidden"):
                self.ledger.before_send(7, messages, 1)
            messages[-1]["content"] = json.dumps(original)
            with self.assertRaisesRegex(ValueError, "Visual bytes"):
                self.ledger.before_send(7, messages, 1)
        self.assertFalse(self.ledger.path.exists())

    async def test_modified_audio_and_caption_are_rejected_on_resend(self):

        parts = await self.adapter.transform(self.item, self.parts)
        bad = copy.deepcopy(parts)
        bad[-1]["input_audio"]["data"] = "ZGVm"
        with self.assertRaisesRegex(ValueError, "audio changed"):
            self.ledger.before_send(7, [{"role": "user", "content": bad}], 2)
        with self.assertRaisesRegex(ValueError, "absent, modified or duplicated"):
            self.ledger.before_send(7, [{"role": "user", "content": parts + [parts[0]]}], 2)

    async def test_control_media_mismatch_and_unfinished_caption_fail_closed(self):

        with self.assertRaisesRegex(ValueError, "differs from the frozen control"):
            await self.adapter.transform(self.item, self.parts[:-1])
        self.video["eos_finished"] = False
        with self.assertRaisesRegex(ValueError, "Incomplete caption"):
            await self.adapter.transform(self.item, self.parts)

    async def test_only_authorized_concurrency_difference_is_allowed(self):

        control = {"concurrency": 1, "max_turns": 50, "model": "same"}
        proposed = {**control, "concurrency": 4}
        self.assertTrue(validate_paired_protocol(proposed, control)["passed"])
        with self.assertRaises(ValueError):
            validate_paired_protocol({**proposed, "max_turns": 25}, control)

    async def test_anonymous_resume_requires_explicit_permission_and_keeps_other_limits(self):

        control = {"concurrency": 1, "max_turns": 50, "jina_reader_mode": "authenticated"}
        proposed = {**control, "concurrency": 4, "jina_reader_mode": "anonymous"}
        with self.assertRaises(ValueError):
            validate_paired_protocol(proposed, control)
        validation = validate_paired_protocol(proposed, control, allow_jina_mode_change=True)
        self.assertEqual(validation["authorized_parameter_changes"]["jina_reader_mode"],
                         {"control": "authenticated", "new": "anonymous"})
        with self.assertRaises(ValueError):
            validate_paired_protocol({**proposed, "max_turns": 25}, control, allow_jina_mode_change=True)
        with self.assertRaises(ValueError):
            validate_paired_protocol({**proposed, "jina_reader_mode": "unknown"}, control,
                                     allow_jina_mode_change=True)

    async def test_search_failure_is_excluded_even_if_judge_says_correct(self):

        results = [
            {"id": 1, "status": "completed", "llm_equal": 1, "tool_calls": [
                {"name": "web_search", "result": [{"error": "Search failed: HTTP 400"}]}]},
            {"id": 2, "status": "completed", "llm_equal": 0, "tool_calls": [
                {"name": "web_search", "result": {"error": "invalid model argument"}}]},
        ]
        comparison = compare_results(results, {"1": 0, "2": 1}, [1])
        self.assertEqual(comparison["search_failure_exclusions"], [1])
        self.assertEqual(comparison["all"]["judged_valid"], 1)
        self.assertEqual(comparison["all"]["correct_to_incorrect"], 1)
        self.assertEqual(comparison["video"]["paired_coverage"], 0)


if __name__ == "__main__":
    unittest.main()
