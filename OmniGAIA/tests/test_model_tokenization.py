"""Guard model/tokenizer binding and the boundary between text and API usage."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gateway_client import GatewayClient
from model_tokenization import ModelTokenCounter, load_token_counter, tokenizer_spec


class TokenizationTests(unittest.IsolatedAsyncioTestCase):
    def test_model_change_selects_a_different_pinned_tokenizer(self):

        mimo = tokenizer_spec("xiaomi/mimo-v2.6-flash")
        nemo = tokenizer_spec("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free")
        self.assertNotEqual(mimo["repo"], nemo["repo"])
        self.assertNotEqual(mimo["sha256"]["tokenizer.json"], nemo["sha256"]["tokenizer.json"])
        self.assertEqual(len(mimo["revision"]), 40)
        with self.assertRaisesRegex(ValueError, "No verified HF tokenizer mapping"):
            tokenizer_spec("unknown/new-model")

    def test_mismatched_counter_is_rejected_before_api_access(self):

        with self.assertRaisesRegex(ValueError, "must match"):
            GatewayClient("unused", "", "unused", Path("unused"),
                          api_base="https://api.example.test/v1",
                          token_counter=SimpleNamespace(model="wrong-model"))

    async def test_corrupted_cache_is_rejected(self):

        model = "xiaomi/mimo-v2.6-flash"
        spec = tokenizer_spec(model)
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            folder = cache / spec["repo"].replace("/", "--") / spec["revision"]
            folder.mkdir(parents=True)
            (folder / "tokenizer.json").write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "hash check"):
                await load_token_counter(model, cache)

    def test_media_bytes_are_never_counted_as_text(self):

        class CharacterCounter:
            def encode(self, text, add_special_tokens):
                return SimpleNamespace(ids=list(range(len(text))))

        with patch("model_tokenization.version", return_value="test"):
            counter = ModelTokenCounter("test", CharacterCounter(), {})
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,PRIVATE_BYTES"}},
            {"type": "input_audio", "input_audio": {"data": "PRIVATE_BYTES", "format": "mp3"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,PRIVATE_BYTES"}},
        ]}]
        result = counter.count_input(messages, None)
        self.assertEqual(result["text_tokens"], 5)
        self.assertEqual((result["image_parts"], result["audio_parts"], result["video_parts"]), (1, 1, 1))
        self.assertIsNone(result["media_tokens"])
        self.assertIsNone(result["chat_template_tokens"])
        self.assertNotIn("PRIVATE_BYTES", json.dumps(result))

        output = counter.count_output({"content": "answer", "reasoning_content": "thought"})
        self.assertEqual(output["text_tokens"], 13)
