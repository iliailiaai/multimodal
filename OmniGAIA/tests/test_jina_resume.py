"""A Reader access change must be explicit and preserve the original results."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_openrouter_baseline import update_jina_reader_mode


class JinaResumeTests(unittest.TestCase):
    def test_unapproved_mode_change_keeps_manifest_unchanged(self):

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = {"jina_reader_mode": "anonymous", "item_ids": [1]}
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest))
            original = path.read_bytes()

            with self.assertRaisesRegex(RuntimeError, "Режим Jina отличается"):
                update_jina_reader_mode(manifest, root, "authenticated", allow_change=False)

            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(manifest["jina_reader_mode"], "anonymous")

    def test_explicit_change_records_preserved_answers_and_is_idempotent(self):

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "items").mkdir()
            results = [
                {"id": 1, "status": "completed", "llm_equal": 0, "output": "wrong"},
                {"id": 2, "status": "completed", "llm_equal": 1, "output": "right"},
                {"id": 3, "status": "blocked", "error": "Jina: HTTP 401"},
            ]
            original_items = {}
            for result in results:
                path = root / "items" / f"{result['id']:03d}.json"
                path.write_text(json.dumps(result))
                original_items[path] = path.read_bytes()
            manifest = {"jina_reader_mode": "anonymous", "item_ids": [1, 2, 3, 4]}

            update_jina_reader_mode(manifest, root, "authenticated", allow_change=True)
            saved = json.loads((root / "manifest.json").read_text())
            self.assertEqual(saved["jina_reader_mode"], "authenticated")
            change = saved["jina_reader_mode_changes"][0]
            self.assertEqual(change["from"], "anonymous")
            self.assertEqual(change["to"], "authenticated")
            self.assertEqual(change["preserved_completed_item_ids"], [1, 2])
            for path, original in original_items.items():
                self.assertEqual(path.read_bytes(), original)

            update_jina_reader_mode(saved, root, "authenticated", allow_change=False)
            self.assertEqual(len(saved["jina_reader_mode_changes"]), 1)


if __name__ == "__main__":
    unittest.main()
