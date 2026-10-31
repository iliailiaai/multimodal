"""Exercise the actual Linux boundary used inside the MiMo container."""

import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tools.isolated_code_executor import isolated_code_executor


@unittest.skipUnless(sys.platform == "linux" and shutil.which("bwrap"), "Linux bubblewrap integration")
class LinuxSandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_scientific_calculation(self):

        result = await isolated_code_executor("print(np.arange(5).sum())")
        self.assertEqual(result["stdout"], "10")
        self.assertIsNone(result["error"])

    async def test_parent_environment_is_not_inherited(self):

        with patch.dict(os.environ, OMNIGAIA_TEST_SENTINEL="private"):
            result = await isolated_code_executor(
                "import os\nprint(os.environ.get('OMNIGAIA_TEST_SENTINEL', 'absent'))"
            )
        self.assertEqual(result["stdout"], "absent")
        self.assertIsNone(result["error"])

    async def test_parent_files_are_not_mounted(self):

        with tempfile.TemporaryDirectory() as directory:
            sentinel = Path(directory) / "sentinel.txt"
            sentinel.write_text("private")
            for mode in ["r", "w"]:
                result = await isolated_code_executor(f"open({str(sentinel)!r}, {mode!r})")
                self.assertIn("FileNotFoundError", result["error"])
            self.assertEqual(sentinel.read_text(), "private")

        result = await isolated_code_executor("import os\nprint(os.path.exists('/app/OmniGAIA/data'))")
        self.assertEqual(result["stdout"], "False")

    async def test_network_has_no_external_route(self):

        result = await isolated_code_executor(
            "import socket\nsocket.create_connection(('198.51.100.1', 80), timeout=1)"
        )
        self.assertIn("Network is unreachable", result["error"])
