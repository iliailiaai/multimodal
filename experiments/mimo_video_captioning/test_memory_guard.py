"""Exercise the real process supervisor without loading a model."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from memory_guard import run_guarded


class MemoryGuardTests(unittest.TestCase):
    def run_worker(self, script: str, limit: float, timeout: float):

        with tempfile.TemporaryDirectory(prefix="caprl-guard-test-") as directory:
            output = Path(directory) / "guard"
            previous = signal.getsignal(signal.SIGTERM)
            code = run_guarded([sys.executable, "-c", script], output, limit, timeout)
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
            pid = json.loads((output / "process.json").read_text())["worker_pid"]
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
            result = json.loads((output / "guard_result.json").read_text())

        return code, result

    def test_memory_limit_stops_only_the_owned_worker(self):

        code, result = self.run_worker("import time; x=bytearray(128*1024*1024); time.sleep(10)", 0.06, 20)
        self.assertEqual(code, 125)
        self.assertEqual(result["reason"], "physical_footprint_limit")

    def test_timeout_reaps_the_worker(self):

        code, result = self.run_worker("import time; time.sleep(10)", 0.2, 0.3)
        self.assertEqual(code, 125)
        self.assertEqual(result["reason"], "time_limit")

    def test_worker_failure_is_reported_as_failure(self):

        code, result = self.run_worker("raise SystemExit(3)", 0.2, 20)
        self.assertEqual(code, 3)
        self.assertEqual(result["reason"], "worker_failed")

    def test_launch_failure_restores_signal_handlers(self):

        with tempfile.TemporaryDirectory(prefix="caprl-guard-test-") as directory:
            previous = signal.getsignal(signal.SIGTERM)
            with self.assertRaises(FileNotFoundError):
                run_guarded([str(Path(directory) / "missing")], Path(directory) / "guard", 1, 20)
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)

    def test_receipt_failure_still_reaps_the_worker(self):

        original_write = Path.write_text
        original_popen = subprocess.Popen
        workers = []

        def fail_receipt(path, text, *args, **kwargs):
            if path.name == "process.json":
                raise OSError("Simulated receipt write failure")
            return original_write(path, text, *args, **kwargs)

        def start_worker(*args, **kwargs):
            worker = original_popen(*args, **kwargs)
            workers.append(worker)
            return worker

        with tempfile.TemporaryDirectory(prefix="caprl-guard-test-") as directory:
            previous = signal.getsignal(signal.SIGTERM)
            with patch.object(Path, "write_text", fail_receipt), patch("memory_guard.subprocess.Popen", start_worker):
                with self.assertRaisesRegex(OSError, "receipt write failure"):
                    run_guarded([sys.executable, "-c", "import time; time.sleep(10)"],
                                Path(directory) / "guard", 1, 20)
            self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
            self.assertEqual(len(workers), 1)
            with self.assertRaises(ProcessLookupError):
                os.kill(workers[0].pid, 0)


if __name__ == "__main__":
    unittest.main()
