"""Supervise one local caption worker using macOS physical footprint, including Metal."""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import time


class RusageInfoV2(ctypes.Structure):
    """The public rusage_info_v2 layout from the macOS SDK's sys/resource.h."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
            "pageins", "wired_size", "resident_size", "phys_footprint",
            "proc_start_abstime", "proc_exit_abstime", "child_user_time",
            "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups",
            "child_pageins", "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten",
        )
    ]


LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
LIBPROC.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
LIBPROC.proc_pid_rusage.restype = ctypes.c_int
GIB = 1024**3


def physical_footprint(pid: int) -> int:

    usage = RusageInfoV2()
    if LIBPROC.proc_pid_rusage(pid, 2, ctypes.byref(usage)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))

    return usage.phys_footprint


def stop_worker(worker: subprocess.Popen) -> None:

    if worker.poll() is not None:
        return
    try:
        os.killpg(worker.pid, signal.SIGTERM)
    except ProcessLookupError:
        worker.wait()
        return
    try:
        worker.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(worker.pid, signal.SIGKILL)
        worker.wait(timeout=10)


def run_guarded(command: list[str], directory: Path, limit_gib: float, timeout_seconds: float) -> int:

    directory.mkdir(parents=True, exist_ok=False)
    received_signal = []
    previous_handlers = {}
    for signal_number in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signal_number] = signal.signal(
            signal_number, lambda number, frame: received_signal.append(number))
    started = time.monotonic()
    peak = 0
    reason = "completed"
    next_sample = 0.0
    try:
        with (directory / "worker.log").open("w") as log, (directory / "footprint.jsonl").open("w") as samples:
            worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                (directory / "process.json").write_text(json.dumps({
                    "worker_pid": worker.pid, "guard_pid": os.getpid(), "command": command,
                    "limit_gib": limit_gib, "timeout_seconds": timeout_seconds,
                    "started_at": datetime.now(timezone.utc).isoformat(),
                }, indent=2) + "\n")
                while worker.poll() is None:
                    elapsed = time.monotonic() - started
                    if received_signal:
                        reason = "operator_interruption"
                        break
                    if elapsed > timeout_seconds:
                        reason = "time_limit"
                        break
                    try:
                        footprint = physical_footprint(worker.pid)
                    except ProcessLookupError:
                        if worker.poll() is not None:
                            break
                        raise
                    peak = max(peak, footprint)
                    if elapsed >= next_sample or footprint > limit_gib * GIB:
                        samples.write(json.dumps({"seconds": round(elapsed, 3), "footprint_bytes": footprint}) + "\n")
                        samples.flush()
                        next_sample = elapsed + 1
                    if footprint > limit_gib * GIB:
                        reason = "physical_footprint_limit"
                        break
                    time.sleep(0.1)
            except BaseException:
                reason = "monitor_error"
                raise
            finally:
                stop_worker(worker)
                if reason == "completed" and worker.returncode != 0:
                    reason = "worker_failed"
                result = {
                    "reason": reason, "worker_exit_code": worker.returncode,
                    "peak_footprint_bytes": peak, "peak_footprint_gib": round(peak / GIB, 3),
                    "seconds": round(time.monotonic() - started, 3), "limit_gib": limit_gib,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                }
                (directory / "guard_result.json").write_text(json.dumps(result, indent=2) + "\n")
                print(json.dumps(result), flush=True)
    finally:
        for signal_number, handler in previous_handlers.items():
            signal.signal(signal_number, handler)

    return worker.returncode if reason in {"completed", "worker_failed"} else 125


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-gib", type=float, default=24)
    parser.add_argument("--timeout-seconds", type=float, default=600)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.limit_gib <= 0 or args.timeout_seconds <= 0:
        parser.error("A worker command and positive resource limits are required")
    raise SystemExit(run_guarded(command, args.output, args.limit_gib, args.timeout_seconds))


if __name__ == "__main__":
    main()
