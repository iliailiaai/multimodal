"""Prepare frozen captions, optionally stopping before the main benchmark."""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = Path(__file__).parent
OUTPUT = ROOT / "OmniGAIA/outputs/mimo_caprl_video_fixed130"
DATA = ROOT / "OmniGAIA/data/mimo_caprl_video_fixed130"
CONTEXT = "colima-multimodal-mimo"


def status(phase: str, **fields) -> None:

    record = {"phase": phase, "pid": os.getpid(), "updated_at": datetime.now(timezone.utc).isoformat(), **fields}
    temporary = OUTPUT / "pipeline.tmp"
    temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(OUTPUT / "pipeline.json")
    print(json.dumps(record), flush=True)


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Prepare and freeze all video captions without starting MiMo")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "pipeline.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    build = json.loads((OUTPUT / "build.json").read_text())
    for filename, expected in build["runtime_sha256"].items():
        if hashlib.sha256((DIRECTORY / "runtime" / filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Runtime changed after the isolated image was built")
    sources = [*DIRECTORY.glob("*.py"), *DIRECTORY.joinpath("runtime").glob("*.py")]
    source_hashes = {str(path.relative_to(DIRECTORY)): hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in sorted(sources)}
    revision = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    # Preserve the original failed attempt; repaired preparation gets its own immutable snapshot.
    snapshot = OUTPUT / "source_snapshot/preparation_revisions" / revision[:16]
    snapshot.mkdir(parents=True, exist_ok=True)
    for source in sources:
        target = snapshot / source.relative_to(DIRECTORY)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and target.read_bytes() != source.read_bytes():
            raise ValueError("Preparation source snapshot does not match its revision")
        shutil.copy2(source, target)
    (snapshot / "revision.json").write_text(json.dumps({
        "revision": revision, "source_sha256": source_hashes,
        "parent_attempt": "source_snapshot/experiment_scripts",
        "repair_evidence": "operator_stop.json",
    }, indent=2) + "\n")
    model_manifest = ROOT / "models/CapRL-Video-4B/provenance.json"
    deadline = time.monotonic() + 1800
    if not model_manifest.exists():
        status("waiting_for_model_download")
    while not model_manifest.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("The pinned model download has not completed within 30 minutes")
        time.sleep(10)
    status("preparing_captions", caption_concurrency=1, benchmark_concurrency=4,
           prepare_only=args.prepare_only, automatic_benchmark_launch=not args.prepare_only)
    subprocess.run([sys.executable, "-u", str(DIRECTORY / "prepare_captions.py")], cwd=ROOT, check=True)
    if args.prepare_only:
        status("captions_ready", captions_completed=56, benchmark_started=False, prepare_only=True)
        return
    status("validating_frozen_inputs")
    validation = OUTPUT / "bundle_validation"
    validation.mkdir(exist_ok=True)
    subprocess.run([
        "docker", "--context", CONTEXT, "run", "--rm", "--network", "none",
        "--cpus", "2", "--memory", "4g", "--cap-drop", "ALL",
        "--mount", f"type=bind,src={DATA},dst=/app/caption_inputs,readonly",
        "--mount", f"type=bind,src={validation},dst=/validation",
        "--entrypoint", "python", build["image_id"], "src/validate_video_bundle.py",
    ], check=True)
    result = json.loads((validation / "result.json").read_text())
    if not result["passed"]:
        raise ValueError("Frozen input validation did not pass")
    status("launching_benchmark", concurrency=4)
    subprocess.run([sys.executable, str(DIRECTORY / "launch.py"), "--concurrency", "4"], cwd=ROOT, check=True)
    status("benchmark_launched", concurrency=4, container="omnigaia-mimo-caprl-video")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("stopped", error_type=type(error).__name__, error=str(error))
        raise
