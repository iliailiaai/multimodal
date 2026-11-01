"""Launch the pinned MiMo image without exposing secret values to Docker metadata."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "colima-multimodal-mimo"
IMAGE = "omnigaia-mimo-caprl-video:local"
NAME = "omnigaia-mimo-native"


def docker(*arguments: str) -> str:

    result = subprocess.run(
        ["docker", "--context", CONTEXT, *arguments],
        check=True, capture_output=True, text=True,
    )

    return result.stdout.strip()


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4,
                        help="Maximum concurrent benchmark tasks (default: 4)")
    parser.add_argument("--jina-reader-mode", choices=("authenticated", "anonymous"),
                        default="authenticated", help="Reader access mode; anonymous sends no API key")
    parser.add_argument("--allow-jina-mode-change", action="store_true",
                        help="Record an explicitly authorized Reader mode change when resuming")
    parser.add_argument("--caption-inputs", type=Path, default=ROOT / "OmniGAIA/data/mimo_caprl_video_fixed130",
                        help="Prepared MiMo/CapRL inputs; launches a separate captioning experiment")
    args = parser.parse_args()
    if args.concurrency != 4:
        parser.error("This frozen experiment uses concurrency=4")
    container_name = "omnigaia-mimo-caprl-video"
    run_name = "mimo_caprl_video_fixed130"
    cache_name = "omnigaia-mimo-caprl-video-cache"
    if args.caption_inputs:
        args.caption_inputs = args.caption_inputs.resolve()
        if not (args.caption_inputs / "manifest.json").is_file():
            raise SystemExit("Prepare and validate the caption bundle first")
    for filename in [".extra.env", ".omnigaia-secrets.env"]:
        if not (ROOT / filename).is_file():
            raise SystemExit(f"Missing {filename}")
    endpoint = None
    for line in (ROOT / ".extra.env").read_text().splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() == "E_API_BASE":
            endpoint = urlsplit(value.strip().strip("\"'"))
    if endpoint is None or endpoint.scheme != "https" or not endpoint.hostname:
        raise SystemExit("Set E_API_BASE to the HTTPS API endpoint in .extra.env")
    existing = docker("ps", "-aq", "--filter", f"name=^/{container_name}$")
    if existing:
        raise SystemExit("The experiment container already exists; inspect it before restarting")

    output = ROOT / "OmniGAIA/outputs" / run_name
    output.mkdir(parents=True, exist_ok=True)
    docker("volume", "create", cache_name)
    build = json.loads((output / "build.json").read_text())
    image_id = build["image_id"]
    if docker("image", "inspect", image_id, "--format", "{{.Id}}") != image_id:
        raise SystemExit("The validated experiment image is not available")
    with (output / "bridge.log").open("a") as log:
        bridge = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("api_bridge.py")),
             "--container", container_name, "--upstream-host", endpoint.hostname],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log,
            text=True, start_new_session=True,
        )
    bridge_port = json.loads(bridge.stdout.readline())["port"]
    bridge.stdout.close()
    command = [
        "run", "-d", "--name", container_name, "--init",
        "--cpus", "2", "--memory", "4g", "--pids-limit", "256",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
        "--security-opt", "seccomp=unconfined",
        "--security-opt", "apparmor=unconfined",
        "--add-host", f"{endpoint.hostname}:192.168.5.2",
        "--env", f"MODEL_API_BASE=https://{endpoint.hostname}:{bridge_port}{endpoint.path.rstrip('/')}",
        "--mount", f"type=bind,src={output},dst=/app/OmniGAIA/outputs/{run_name}",
        "--mount", f"type=volume,src={cache_name},dst=/app/OmniGAIA/cache",
        "--mount", f"type=bind,src={ROOT / '.extra.env'},dst=/run/secrets/gateway.env,readonly",
        "--mount", f"type=bind,src={ROOT / '.omnigaia-secrets.env'},dst=/run/secrets/services.env,readonly",
    ]
    if args.caption_inputs:
        command.extend(["--mount", f"type=bind,src={args.caption_inputs},dst=/app/caption_inputs,readonly"])
    command.extend([image_id, "--run-dir", f"/app/OmniGAIA/outputs/{run_name}",
                    "--concurrency", str(args.concurrency),
                    "--jina-reader-mode", args.jina_reader_mode])
    if args.allow_jina_mode_change:
        command.append("--allow-jina-mode-change")
    if args.caption_inputs:
        command.extend(["--caption-inputs", "/app/caption_inputs"])
    if args.preflight_only:
        command.append("--preflight-only")
    try:
        container_id = docker(*command)
    except Exception:
        bridge.terminate()
        raise
    record = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "container_id": container_id, "image_id": image_id,
        "docker_context": CONTEXT,
        "preflight_only": args.preflight_only,
        "concurrency": args.concurrency,
        "jina_reader_mode": args.jina_reader_mode,
        "allow_jina_mode_change": args.allow_jina_mode_change,
        "bridge_pid": bridge.pid, "bridge_port": bridge_port,
        "container_name": container_name, "caption_inputs": str(args.caption_inputs) if args.caption_inputs else None,
    }
    (output / "deployment.json").write_text(json.dumps(record, indent=2))
    snapshot = output / "source_snapshot"
    snapshot.mkdir(exist_ok=True)
    docker("cp", f"{container_id}:/app/OmniGAIA/src", str(snapshot))
    with (output / "docker-wait.log").open("a") as log:
        subprocess.Popen(
            ["caffeinate", "-i", "docker", "--context", CONTEXT, "wait", container_id],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(json.dumps({"container_id": container_id, "output": str(output)}))


if __name__ == "__main__":
    main()
