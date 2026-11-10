"""Последовательно запускает два варианта Qwen в отдельных контейнерах."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "OmniGAIA"
IMAGE = "sha256:4ee240ef62d10a6dcff198fcfa86ed32186bf9bf44b98eecc314e2a6f2a6c896"
DOCKER = ["docker", "--context", "colima-multimodal-mimo"]
APP = "/app/OmniGAIA"
CONTROL = "openrouter_qwen38_fixed130"


def mount(source: Path, target: str, readonly: bool = True) -> list[str]:
    spec = f"type=bind,src={source},dst={target}"
    return ["--mount", spec + (",readonly" if readonly else "")]


def run_pair(allow_reencoded: bool) -> None:

    output = ROOT / "outputs/qwen38_caprl_pair_fixed130"
    output.mkdir(exist_ok=False)
    control = ROOT / "outputs" / CONTROL
    subprocess.run([*DOCKER, "image", "inspect", "--format", "{{.Id}}", IMAGE], check=True)

    runner_file = output / "run_openrouter_baseline.py"
    shutil.copyfile(control / "source_snapshot/src" / runner_file.name, runner_file)
    patch = Path(__file__).with_name("anonymous_reader.patch").resolve()
    subprocess.run(["patch", "--batch", str(runner_file), str(patch)], check=True)

    mounts = [
        *mount(Path(__file__).parent.resolve(), "/experiment"),
        *mount(control, f"{APP}/outputs/{CONTROL}"),
        *mount(control / "source_snapshot/src", f"{APP}/src"),
        *mount(runner_file, f"{APP}/src/run_openrouter_baseline.py"),
        *mount(ROOT / "src/tools/web_tools.py", f"{APP}/src/tools/web_tools.py"),
        *mount(ROOT / "src/jina_access.py", "/experiment_jina/jina_access.py"),
        *mount(ROOT / "data/omnigaia_fixed130", f"{APP}/data/omnigaia_fixed130"),
        *mount(ROOT / "data/mimo_caprl_video_fixed130", f"{APP}/data/mimo_caprl_video_fixed130"),
        *mount(ROOT / "cache/openrouter_media", "/media_cache"),
        *mount(PROJECT / ".omnigaia-secrets.env", "/run/secrets/services.env"),
        *mount(output, "/results", readonly=False),
    ]

    for arm in ("images", "images_and_video"):
        name = f"omnigaia-qwen38-caprl-{arm.replace('_', '-')}"
        command = [
            *DOCKER, "run", "--init", "--name", name, "--cpus", "2", "--memory", "4g",
            "--pids-limit", "256", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
            "--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined",
            # The archived bubblewrap tool mounts a fresh /proc inside its own PID namespace.
            "--security-opt", "systempaths=unconfined",
            *mounts, "--entrypoint", "python", IMAGE, "/experiment/run_arm.py", arm,
        ]
        if allow_reencoded:
            command.append("--allow-reencoded-media")

        with (output / f"{arm}.log").open("x") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)

        result = output / arm / "report.json"
        if not result.is_file():
            raise SystemExit(f"{arm}: нет итогового отчёта. См. {output}.")

        report = json.loads(result.read_text())
        state = report["state"]
        finished = state in {"completed", "completed_with_errors"} and report["metrics"]["pending"] == 0
        expected_exit = not process.returncode or state == "completed_with_errors"

        if not finished or not expected_exit:
            raise SystemExit(f"{arm}: очередь остановилась. См. {output}.")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-reencoded-media", action="store_true")
    options = parser.parse_args()
    run_pair(options.allow_reencoded_media)
