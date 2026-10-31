"""Build a minimal experiment layer over the immutable image-caption control."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[2]
CONTEXT = "colima-multimodal-mimo"
BASE = "sha256:3a8a558df38d8b5143a67d2ce509b84bc316ac8bd870ab38f980279ae3d17b6f"
IMAGE = "omnigaia-mimo-caprl-video:local"


def main() -> None:

    expected = json.loads((ROOT / "OmniGAIA/outputs/mimo_caprl_fixed130/manifest.json").read_text())["source_sha256"]
    check = (
        "import hashlib,json; from pathlib import Path; root=Path('/app/OmniGAIA'); "
        "print(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() "
        "for p in sorted((root/'src').rglob('*.py'))}))"
    )
    actual = json.loads(subprocess.check_output([
        "docker", "--context", CONTEXT, "run", "--rm", "--network", "none", "--entrypoint", "python",
        BASE, "-c", check], text=True))
    if actual != expected:
        raise ValueError("Base image source differs from the frozen control")
    directory = ROOT / ".cache/mimo_video_build"
    directory.mkdir(parents=True, exist_ok=True)
    runtime = Path(__file__).with_name("runtime")
    target = directory / "runtime"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(runtime, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    tokenizer = directory / "tokenizer"
    tokenizer.mkdir(exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json"):
        shutil.copy2(ROOT / "models/MiMo-V2.6-Flash-tokenizer" / name, tokenizer / name)
    subprocess.run(["docker", "--context", CONTEXT, "tag", BASE,
                    "omnigaia-mimo-caprl-video-base:frozen"], check=True)
    (directory / "Dockerfile").write_text(
        "FROM omnigaia-mimo-caprl-video-base:frozen\n"
        "COPY runtime/ /app/OmniGAIA/src/\n"
        "COPY --chown=runner:runner tokenizer/ /app/pinned_tokenizer_cache/"
        "XiaomiMiMo--MiMo-V2.6-Flash-RL/f657ba2f7d24c9adc5730675baaa2d34de878a49/\n"
        'ENTRYPOINT ["python", "src/run_mimo_video_experiment.py"]\n'
    )
    subprocess.run(["docker", "--context", CONTEXT, "build", "-t", IMAGE, str(directory)], check=True)
    image_id = subprocess.check_output([
        "docker", "--context", CONTEXT, "image", "inspect", IMAGE, "--format", "{{.Id}}"], text=True).strip()
    receipt = {"base_image": BASE, "image_id": image_id, "image": IMAGE,
               "runtime_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in sorted(runtime.glob("*.py"))}}
    (ROOT / "OmniGAIA/outputs/mimo_caprl_video_fixed130/build.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
