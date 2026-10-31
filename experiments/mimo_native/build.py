"""Build from an explicit allowlist; credential files never enter the context."""

from pathlib import Path
import shutil
import subprocess

from launch import CONTEXT, IMAGE, ROOT


def main():

    context = ROOT / ".cache/mimo_docker/context"
    context.mkdir(parents=True, exist_ok=True)
    for name in ["src", "tests", "data/omnigaia_fixed130"]:
        target = context / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(
            ROOT / "OmniGAIA" / name, target,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copy2(ROOT / "OmniGAIA/requirements-openrouter.lock", context)
    shutil.copy2(ROOT / "OmniGAIA/requirements-tokenizer.lock", context)
    shutil.copy2(Path(__file__).with_name("Dockerfile"), context)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    (context / "source_commit.txt").write_text(commit)

    # Export public trust anchors only, so Gateway TLS can be verified in Linux.
    with (context / "system-certificates.pem").open("wb") as certificates:
        subprocess.run(
            ["security", "find-certificate", "-a", "-p", "/Library/Keychains/System.keychain"],
            stdout=certificates, check=True,
        )
    subprocess.run(
        ["docker", "--context", CONTEXT, "build", "-t", IMAGE, str(context)],
        check=True,
    )


if __name__ == "__main__":
    main()
