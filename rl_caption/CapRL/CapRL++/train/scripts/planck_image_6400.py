"""Full 4 x 32 image run using the provisioned Planck B300 runtime."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time


SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[5]
RUNTIME = PROJECT / ".cache/b300-local"
RUNS = RUNTIME / "runs"
PREVIOUS = RUNS / "image-grpo-6400-from-base"
IMAGE_REWARD = os.environ.get("CAPRL_IMAGE_REWARD") or "baseline"

if IMAGE_REWARD not in ("baseline", "grouped"):
    raise ValueError("CAPRL_IMAGE_REWARD must be baseline or grouped")

RUN_SUFFIX = "-grouped" if IMAGE_REWARD == "grouped" else ""
RUN = RUNS / f"image-grpo-6400-rollout32{RUN_SUFFIX}"
RAM_ROOT = Path(f"/run/user/{os.getuid()}")
STAGING = RAM_ROOT / f"caprl-checkpoints-{RUN.name}"
DATA = RAM_ROOT / f"caprl-data-{PREVIOUS.name}"
TRAIN_FILES = [str(DATA / f"train-{i:02d}.parquet") for i in range(8)]
STEPS = 1600


def load_profile():

    spec = importlib.util.spec_from_file_location("planck_image_profile", PREVIOUS / "run.py")
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    profile.RUN = RUN
    profile.FAST = STAGING

    return profile


def trainer(profile, config_only, resume):

    # The Planck runtime sets the CUDA assembler and header paths used by Triton.
    import image_mb_local_inner as bench

    base = profile.load_previous("run")
    base.RUN = profile.RUN
    base.STEPS = STEPS
    command = base.training_cmd()
    command[1] = str(SCRIPT.with_name("train_caprl_image_b300.sh"))
    command = [arg for arg in command if "micro_batch_size_per_gpu=" not in arg]
    command.extend([
        f"data.train_files={json.dumps(TRAIN_FILES)}",
        "trainer.resume_mode=resume_path" if resume else "trainer.resume_mode=disable",
        "trainer.save_freq=400",
        "trainer.test_freq=200",
        "trainer.total_epochs=1",
        "trainer.keep_latest_checkpoint_only=true",
    ])
    if resume:
        command.extend([
            "trainer.resume_from_path=/caprl-resume/global_step_400",
            "trainer.del_local_ckpt_after_load=false",
            "trainer.val_before_train=false",
            f"hydra.run.dir={profile.RUN}/hydra",
        ])

    env = dict(
        base.training_env(),
        DATASET=TRAIN_FILES[0],
        VAL_DATASET=str(DATA / "val.parquet"),
        HF_DATASETS_CACHE=str(DATA / "hf-partitions"),
        CAPRL_IMAGE_REWARD=IMAGE_REWARD,
    )

    if "REWARD_LENGTH_TAU" in os.environ:
        env["REWARD_LENGTH_TAU"] = os.environ["REWARD_LENGTH_TAU"]

    base.training_cmd = lambda: command
    base.training_env = lambda: env

    if config_only:
        from omegaconf import OmegaConf

        raw = subprocess.check_output(command + ["--cfg", "job", "--resolve"], env=env, text=True)
        cfg = OmegaConf.create(raw)
        expected_manager = "ImageQALengthRewardManager" if IMAGE_REWARD == "grouped" else "batch"
        assert cfg.reward_manager.name == expected_manager
        assert cfg.trainer.default_local_dir == "/caprl-output/checkpoints"
        assert (cfg.trainer.save_freq, cfg.trainer.test_freq, cfg.trainer.total_training_steps) == (400, 200, STEPS)
        assert cfg.trainer.val_before_train == (not resume)
        assert cfg.trainer.keep_latest_checkpoint_only and cfg.trainer.caprl_image_metrics
        if resume:
            assert cfg.trainer.resume_mode == "resume_path" and not cfg.trainer.del_local_ckpt_after_load
            assert cfg.trainer.resume_from_path == "/caprl-resume/global_step_400"
            assert (Path(cfg.trainer.resume_from_path) / "data.pt").is_file()
        assert list(cfg.data.train_files) == TRAIN_FILES
        assert cfg.data.train_batch_size == 4 and cfg.actor_rollout_ref.rollout.n == 32
        assert cfg.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu == 32
        print(
            f"Verified {IMAGE_REWARD} reward, RAM checkpoint path, 4 x 32 training, "
            "validation every 200 and saving every 400."
        )
        return

    # The provisioned QA launcher reports its original microbatch in the start event.
    log_event = bench.event

    def event(phase, **fields):
        if phase == "trainer_start":
            fields["microbatch"] = 32
        log_event(phase, **fields)

    bench.event = event
    base.UUID = os.environ["BENCH_GPU_UUID"]
    base.train()


def archive_until_final(profile, done, destination, expected_step):
    """Drain committed RAM snapshots before reporting the final durable step."""

    checkpoint = profile.load_previous("resume_fast")
    with (profile.RUN / "archive.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        profile.archive()
        # The trainer may publish its last tracker between the final poll and the exit check.
        if done.exists() and checkpoint.tracker(profile.FAST / "checkpoints") > checkpoint.tracker(destination):
            profile.archive()

    if expected_step and checkpoint.tracker(destination) != expected_step:
        raise RuntimeError(f"Expected checkpoint {expected_step} on NFS at {destination}")


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "launch", "train", "config", "archive"))
    parser.add_argument("--gpu", type=int, default=3)
    parser.add_argument("--resume-400", action="store_true")
    args = parser.parse_args()
    profile = load_profile()

    checkpoint = profile.load_previous("resume_fast")
    destination = checkpoint.DURABLE.parents[1] / RUN.name / "checkpoints"
    if args.resume_400:
        # Use a separate log history, keeping the archived steps 401–462 intact.
        profile.RUN = destination.parent / "logs-resume-400" / RUN.name

    run = profile.RUN
    if args.mode in ("train", "config"):
        trainer(profile, args.mode == "config", args.resume_400)
        return

    done = run / "training-exit.json"

    if args.mode == "archive":
        if not done.is_file():
            raise RuntimeError("Use archive after the trainer has exited.")
        archive_until_final(profile, done, destination, STEPS if json.loads(done.read_text())["returncode"] == 0 else 0)
        return

    import image_mb_local_runtime as runtime

    if not all(Path(path).is_file() for path in [*TRAIN_FILES, DATA / "val.parquet"]):
        raise RuntimeError(f"Missing prepared train or validation data in {DATA}")

    fs = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(RAM_ROOT)], text=True).strip()
    reusable = 0
    if args.resume_400:
        for directory in (destination, STAGING / "checkpoints"):
            if checkpoint.tracker(directory) != 400:
                raise RuntimeError(f"Expected checkpoint 400 at {directory}")
        snapshot = STAGING / "checkpoints/global_step_400"
        if checkpoint.file_manifest(snapshot) != checkpoint.file_manifest(destination / snapshot.name):
            raise RuntimeError("RAM and NFS checkpoint manifests differ")
        checkpoint.checkpoint_files(snapshot)
        reusable = sum(path.stat().st_blocks * 512 for path in snapshot.rglob("*") if path.is_file())

    if fs != "tmpfs" or shutil.disk_usage(RAM_ROOT).free + reusable < 130 * 2**30:
        raise RuntimeError(f"Checkpoint rotation needs 130 GiB free in tmpfs at {RAM_ROOT}")

    runtime.GPU = args.gpu
    check = args.mode == "check"
    if not check:
        runtime.nv.nvmlInit()
        device = runtime.nv.nvmlDeviceGetHandleByIndex(args.gpu)
        runtime.UUID = runtime.nv.nvmlDeviceGetUUID(device)

    container = profile.container(runtime, "prepare" if check else "train")
    container[2:2] = ["--env", f"CAPRL_IMAGE_REWARD={IMAGE_REWARD}", "--env", "REWARD_LENGTH_TAU"]
    container[-2:] = [str(SCRIPT), "config" if check else "train"]

    if args.resume_400:
        container.append("--resume-400")
        run.parent.mkdir(exist_ok=True)
        container[2:2] = ["--volume", f"{destination}:/caprl-resume:ro", "--volume", f"{run.parent}:{run.parent}"]
    if check:
        subprocess.run(container, check=True)
        return

    if f"{STAGING}:/caprl-output" not in container:
        raise RuntimeError("The training checkpoint volume must be on RAM.")
    lock_path = Path(f"/tmp/arpt-gpu-{args.gpu}.lock")
    with lock_path.open("a") as lock:
        while args.resume_400:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(15)
                continue
            if not runtime.pids():
                break
            fcntl.flock(lock, fcntl.LOCK_UN)
            time.sleep(15)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if runtime.pids():
            raise RuntimeError(f"GPU {args.gpu} is occupied.")
        if run.exists() or (not args.resume_400 and (STAGING.exists() or destination.exists())):
            raise FileExistsError("This run already has output. Its checkpoints must be preserved.")

        run.mkdir(mode=0o700)
        STAGING.mkdir(mode=0o700, exist_ok=args.resume_400)
        stop = threading.Event()
        with ThreadPoolExecutor(max_workers=2) as workers:
            archive = workers.submit(archive_until_final, profile, done, destination, 0)
            sampler = workers.submit(runtime.sample, run, stop)
            code = -1
            try:
                with (run / "container.log").open("x") as out:
                    code = subprocess.run(container, stdout=out, stderr=subprocess.STDOUT).returncode
            finally:
                stop.set()
                try:
                    if code == -1:
                        runtime.temp_cleanup(run)
                finally:
                    done.write_text(json.dumps({"returncode": code}))
                archive.result()
                sampler.result()

        if code:
            raise SystemExit(code)
        if checkpoint.tracker(destination) != STEPS:
            raise RuntimeError(f"Final checkpoint missing from {destination}. RAM copy retained.")
        checkpoint.checkpoint_files(destination / f"global_step_{STEPS}")
        shutil.rmtree(STAGING)
        print(f"Final checkpoint {STEPS} published at {destination}", flush=True)


if __name__ == "__main__":
    main()
