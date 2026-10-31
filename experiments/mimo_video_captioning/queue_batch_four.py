"""Wait for the current pair, then try videos 36–39 under the approved 32 GiB limit."""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from memory_guard import run_guarded


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).parent
OUTPUT = ROOT / 'OmniGAIA/outputs/mimo_caprl_video_fixed130'
DATA = ROOT / 'OmniGAIA/data/mimo_caprl_video_fixed130'
TRIALS = OUTPUT / 'batch_trials'
QUEUE = TRIALS / 'batch_four_32gib'
FOOTPRINT_LIMIT_GIB = 32
MPS_ALLOCATOR_LIMIT_GIB = 28
TIME_LIMIT_SECONDS = 3600
ORDINALS = [36, 37, 38, 39]
VIDEO_FILES = ['091-1.mp4', '092-1.mp4', '094-1.mp4', '096-1.mp4']


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_json(path: Path, value: dict) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def status(phase: str, *, primary: bool = False, **fields) -> None:

    record = {
        'phase': phase,
        'controller_pid': os.getpid(),
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'batch_size': 4,
        'ordinals': ORDINALS,
        'footprint_limit_gib': FOOTPRINT_LIMIT_GIB,
        'mps_allocator_limit_gib': MPS_ALLOCATOR_LIMIT_GIB,
        'main_mimo_started': False,
        'automatic_full_preparation_resume': False,
        **fields,
    }
    save_json(QUEUE / 'controller.json', record)
    with (QUEUE / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    if primary:
        save_json(TRIALS / 'active_trial.json', record)
        with (TRIALS / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def memory_decision(model_base_gib: float, batch_two_peak_gib: float) -> dict:

    projected_gib = model_base_gib + 2 * max(0, batch_two_peak_gib - model_base_gib)

    return {
        'model_base_gib': model_base_gib,
        'observed_batch_2_peak_gib': batch_two_peak_gib,
        'projected_batch_4_peak_gib': projected_gib,
        'limit_gib': FOOTPRINT_LIMIT_GIB,
        'mps_allocator_limit_gib': MPS_ALLOCATOR_LIMIT_GIB,
        'required_headroom_gib': 1,
        'method': 'Shared model base plus twice the non-base footprint; estimate, not a measurement',
        'proceed': projected_gib <= FOOTPRINT_LIMIT_GIB - 1,
    }


def verify_sources() -> None:

    readiness = read_json(QUEUE / 'readiness.json')
    if not readiness['passed']:
        raise ValueError('The 32 GiB follow-up has not passed readiness checks')
    for filename, digest in readiness['source_sha256'].items():
        if hashlib.sha256((SOURCE / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Source changed after follow-up readiness: {filename}')
    records = DATA / 'video_records'
    current = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in records.glob('*.json')}
    if current != readiness['accepted_records_sha256']:
        raise ValueError('Accepted captions changed while the follow-up was queued')


def acquire_after_pair(lock, expected_run_id: str) -> dict:

    deadline = time.monotonic() + 4200
    while time.monotonic() < deadline:
        if read_json(TRIALS / 'launch.json')['run_id'] != expected_run_id:
            raise RuntimeError('The parent trial was replaced; do not launch a stale follow-up')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(2)
            continue

        summary_path = TRIALS / 'ordinal_34_35/summary.json'
        if not summary_path.exists():
            raise RuntimeError('The parent released its lock without a batch-2 summary')
        if (TRIALS / 'ordinal_36_39/guard').exists():
            raise RuntimeError('A batch-4 attempt already exists; do not run it twice')

        return read_json(summary_path)
    raise TimeoutError('The pair did not release its lock within the follow-up waiting limit')


def run_four() -> dict:

    directory = TRIALS / 'ordinal_36_39'
    command = [
        sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker',
        '--videos', *[str(DATA / 'media' / name) for name in VIDEO_FILES],
        '--output', str(directory / 'worker'),
    ]
    return_code = run_guarded(command, directory / 'guard', FOOTPRINT_LIMIT_GIB, TIME_LIMIT_SECONDS)
    result_path = directory / 'worker/result.json'
    result = read_json(result_path) if result_path.exists() else None
    summary = {
        'batch_size': 4,
        'ordinals': ORDINALS,
        'return_code': return_code,
        'guard': read_json(directory / 'guard/guard_result.json'),
        'all_eos_finished': bool(result and result['all_eos_finished']),
        'accepted_as_benchmark_captions': False,
        'mps_allocator_limit_gib': MPS_ALLOCATOR_LIMIT_GIB,
    }
    if result:
        summary.update({key: result[key] for key in (
            'generation_seconds', 'first_token_seconds',
            'output_tokens_per_video', 'total_tokens_per_second',
        )})
    save_json(directory / 'summary.json', summary)

    return summary


def main() -> None:

    verify_sources()
    request = read_json(QUEUE / 'request.json')
    status('waiting_for_batch_2', parent_run_id=request['parent_run_id'])
    with (OUTPUT / 'pipeline.lock').open('a') as lock:
        first = acquire_after_pair(lock, request['parent_run_id'])
        if first['return_code'] != 0 or not first['all_eos_finished']:
            status('stopped', batch_4_skipped_reason='Batch 2 did not finish successfully', batch_2=first)
            return

        model_base = read_json(TRIALS / 'ordinal_34_35/worker/model_memory.json')['physical_footprint_gib']
        decision = memory_decision(model_base, first['guard']['peak_footprint_gib'])
        save_json(TRIALS / 'batch_4_memory_decision_32gib.json', decision)
        if not decision['proceed']:
            status('completed', primary=True, batch_2=first, memory_decision=decision,
                   batch_4_skipped_reason='Projected footprint exceeds 31 GiB with the 1 GiB reserve')
            return

        verify_sources()
        status('running', primary=True, batch_2=first, memory_decision=decision,
               trial_directory=str(TRIALS / 'ordinal_36_39'))
        second = run_four()
        phase = 'completed' if second['return_code'] == 0 and second['all_eos_finished'] else 'stopped'
        status(phase, primary=True, batch_2=first, batch_4=second, memory_decision=decision)


def worker_main() -> None:

    import caption_video
    import caption_video_batch

    # Override only this fresh process: the running pair still hashes its original
    # source files when saving results, so those files must remain unchanged.
    caption_video.MPS_MEMORY_LIMIT_GIB = MPS_ALLOCATOR_LIMIT_GIB
    caption_video_batch.BATCH_EXECUTION.update({
        'mps_allocator_limit_gib': MPS_ALLOCATOR_LIMIT_GIB,
        'external_footprint_limit_gib': FOOTPRINT_LIMIT_GIB,
        'limit_override_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    caption_video_batch.main()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        del sys.argv[1]
        worker_main()
    else:
        try:
            main()
        except BaseException as error:
            status('controller_error', error=repr(error))
            raise
