"""Run the requested real-video batch trials serially under fixed resource limits."""

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

from memory_guard import run_guarded


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(__file__).parent
OUTPUT = ROOT / 'OmniGAIA/outputs/mimo_caprl_video_fixed130'
DATA = ROOT / 'OmniGAIA/data/mimo_caprl_video_fixed130'
TRIALS = OUTPUT / 'batch_trials'
MEMORY_LIMIT_GIB = 24
TIME_LIMIT_SECONDS = 3600


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_json(path: Path, value: dict) -> None:

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def status(phase: str, **fields) -> None:

    record = {
        'phase': phase,
        'controller_pid': os.getpid(),
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'main_mimo_started': False,
        'automatic_full_preparation_resume': False,
        **fields,
    }
    save_json(TRIALS / 'active_trial.json', record)
    with (TRIALS / 'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def run_case(name: str, ordinals: list[int], files: list[str]) -> dict:

    directory = TRIALS / name
    directory.mkdir(exist_ok=True)
    status('running', batch_size=len(files), ordinals=ordinals, trial_directory=str(directory))
    command = [
        sys.executable, '-B', '-u',
        str(SOURCE / 'caption_video_batch.py'),
        '--videos', *[str(DATA / 'media' / name) for name in files],
        '--output', str(directory / 'worker'),
    ]
    return_code = run_guarded(command, directory / 'guard', MEMORY_LIMIT_GIB, TIME_LIMIT_SECONDS)
    guard = read_json(directory / 'guard/guard_result.json')
    result_path = directory / 'worker/result.json'
    result = read_json(result_path) if result_path.exists() else None
    summary = {
        'batch_size': len(files),
        'ordinals': ordinals,
        'return_code': return_code,
        'guard': guard,
        'all_eos_finished': bool(result and result['all_eos_finished']),
        'trial_directory': str(directory),
        'accepted_as_benchmark_captions': False,
    }
    if result:
        summary.update({key: result[key] for key in (
            'generation_seconds', 'first_token_seconds',
            'output_tokens_per_video', 'total_tokens_per_second',
        )})
    save_json(directory / 'summary.json', summary)

    return summary


def main() -> None:

    with (OUTPUT / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        readiness = read_json(TRIALS / 'readiness.json')
        if not readiness['passed']:
            raise ValueError('The batch trials have not passed readiness checks')
        for filename, digest in readiness['source_sha256'].items():
            if hashlib.sha256((SOURCE / filename).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Trial source changed after readiness: {filename}')

        first = run_case('ordinal_34_35', [34, 35], ['088-2.mp4', '089-1.mp4'])
        if first['return_code'] != 0 or not first['all_eos_finished']:
            status('stopped', batch_2=first, batch_4_skipped_reason='Batch size 2 did not complete successfully')
            return

        baseline = read_json(TRIALS / 'ordinal_34_35/baseline.json')
        first['approx_throughput_ratio_to_partial_single_34'] = (
            first['total_tokens_per_second'] / baseline['tokens_per_second_including_prefill']
        )
        first['comparison_caveat'] = baseline['comparison_caveat']
        save_json(TRIALS / 'ordinal_34_35/summary.json', first)

        model_memory = read_json(TRIALS / 'ordinal_34_35/worker/model_memory.json')
        base_gib = model_memory['physical_footprint_gib']
        peak_two_gib = first['guard']['peak_footprint_gib']
        projected_four_gib = base_gib + 2 * max(0, peak_two_gib - base_gib)
        decision = {
            'model_base_gib': base_gib,
            'observed_batch_2_peak_gib': peak_two_gib,
            'projected_batch_4_peak_gib': projected_four_gib,
            'limit_gib': MEMORY_LIMIT_GIB,
            'required_headroom_gib': 1,
            'method': 'Shared model base plus twice the observed non-base footprint; conservative estimate, not a measurement',
            'proceed': projected_four_gib <= MEMORY_LIMIT_GIB - 1,
        }
        save_json(TRIALS / 'batch_4_memory_decision.json', decision)
        if not decision['proceed']:
            status('completed', batch_2=first, batch_4_skipped_reason='Projected footprint leaves insufficient room below 24 GiB', memory_decision=decision)
            return

        second = run_case('ordinal_36_39', [36, 37, 38, 39], ['091-1.mp4', '092-1.mp4', '094-1.mp4', '096-1.mp4'])
        phase = 'completed' if second['return_code'] == 0 and second['all_eos_finished'] else 'stopped'
        status(phase, batch_2=first, batch_4=second, memory_decision=decision)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        status('controller_error', error=repr(error))
        raise
