"""One fresh interpreter per historical evaluation; never loads a tokenizer.

The original execution.py still creates its own timeout child. Its fork now
runs in this single-threaded process, without the parent's filelock hooks.
"""
import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = 'rider.benchmarks.mbpp'

from .evaluator import evaluation_workspace
from .vendor.execution import check_correctness


def check_isolation():
    forbidden = [name for name in ('filelock', 'transformers', 'tokenizers', 'torch', 'tensorflow', 'flax')
                 if name in sys.modules]
    if forbidden:
        raise RuntimeError(f'Evaluator interpreter must not import framework/tokenizer/filelock modules: {forbidden}')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise RuntimeError('Evaluator worker must be CPU-only')
    return dict(pid=os.getpid(), platform=sys.platform, forbidden_modules=forbidden,
                cpu_only=True, original_executor=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    isolation = check_isolation()
    if args.self_check:
        print(json.dumps(isolation), flush=True)
        return
    if sys.platform != 'linux':
        raise RuntimeError('Historical execution requires Linux SIGALRM/setitimer')
    # Match the historical Linux fork context; the frozen target is a local
    # closure and must not be sent through spawn/forkserver pickling.
    multiprocessing.set_start_method('fork')
    payload = json.load(sys.stdin)
    task_id, program, timeout = payload['task_id'], payload['program'], payload['timeout']
    if (not isinstance(task_id, (int, str)) or not isinstance(program, str)
            or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('Invalid CPU evaluator request')
    with evaluation_workspace() as workspace:
        result = check_correctness(task_id, {'test_code': program}, 'python', float(timeout), workspace, 0)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
