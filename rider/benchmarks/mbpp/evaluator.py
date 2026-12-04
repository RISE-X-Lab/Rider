"""Frozen historical MBPP extraction and CPU evaluation, without model loading.

Importing this module uses only the standard library and the frozen dataset
helper.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import tempfile

from .vendor import prompts


_ACTIVE_WORKSPACE = None
_WORKER_PATH = Path(__file__).resolve().with_name('worker.py')


def prepare_documents(tasks):
    """Use the literal historical loader, including its entry-point mistakes.

    Temporary JSONL preserves original task_id types. Returned mapping keys
    are strings solely for joining new saved records to those original docs.
    """
    tasks = list(tasks)
    ids = [str(task['task_id']) for task in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate MBPP task IDs')
    with tempfile.TemporaryDirectory(prefix='legacy_docs_') as directory:
        path = Path(directory) / 'tasks.jsonl'
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            for task in tasks:
                stream.write(json.dumps(task, ensure_ascii=False) + '\n')
        documents = prompts.load_mbpp(path)
    result = {str(doc['task_id']): doc for doc in documents}
    if set(result) != set(ids):
        raise ValueError('Historical document loader changed the task identity')
    return result


def extract_legacy(raw, doc):
    """Add the historical benchmark prefix exactly once before extraction."""
    if not isinstance(raw, str):
        raise TypeError('Raw saved generation must be a string')
    return prompts.extract_mbpp_answer('```python\n' + raw, doc)


def build_test_code(task, completion):
    """Return EXACT legacy completion + original tests, without test_imports.

    Do not force failure based on completion/cap/MASK metadata: the historical
    evaluator did not implement those additional gates.
    """
    return completion + "\n" + "\n".join(task['test_list'])


@contextmanager
def evaluation_workspace():
    """Use one short temporary root before starting any evaluator threads.

    The original multiprocessing.Manager uses tempfile.tempdir/TMPDIR for its
    sockets independently of check_correctness(tmp_dir). A shared outer scope
    keeps those socket paths short and avoids changing them from worker threads.
    """
    global _ACTIVE_WORKSPACE
    if _ACTIVE_WORKSPACE is not None:
        yield _ACTIVE_WORKSPACE
        return
    previous_tempdir = tempfile.tempdir
    previous_tmpdir = os.environ.get('TMPDIR')
    with tempfile.TemporaryDirectory(prefix='legacy_eval_', dir='/tmp' if sys.platform == 'linux' else None) as workspace:
        tempfile.tempdir = workspace
        os.environ['TMPDIR'] = workspace
        _ACTIVE_WORKSPACE = workspace
        try:
            yield workspace
        finally:
            _ACTIVE_WORKSPACE = None
            tempfile.tempdir = previous_tempdir
            if previous_tmpdir is None:
                os.environ.pop('TMPDIR', None)
            else:
                os.environ['TMPDIR'] = previous_tmpdir


def evaluate_program(task_id, program, timeout=10.0):
    """Run the frozen evaluator in a fresh, tokenizer-free interpreter.

    The parent's ThreadPool never calls multiprocessing/os.fork. Each child
    has one thread and no filelock hooks; the original checker, test program,
    and functional timeout remain unchanged. Infrastructure errors are raised,
    never converted into failed benchmark answers.
    """
    if sys.platform != 'linux':
        raise RuntimeError('Historical production evaluation requires Linux SIGALRM/setitimer')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise RuntimeError('Historical evaluation requires a fresh CPU-only process: CUDA_VISIBLE_DEVICES=-1')
    if not isinstance(program, str):
        raise TypeError('Expected the exact constructed test program as a string')
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Evaluation timeout must be positive and finite')
    return _run_worker_request(task_id, program, timeout)


def _run_worker_request(task_id, program, timeout):
    """Transport-only helper; testable on Windows without executing a sample."""
    request = dict(task_id=task_id, program=program, timeout=float(timeout))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', USE_TORCH='0', USE_TF='0', USE_FLAX='0',
               TOKENIZERS_PARALLELISM='false', PYTHONIOENCODING='utf-8')
    # No preexec_fn or Python fork hooks run in the tokenizer-bearing parent.
    # Keep close_fds=True (the standard default), and send data through pipes.
    completed = subprocess.run([sys.executable, str(_WORKER_PATH)],
        input=json.dumps(request, ensure_ascii=False, allow_nan=False),
        text=True, encoding='utf-8', capture_output=True, env=env,
        timeout=float(timeout) + 60.0, check=False)
    if completed.returncode != 0:
        raise RuntimeError('Isolated CPU evaluator failed; no benchmark failure was recorded.\n' +
                           completed.stderr[-6000:] + completed.stdout[-2000:])
    try:
        result = json.loads(completed.stdout)
    except (ValueError, TypeError) as error:
        raise RuntimeError('CPU evaluator did not return its complete JSON record') from error
    if (not isinstance(result, dict) or type(result.get('passed')) is not bool
            or result.get('task_id') != task_id or result.get('code') != program):
        raise RuntimeError('CPU evaluator response does not match the exact requested task/program')
    return result


def controls():
    """Run known positive, negative and timeout programs, not model outputs."""
    with evaluation_workspace():
        result = [evaluate_program('positive', 'assert 2 + 3 == 5', 1.0),
                  evaluate_program('negative', 'assert False', 1.0),
                  evaluate_program('timeout', 'while True: pass', 0.1)]
    if [bool(row['passed']) for row in result] != [True, False, False] or result[2]['result'] != 'timed out':
        raise RuntimeError('Historical CPU evaluator positive/negative/timeout controls failed')
    return result
