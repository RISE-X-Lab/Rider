"""Fresh CPU-only DS-1000 workers, official execution and API constraints."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from . import fixtures

OFFICIAL_EXECUTION_SHA256 = 'fab0beb2a5c3300f4540c2225ffc013881e5770fed388ad20d4620ae040cd311'
PINNED_PACKAGES = {'numpy':'1.26.4', 'pandas':'1.5.3', 'scipy':'1.12.0',
    'scikit-learn':'1.4.0', 'matplotlib':'3.8.4', 'seaborn':'0.13.2',
    'statsmodels':'0.14.1', 'gensim':'4.3.2', 'xgboost':'2.0.3',
    'torch':'2.2.0', 'tensorflow-cpu':'2.16.1'}


def build_program(task, code, *, execution=True, api=True):
    program = task['code_context'] + '\n' + f'code = {code!r}\n'
    if execution: program += 'test_execution(code)\n'
    # Exact official selector. Never drop a task's test_string constraints.
    if api and 'test_string(' in task['code_context']: program += 'test_string(code)\n'
    return program


def python_path(value=None):
    value = value or os.environ.get('DS1000_PYTHON')
    if not value: raise ValueError('Set DS1000_PYTHON to the evaluator interpreter configured in README.md')
    path = Path(value).expanduser().absolute()
    if not path.is_file(): raise FileNotFoundError(f'DS1000_PYTHON missing: {path}')
    return path


def worker(request, python=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', TF_CPP_MIN_LOG_LEVEL='3',
               TMPDIR='/tmp', TEMP='/tmp', TMP='/tmp', MPLBACKEND='Agg',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TF_NUM_INTRAOP_THREADS='1', TF_NUM_INTEROP_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    env.update(fixtures.identity()['environment'])
    command = [str(python_path(python)), '-B', str(Path(__file__).with_name('worker.py'))]
    # Official executor uses Managers: descendant FDs must not hold PIPE EOF
    # open after hard timeouts. Reap only this worker's own process group.
    with tempfile.TemporaryFile() as output,tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output,
                                stderr=errors, text=True, encoding='utf-8', env=env,
                                start_new_session=sys.platform=='linux')
        try:
            proc.communicate(json.dumps(request), timeout=request.get('timeout',120)+90)
        except subprocess.TimeoutExpired:
            raise RuntimeError('DS-1000 worker transport stalled; not counted as answer failure')
        finally:
            if sys.platform=='linux':
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
            elif proc.poll() is None:proc.kill()
            proc.wait()
        output.seek(0);errors.seek(0)
        stdout=output.read().decode('utf-8');stderr=errors.read().decode('utf-8',errors='replace')
    if proc.returncode:
        raise RuntimeError(f'DS-1000 worker failed ({proc.returncode}): {stderr[-5000:]}')
    try: result = json.loads(stdout)
    except ValueError as exc: raise RuntimeError('DS-1000 worker did not return valid JSON') from exc
    if not isinstance(result, dict): raise RuntimeError('Invalid DS-1000 worker response')
    return result


def evaluator_identity(python=None):
    identity = worker(dict(operation='identity'), python)
    if identity['execution_sha256'] != OFFICIAL_EXECUTION_SHA256:
        raise ValueError('Official DS-1000 executor hash differs')
    for name, version in PINNED_PACKAGES.items():
        if identity['packages'].get(name,'').split('+')[0] != version:
            raise ValueError(f'DS-1000 requires {name}=={version}; see the evaluator setup in README.md')
    if identity['python_major_minor'] not in ['3.10','3.11']:
        raise ValueError('DS-1000 evaluator requires Python 3.10/3.11')
    return dict(identity,official_fixtures=fixtures.identity())


def check(task, code, timeout=120, identity=None):
    result = worker(dict(operation='check', task_id=str(task['task_id']),
        program=build_program(task,code), timeout=timeout), (identity or {}).get('python'))
    if result.get('completion_id') != str(task['task_id']): raise RuntimeError('DS-1000 worker task mismatch')
    return dict(result, api_constraint_present='test_string(' in task['code_context'])


def controls(identity, tasks=None):
    rows = []
    for index, program in enumerate(['assert 2 + 3 == 5','assert False','while True: pass']):
        rows.append(worker(dict(operation='check', task_id=f'control-{index}', program=program, timeout=1), identity['python']))
    if [r['passed'] for r in rows] != [True,False,False] or rows[2]['result'] != 'timed out':
        raise RuntimeError('Official DS-1000 controls failed')
    constraint = dict(task_id='synthetic-api', code_context='def test_execution(code):\n    pass\ndef test_string(code):\n    assert "FORBIDDEN" not in code\n')
    if check(constraint,'# FORBIDDEN',identity=identity)['passed']:
        raise RuntimeError('API constraint control was incorrectly accepted')
    references = []
    if tasks:
        # Reference failures are infrastructure/protocol evidence, not failed
        # model answers. Cover every task before publishing any model score.
        def reference(task):
            result = check(task,task['reference_code'],identity=identity)
            if not result['passed']:
                raise RuntimeError(f'Official DS-1000 reference preflight failed for task {task["task_id"]}: {result}')
            return dict(library=task['metadata']['library'],task_id=task['task_id'],passed=True)
        with ThreadPoolExecutor(max_workers=4) as pool:references=list(pool.map(reference,tasks))
    return dict(results=rows, api_negative_control_passed=True, reference_controls=references)
