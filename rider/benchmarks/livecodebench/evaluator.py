"""Pinned official LCB adapter; standard-library-only parent/transport code."""
import json
import os
from pathlib import Path
import subprocess
import sys

from ... import evaluator_path
from ...runtime.storage import file_hash
from .cases import evaluation_sample

LCB_REVISION='28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24'
DEFAULT_REPO = evaluator_path('LiveCodeBench')


def evaluator_identity(repo):
    repo=Path(repo).expanduser().resolve()
    entry=repo/'lcb_runner/evaluation/compute_code_generation_metrics.py'
    if not entry.is_file():
        raise ValueError(f'Missing official LiveCodeBench evaluator: {repo}; set LCB_REPO')
    env=dict(os.environ,GIT_OPTIONAL_LOCKS='0')
    revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True,env=env).strip()
    if revision!=LCB_REVISION:
        raise ValueError(f'Expected official LCB revision {LCB_REVISION}; found {revision}')
    status=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','lcb_runner'],text=True,env=env)
    if status.strip():
        raise ValueError('Official LCB lcb_runner has edits/untracked files; use a clean pinned checkout')
    files={p.relative_to(repo).as_posix():file_hash(p) for p in sorted((repo/'lcb_runner').rglob('*.py'))}
    return dict(path=str(repo),git_revision=revision,source_sha256=files)


def verify_sources(identity):
    repo=Path(identity['path']).resolve()
    if identity.get('git_revision')!=LCB_REVISION:
        raise ValueError('Unrecognized official LCB source identity')
    actual={p.relative_to(repo).as_posix():file_hash(p) for p in sorted((repo/'lcb_runner').rglob('*.py'))}
    if actual!=identity['source_sha256']:
        raise ValueError('Official LCB source hashes changed after preflight')
    return repo


def passed_flag(raw):
    """The official evaluator uses >0 for every test; negative error codes fail."""
    if set(str(k) for k in raw)!={'0'}:
        raise ValueError('Expected one official result for exactly one problem')
    value=raw[0] if 0 in raw else raw['0']
    if not isinstance(value,list) or len(value)!=1 or not isinstance(value[0],list) or not value[0]:
        raise ValueError('Expected one nonempty official test-result list')
    if any(not isinstance(v,(int,float,bool)) for v in value[0]):
        raise ValueError('Invalid official test-result value')
    return all(v>0 for v in value[0]),value[0]


def parse_metadata(metadata):
    if not isinstance(metadata,list) or len(metadata)!=1 or not isinstance(metadata[0],list) or len(metadata[0])!=1:
        raise ValueError('Expected one official metadata record')
    value=metadata[0][0]
    value=json.loads(value) if isinstance(value,str) else value
    if not isinstance(value,dict):
        raise ValueError('Official metadata must be a dictionary')
    return value


def run_worker(request,identity):
    if sys.platform!='linux':
        raise RuntimeError('Official LiveCodeBench production evaluation requires Linux fork/SIGALRM')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',USE_TORCH='0',USE_TF='0',USE_FLAX='0',
             TOKENIZERS_PARALLELISM='false',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',
             TMPDIR='/tmp',TEMP='/tmp',TMP='/tmp')
    request=dict(request,evaluator_identity=identity)
    tests=len(json.loads(request.get('sample',{}).get('input_output','{"inputs":[]}'))['inputs'])
    timeout=(int(request.get('timeout',6))+1)*max(tests,1)+90
    proc=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('worker.py'))],
        input=json.dumps(request,ensure_ascii=False,allow_nan=False),text=True,encoding='utf-8',
        capture_output=True,check=False,timeout=timeout,env=env)
    if proc.returncode:
        raise RuntimeError('Fresh official LCB worker failed; no benchmark flag recorded.\n'+proc.stderr[-6000:]+proc.stdout[-2000:])
    try:
        result=json.loads(proc.stdout)
    except ValueError as exc:
        raise RuntimeError('Official LCB worker returned invalid JSON') from exc
    if result.get('operation')!=request['operation']:
        raise RuntimeError('Official LCB worker operation binding differs')
    return result


def controls(identity):
    result=run_worker(dict(operation='controls'),identity)
    rows=result['results']
    if [r['passed'] for r in rows]!=[True,False,False] or rows[2]['result']!='timed out':
        raise RuntimeError('Official LCB positive/negative/timeout controls failed')
    return result


def check(task,completion,timeout,identity):
    result=run_worker(dict(operation='check',task_id=str(task['task_id']),
        question_id=str(task['question_id']),sample=evaluation_sample(task),completion=completion,timeout=int(timeout)),identity)
    if (result.get('task_id')!=str(task['task_id']) or result.get('question_id')!=str(task['question_id']) or
        result.get('code')!=completion or type(result.get('passed')) is not bool):
        raise RuntimeError('LCB response differs from the exact requested task/completion')
    return result
