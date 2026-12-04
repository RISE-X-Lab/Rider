"""Read-only, CPU-only environment inspection before any model import.

Metadata probes never import torch/transformers or initialize CUDA.  Official
benchmark controls are intentionally a second, mandatory adapter preflight.
"""
import json
import hashlib
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from .. import DEFAULT_BENCHMARK_ROOT, ROOT, evaluator_path
from ..models.catalog import MODELS
MAIN_PACKAGES = ('torch', 'transformers', 'tokenizers', 'numpy', 'packaging')

def _options(value):
    return value if isinstance(value, dict) else vars(value) if value is not None else {}


def cpu_environment(base=None):
    env = dict(os.environ if base is None else base)
    env.update(CUDA_VISIBLE_DEVICES='-1', USE_TORCH='0', USE_TF='0', USE_FLAX='0',
        PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
        TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1')
    if sys.platform == 'linux':
        env.update(TMPDIR='/tmp', TMP='/tmp', TEMP='/tmp')
    return env


def probe_packages(python, names):
    """Inspect distribution metadata in a fresh interpreter, never import ML."""
    path = Path(python).expanduser().absolute()  # Keep a venv's symlink path.
    if not path.is_file():
        return dict(ok=False, python=str(path), error='Python interpreter is missing')
    code = '''import importlib.metadata as m,json,sys
names=json.loads(sys.argv[1]);versions={};missing=[]
for name in names:
 try:versions[name]=m.version(name)
 except m.PackageNotFoundError:missing.append(name)
print(json.dumps(dict(python=sys.executable,python_version=sys.version.split()[0],packages=versions,missing=missing,torch_imported='torch' in sys.modules)))
'''
    env = cpu_environment()
    try:
        proc = subprocess.run([str(path), '-B', '-c', code, json.dumps(list(names))],
            capture_output=True, text=True, encoding='utf-8', env=env, timeout=30)
        if proc.returncode:
            return dict(ok=False, python=str(path), error=proc.stderr[-2500:] or proc.stdout[-2500:])
        result = json.loads(proc.stdout)
        result['ok'] = not result['missing'] and not result['torch_imported']
        return result
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return dict(ok=False, python=str(path), error=str(exc))


def _version_equal(a, b):
    # Release-only zero padding. Local CUDA suffix is allowed for torch pins.
    def release(value):
        match = re.fullmatch(r'(\d+(?:\.\d+)*)(?:\+[^\s]+)?', value or '')
        if not match:
            return None
        values = tuple(map(int, match[1].split('.')))
        return values + (0,) * max(0, 3-len(values))
    return release(a) is not None and release(a) == release(b)


def _pins(probe, pins):
    return {name:dict(expected=expected, actual=probe.get('packages',{}).get(name))
        for name, expected in pins.items()
        if not _version_equal(probe.get('packages',{}).get(name), expected)}


def inspect(selected_benchmarks, model_specs=(), options=None):
    """Return {ok, findings, exports, recovery_commands}; does not modify env.

    Caller applies returned exports before official CPU adapter controls.
    Each model spec is {name, path}. Options can be a dict or argparse Namespace.
    Runtime/version identities still belong in the experiment manifest.
    """
    opts = _options(options); names = list(selected_benchmarks)
    findings = []; exports = {}; restores = []
    def record(name, ok, detail, commands=(), required=True):
        findings.append(dict(check=name, ok=bool(ok), required=required,
            detail=detail, recovery_commands=list(commands)))
        if not ok:
            restores.extend(c for c in commands if c not in restores)
    main_python = opts.get('main_python') or sys.executable
    main = probe_packages(main_python, MAIN_PACKAGES)
    generation_env = Path(
        os.environ.get('RIDER_GENERATION_ENV') or os.environ.get('RACER_GENERATION_ENV') or ROOT / '.venv'
    ).expanduser()
    generation_setup = [
        f'uv venv --python {(ROOT/".python-version").read_text().strip()} {shlex.quote(str(generation_env))}',
        f'uv pip install --python {shlex.quote(str(generation_env/"bin/python"))}'
        f' -r {shlex.quote(str(ROOT/"requirements/generation.txt"))}',
        f'source {shlex.quote(str(generation_env/"bin/activate"))}',
    ]
    record('generation_python', main.get('ok', False), main, generation_setup)
    for spec in model_specs or ():
        spec = _options(spec); name = spec.get('name',spec.get('model','unknown'))
        model = Path(spec.get('path','')).expanduser().absolute()
        missing = [n for n in ['config.json','tokenizer_config.json'] if not (model/n).is_file()]
        tokenizer_layout=('fast-json' if (model/'tokenizer.json').is_file() else
            'vocab-merges' if (model/'vocab.json').is_file() and (model/'merges.txt').is_file() else
            'sentencepiece' if (model/'tokenizer.model').is_file() else None)
        if tokenizer_layout is None:missing.append('tokenizer.json OR vocab.json+merges.txt OR tokenizer.model')
        weights = list(model.glob('*.safetensors')) + list(model.glob('pytorch_model*.bin')) if model.is_dir() else []
        shard_missing=[]
        index=next((p for p in [model/'model.safetensors.index.json',model/'pytorch_model.bin.index.json'] if p.is_file()),None)
        if index:
            try:
                mapping=json.loads(index.read_text(encoding='utf-8'))['weight_map']
                for shard in set(mapping.values()):
                    f=(model/shard).absolute()
                    if Path(shard).is_absolute() or '..' in Path(shard).parts or not f.is_file() or f.stat().st_size<=0:shard_missing.append(shard)
            except (OSError,ValueError,KeyError,TypeError) as exc:shard_missing.append('invalid index: '+str(exc))
        bad_sources={}
        if name in ('dream','diffucoder'):
            catalog=MODELS[name]
            for relative, expected in catalog['source_sha256'].items():
                source=model/relative
                actual=hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None
                if actual!=expected:bad_sources[relative]=dict(expected=expected,actual=actual)
            tf=main.get('packages',{}).get('transformers','')
            match=re.match(r'^(\d+)\.(\d+)',tf)
            compatible=bool(match) and (4,46)<=tuple(map(int,match.groups()))<(4,50)
            record('model_runtime:'+name,compatible,dict(transformers=tf,required=catalog['required_transformers'],
                tested_transformers='4.49.0',remedy='Activate the matching Rider environment.'),
                generation_setup)
        record('model:'+name, not missing and bool(weights) and not shard_missing and not bad_sources, dict(path=str(model),
            missing_metadata=missing,tokenizer_layout=tokenizer_layout,weight_files=len(weights),missing_weight_shards=shard_missing,
            source_hash_differences=bad_sources,weights_loaded=False),
            [f'python -B {shlex.quote(str(ROOT/"scripts/download_models.py"))} --models {shlex.quote(name)}'])
    if 'ds1000' in names:
        from ..benchmarks.ds1000 import evaluator, fixtures

        path = opts.get('ds1000_python') or os.environ.get('DS1000_PYTHON') or evaluator_path('ds1000/bin/python')
        pins = evaluator.PINNED_PACKAGES
        result = probe_packages(path, pins)
        bad = _pins(result, pins)
        ok = result.get('ok') and not bad and result.get('python_version','').startswith(('3.10.','3.11.'))
        record('ds1000_evaluator', ok, dict(result, pin_differences=bad))
        exports['DS1000_PYTHON'] = str(Path(path).expanduser().absolute())
        benchmark_root = opts.get('benchmark_root') or os.environ.get('BENCHMARK_ROOT', DEFAULT_BENCHMARK_ROOT)
        fixture_root = fixtures.cache_root(benchmark_root)
        exports['DS1000_FIXTURES'] = str(fixture_root)
        try:
            detail = fixtures.identity(fixture_root)
        except RuntimeError as exc:
            record('ds1000_fixtures', False, dict(path=str(fixture_root), error=str(exc)))
        else:
            record('ds1000_fixtures', True, detail)
    if 'livecodebench' in names:
        from ..benchmarks.livecodebench.evaluator import LCB_REVISION

        configured = opts.get('lcb_repo') or os.environ.get('LCB_REPO')
        repo = Path(configured).expanduser().resolve() if configured else evaluator_path('LiveCodeBench')
        detail=dict(path=str(repo));ok=False
        if (repo/'lcb_runner/evaluation/compute_code_generation_metrics.py').is_file() and shutil.which('git'):
            try:
                revision=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True,env=dict(os.environ,GIT_OPTIONAL_LOCKS='0'),timeout=15).strip()
                dirty=subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','lcb_runner'],text=True,env=dict(os.environ,GIT_OPTIONAL_LOCKS='0'),timeout=15)
                detail.update(revision=revision,source_dirty=bool(dirty.strip()));ok=revision==LCB_REVISION and not dirty.strip()
            except (OSError,subprocess.SubprocessError) as exc:detail['error']=str(exc)
        exports['LCB_REPO']=str(repo)
        record('livecodebench_checkout',ok,detail)
    return dict(ok=all(f['ok'] for f in findings if f['required']),findings=findings,exports=exports,
        recovery_commands=restores,official_controls_required=True,cuda_initialized=False,
        note='Metadata inspection is not an official scorer control or a model trajectory parity test.')
