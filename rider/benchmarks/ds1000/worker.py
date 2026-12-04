"""CPU worker under DS1000_PYTHON; no dependency on the generation environment."""
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1': raise RuntimeError('DS-1000 requires CPU-only worker')
    request = json.load(sys.stdin)
    source = Path(__file__).resolve().parent/'vendor'/'execution.py'
    if request['operation'] == 'self-check':
        result=dict(cpu_only=True,forbidden_modules=sorted(set(sys.modules)&
                    {'torch','tensorflow','transformers','tokenizers','filelock'}))
    elif request['operation'] == 'identity':
        names = ['numpy','pandas','scipy','scikit-learn','matplotlib','seaborn',
                 'statsmodels','gensim','xgboost','torch','tensorflow-cpu']
        result = dict(python=str(Path(sys.executable).absolute()), python_version=sys.version,
            python_major_minor=f'{sys.version_info.major}.{sys.version_info.minor}',
            packages={n:importlib.metadata.version(n) for n in names},
            execution_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
            protocol='official-ds1000-execution-and-api-constraints')
        result['environment_packages']=dict(sorted(
            (dist.metadata['Name'].lower().replace('_','-'),dist.version)
            for dist in importlib.metadata.distributions() if dist.metadata.get('Name')))
    elif request['operation']=='check':
        # Import only the official executor before fork, never tokenizers,
        # filelock or ML frameworks. Each request starts a new interpreter.
        spec = importlib.util.spec_from_file_location('official_ds1000_execution', source)
        module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result = module.check_correctness(request['program'], timeout=request['timeout'], completion_id=request['task_id'])
    else:
        raise ValueError('Unsupported DS-1000 worker operation')
    print(json.dumps(result),flush=True)


if __name__ == '__main__': main()
