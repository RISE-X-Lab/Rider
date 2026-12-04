"""Configuration and orchestration entry point; benchmark details stay in adapters."""
import argparse
import json
import os
from pathlib import Path
from . import DEFAULT_BENCHMARK_ROOT, DEFAULT_MODEL_ROOT, ROOT
from .runtime.groups import select_groups,normalize_model


def assignments(values,allowed,*,cast=str):
    result={}
    for value in values:
        key,sep,raw=value.partition('=')
        if not sep or not raw or key not in allowed or key in result:
            raise ValueError('Use unique NAME=VALUE assignments for selected names: '+value)
        result[key]=cast(raw)
    return result


def arguments(argv=None):
    from .benchmarks import names,normalize_name
    from .models.catalog import MODELS, rollback_divisor
    p=argparse.ArgumentParser(description='Rider — single-GPU benchmark runner',allow_abbrev=False)
    p.add_argument('--benchmarks','--benchmark',nargs='+',type=normalize_name,choices=names(),default=['mbpp'])
    p.add_argument('--groups','--methods',nargs='+',default=['llada'])
    divisors = p.add_mutually_exclusive_group()
    divisors.add_argument('--mu',type=int,
        help='rollback divisor for all selected models (default by model: LLaDA 2, Dream 2, DiffuCoder 8)')
    divisors.add_argument('--dream-mu',type=int,
        help='Legacy Dream-only rollback divisor override')
    p.add_argument('--generation-length',type=int,default=256)
    p.add_argument('--generation-lengths',dest='length_overrides',nargs='+',default=[],metavar='BENCHMARK=LENGTH')
    p.add_argument('--max-updates',type=int,help='Default 4 * generation length for each benchmark')
    p.add_argument('--warmups',type=int,default=2)
    p.add_argument('--workers',type=int,default=8,help='CPU scoring workers')
    p.add_argument('--phase',choices=['clean'],default='clean')
    p.add_argument('--native-algorithm',choices=['entropy','origin'],default='entropy',help='Dream/DiffuCoder native transfer schedule; LLaDA remains low-confidence')
    p.add_argument('--model-paths',nargs='+',default=[],metavar='MODEL=PATH')
    p.add_argument('--benchmark-root',type=Path,default=Path(os.environ.get('BENCHMARK_ROOT', DEFAULT_BENCHMARK_ROOT)))
    p.add_argument('--data-files',nargs='+',default=[],metavar='BENCHMARK=PATH')
    p.add_argument('--benchmark-options',nargs='+',default=[],metavar='BENCHMARK.KEY=VALUE',help='Adapter options; VALUE may be a JSON literal or plain string')
    p.add_argument('--output',type=Path,default=ROOT/'outputs'/'experiment')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--retry-interrupted',action='store_true')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--plan',action='store_true')
    modes.add_argument('--preflight',action='store_true')
    modes.add_argument('--verify-only',action='store_true')
    modes.add_argument('--summarize-only',action='store_true')
    p.add_argument('--evaluators-only',action='store_true',help='With --preflight: inspect data/evaluators without requiring model weights')
    a=p.parse_args(argv)
    try:
        if len(set(a.benchmarks))!=len(a.benchmarks):raise ValueError('Duplicate benchmarks/aliases')
        a.groups=select_groups(a.groups)
        if any(value is not None and value < 1 for value in (a.mu, a.dream_mu)):
            raise ValueError('--mu and --dream-mu require a positive integer')
        divisor_options = dict(rollback_divisor=a.mu, dream_mu=a.dream_mu)
        a.remask_divisors = {
            model: rollback_divisor(model, divisor_options)
            for model in sorted({group.model for group in a.groups if group.algorithm != 'native'})
        }
        a.dream_mu = rollback_divisor('dream', divisor_options)
        a.generation_lengths={b:a.generation_length for b in a.benchmarks}
        a.generation_lengths.update(assignments(a.length_overrides,a.benchmarks,cast=int))
        a.update_caps={b:a.max_updates if a.max_updates is not None else 4*n for b,n in a.generation_lengths.items()}
        if min(a.generation_lengths.values())<2 or a.warmups<0 or a.workers<1:
            raise ValueError('Require generation-length>=2, warmups>=0, workers>=1')
        if any(a.update_caps[b]<a.generation_lengths[b] for b in a.benchmarks):
            raise ValueError('max-updates must be at least every generation length')
        model_env = {'llada': 'MODEL_PATH', 'dream': 'DREAM_MODEL_PATH', 'diffucoder': 'DIFFUCODER_MODEL_PATH'}
        defaults = {
            model: os.environ.get(model_env[model], DEFAULT_MODEL_ROOT / spec['directory'])
            for model, spec in MODELS.items()
        }
        overrides=[]
        for entry in a.model_paths:
            k,sep,v=entry.partition('=')
            if not sep:raise ValueError('Use MODEL=PATH')
            overrides.append(normalize_model(k)+'='+v)
        defaults.update(assignments(overrides,defaults))
        a.model_paths={g.model:str(Path(defaults[g.model]).expanduser().resolve()) for g in a.groups}
        a.data_files=assignments(a.data_files,a.benchmarks)
        extra={b:{} for b in a.benchmarks}
        for raw in a.benchmark_options:
            key,sep,value=raw.partition('=');b,dot,field=key.partition('.')
            if not sep or not dot or b not in extra or not field or field in extra[b]:
                raise ValueError('Use unique selected BENCHMARK.KEY=VALUE: '+raw)
            if field in {'generation_length','max_updates','benchmark_root','benchmark','data_file','subset',
                         'model_protocol','model_protocols'}:
                raise ValueError('Use the dedicated CLI flag for '+field)
            if field in {'mu','dream_mu','rollback_divisor','remask_divisor','remask_divisors'}:
                raise ValueError('Use --mu to configure rollback')
            try:value=json.loads(value)
            except json.JSONDecodeError:pass
            extra[b][field]=value
        a.benchmark_options=extra
        a.output=a.output.expanduser().resolve();a.benchmark_root=a.benchmark_root.expanduser().resolve()
        if a.output==ROOT or ROOT.is_relative_to(a.output) or (a.output.is_relative_to(ROOT) and a.output.relative_to(ROOT).parts[0]!='outputs'):
            raise ValueError('Outputs must be outside the project or in project outputs/')
        if a.retry_interrupted and not a.resume:raise ValueError('--retry-interrupted requires --resume')
        if a.evaluators_only and not a.preflight:raise ValueError('--evaluators-only requires --preflight')
    except ValueError as exc:p.error(str(exc))
    return a


def main(argv=None):
    # Defined below so importing CLI options never imports torch or a model.
    from .runtime.runner import main as run
    run(argv)
