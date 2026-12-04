"""Benchmark-independent single-GPU runner with separately executed scoring."""
import csv
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from .. import ROOT
from ..cli import arguments
from .storage import digest,file_hash,model_identity,now,read,seal,verify,write,lock

RUN_PROTOCOL = 'rider-paper-20261128'


def worker(operation,benchmark,subset,options,responses=None):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',USE_TORCH='0',USE_TF='0',USE_FLAX='0',
        TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',PYTHONIOENCODING='utf-8')
    env['PYTHONPATH']=str(ROOT)+os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else str(ROOT)
    if os.name!='nt':env.update(TMPDIR='/tmp',TEMP='/tmp',TMP='/tmp')
    # File transport tolerates official scorers printing progress to stdout.
    with tempfile.TemporaryDirectory(prefix='cv4_') as temp:
        request=Path(temp)/'request.json';result=Path(temp)/'result.json'
        write(request,dict(operation=operation,benchmark=benchmark,subset=subset,options=options,responses=responses))
        subprocess.run([sys.executable,'-B','-m','rider.benchmarks.worker',str(request),str(result)],env=env,check=True)
        return read(result)


def options_for(args,name):
    from ..benchmarks import get
    adapter=get(name)
    result=dict(benchmark=name,benchmark_root=str(args.benchmark_root),workers=args.workers,
        data_file=args.data_files.get(name),generation_length=args.generation_lengths[name],
        max_updates=args.update_caps[name],native_algorithm=args.native_algorithm)
    result.update(adapter.default_options())
    result.update(args.benchmark_options[name])
    if int(result['workers'])<1:raise ValueError('Adapter workers must be positive')
    if hasattr(adapter,'model_protocols'):
        protocols = adapter.model_protocols(result,args.model_paths)
        if protocols:
            result['model_protocols'] = protocols
    return result


def options_for_group(options,group):
    protocol = options.get('model_protocols',{}).get(group.model)
    return dict(options,model_protocol=protocol) if protocol else options


def plan(args):
    from ..benchmarks import CATALOG

    data_paths = {
        name: args.data_files.get(name, str(args.benchmark_root / CATALOG[name]['snapshot']['file']))
        for name in args.benchmarks
    }
    result = dict(protocol=RUN_PROTOCOL,benchmarks=args.benchmarks,
        groups=[g.to_dict() for g in args.groups],generation_lengths=args.generation_lengths,
        max_updates=args.update_caps,phase=args.phase,warmups=args.warmups,workers=args.workers,
        model_paths=args.model_paths,benchmark_root=str(args.benchmark_root),data_paths=data_paths,
        benchmark_options=args.benchmark_options,
        dream_mu=args.dream_mu,
        remask_divisors=args.remask_divisors,
        temperature=0,batch_size=1,seed=42,serial_one_gpu=True,model_loaded=False,cuda_used=False,
        timing='Synchronized generator only')
    for name in args.benchmarks:
        protocols = options_for(args,name).get('model_protocols')
        if protocols:
            result.setdefault('model_protocols',{})[name] = protocols
    return result


def load_clean(path,index,task,group,identity,length):
    row=verify(read(path))
    if (row['index'],row['task_id'],row['group'],row['identity_sha256'])!=(index,str(task['task_id']),group.to_dict(),identity):
        raise ValueError('Saved clean identity differs: '+str(path))
    if not math.isfinite(row['seconds']) or row['seconds']<=0 or row['steps']<1 or row['nfe']<1:
        raise ValueError('Invalid clean timing/counts: '+str(path))
    if len(row['generated_ids'])!=length:raise ValueError('Saved generation length differs')
    return row


def interruption(directory,retry):
    marker=directory/'clean_inflight.json'
    if not marker.exists():return
    saved=read(marker)
    receipt=directory/'tasks'/f"{saved['index']:05}.json"
    if receipt.exists():verify(read(receipt));marker.unlink();return
    if not retry:raise RuntimeError('Interrupted work retained: '+str(marker)+'; inspect, then --resume --retry-interrupted')
    archive=directory/'interrupted'/now().replace(':','').replace('+','_');archive.mkdir(parents=True)
    marker.replace(archive/marker.name)


def generate_call(model,tokenizer,metadata,group,length,cap,generation_options):
    import torch
    from ..models.api import generate
    def call(messages,trailing):
        text=tokenizer.apply_chat_template(messages,add_generation_prompt=True,tokenize=False)+trailing
        prompt=tokenizer(text,return_tensors='pt')['input_ids'].to(model.device)
        limit=getattr(model.config,'max_position_embeddings',getattr(model.config,'max_sequence_length',None))
        if isinstance(limit,int) and not getattr(model.config,'rope',False) and prompt.shape[1]+length>limit:
            raise ValueError(f'Prompt plus generation exceeds context ({prompt.shape[1]}+{length}>{limit}); no truncation')
        torch.manual_seed(42)
        torch.cuda.synchronize();started=time.perf_counter()
        result=generate(model,prompt,group,length,cap,generation_options=generation_options)
        torch.cuda.synchronize();elapsed=time.perf_counter()-started
        ids=result['tokens'][0,prompt.shape[1]:].tolist();masked=metadata['mask_token_id'] in ids
        if len(ids)!=length:raise RuntimeError('Backend returned a different generation interval')
        row=dict(generated_ids=ids,generated_text_full=tokenizer.batch_decode([ids],skip_special_tokens=True)[0],
            seconds=elapsed,steps=int(result['steps']),nfe=int(result['nfe']),finished=bool(result['finished']),
            contains_mask=masked,complete=bool(result['finished']) and not masked,
            hit_step_cap=int(result['steps'])>=cap and (not result['finished'] or masked),
            prompt_ids=prompt[0].tolist(),prompt_length=prompt.shape[1])
        row['prompt_ids_sha256']=digest(row['prompt_ids'])
        for key in ('effective_generation_options','transition','native_recipe','config','method_config'):
            if key in result:row[key]=result[key]
        return row
    return call


def task_generation(adapter,task,options,call):
    messages,trailing=adapter.messages(task,options)
    row=call(messages,trailing)
    row['timing']='Synchronized generator only, excludes prompt preparation/decode/evaluation/I/O'
    return row


def summarize(output,names,groups):
    flat=[]
    for name in names:
        if not (output/name/'subset.json').exists():continue
        subset=read(output/name/'subset.json');n=len(subset['tasks']);methods={}
        for group in groups:
            directory=output/name/group.name;files=sorted((directory/'tasks').glob('*.json'))
            if len(files)!=n:continue
            rows=[verify(read(p)) for p in files];evpath=directory/'evaluation.json'
            ev=verify(read(evpath)) if evpath.exists() else None
            seconds=sum(r['seconds'] for r in rows);steps=sum(r['steps'] for r in rows)
            s=dict(benchmark=name,group=group.name,model=group.model,algorithm=group.algorithm,
                delta_basis=group.delta_basis,tasks=n,passes=ev['passes'] if ev else None,
                accuracy=ev['passes']/n if ev else None,seconds_per_task=seconds/n,updates_per_task=steps/n,
                nfe_per_task=sum(r['nfe'] for r in rows)/n,milliseconds_per_update=1000*seconds/steps,
                incomplete_tasks=sum(not r['complete'] for r in rows),capped_tasks=sum(r['hit_step_cap'] for r in rows))
            transition = rows[0].get('transition', {})
            if 'remask_divisor' in transition:
                s['remask_divisor'] = transition['remask_divisor']
            methods[group.name]=s
        for group in groups:
            if group.name not in methods:continue
            s=methods[group.name];base=next((x for x in methods.values() if x['model']==group.model and x['algorithm']=='saber'),None)
            s['same_model_saber_speedup']=base['seconds_per_task']/s['seconds_per_task'] if base else None
            flat.append(s)
        write(output/name/'summary.json',seal(dict(benchmark=name,methods=methods)))
    write(output/'summary.json',seal(dict(rows=flat,pooled_accuracy=None)))
    columns=['benchmark','group','model','algorithm','delta_basis','remask_divisor','tasks','passes','accuracy','seconds_per_task',
        'updates_per_task','nfe_per_task','milliseconds_per_update','same_model_saber_speedup','incomplete_tasks','capped_tasks']
    with (output/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,columns,extrasaction='ignore');writer.writeheader();writer.writerows(flat)

def score_groups(output,name,subset,groups,cleans,options,fingerprint):
    tasks=subset['tasks']
    for group in groups:
        directory=output/name/group.name;rows=[cleans[name,group.name][i] for i in range(len(tasks))]
        path=directory/'evaluation.json'
        binding=dict(generation_identity=fingerprint,clean_records=[r['record_sha256'] for r in rows],benchmark=name,group=group.name)
        if path.exists():
            ev=verify(read(path))
            if (ev['identity']!=binding or ev['passes']!=sum(r['passed'] for r in ev['rows']) or
                [r['task_id'] for r in ev['rows']]!=[str(t['task_id']) for t in tasks]):raise ValueError('Evaluation binding/totals differ')
            continue
        responses=[r['generated_text_full'] for r in rows]
        scored=worker('evaluate',name,subset,options_for_group(options,group),responses)
        if len(scored)!=len(tasks) or [r['task_id'] for r in scored]!=[str(t['task_id']) for t in tasks]:raise ValueError('Scorer task count/order differs')
        write(path,seal(dict(identity=binding,rows=scored,tasks=len(tasks),passes=sum(r['passed'] for r in scored))))


def main(argv=None):
    args=arguments(argv)
    if args.plan:print(json.dumps(plan(args),indent=2));return
    from .release import verify_bundle
    bundle=verify_bundle()
    if args.verify_only:return
    if args.summarize_only:
        saved=verify(read(args.output/'manifest.json'))
        if saved['identity']['source_files']!=bundle['files']:raise ValueError('Different source release')
        from .groups import Group
        args.benchmarks=saved['identity']['benchmarks'];args.groups=[Group(**v) for v in saved['identity']['groups']]
        with lock(args.output):summarize(args.output,args.benchmarks,args.groups)
        return
    from ..benchmarks import get
    from .environment import inspect
    options={b:options_for(args,b) for b in args.benchmarks}
    subsets={b:get(b).load(args.benchmark_root,options[b]) for b in args.benchmarks}
    specs=[dict(name=n,path=p) for n,p in args.model_paths.items()]
    environment_options=dict(vars(args))
    for opts in options.values():
        for key in ('lcb_repo','ds1000_python'):
            if key in opts:environment_options[key]=opts[key]
    env=inspect(args.benchmarks,[] if args.evaluators_only else specs,environment_options)
    print(json.dumps(env,ensure_ascii=False,indent=2),flush=True)
    if not env['ok']:raise RuntimeError('Preflight environment missing/incompatible; see the preflight report and README.md')
    os.environ.update(env.get('exports',{}))
    if env.get('exports',{}).get('LCB_REPO'):
        for opts in options.values():opts.setdefault('lcb_repo',env['exports']['LCB_REPO'])
    controls={b:worker('preflight',b,subsets[b],options[b]) for b in args.benchmarks}
    if args.preflight:
        print(json.dumps(dict(preflight='passed',benchmarks=controls,model_loaded=False,cuda_used=False),ensure_ascii=False,indent=2));return
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','').strip()
    if not visible or visible=='-1' or ',' in visible:raise ValueError('Export exactly one CUDA_VISIBLE_DEVICES')
    models={n:model_identity(p) for n,p in args.model_paths.items()}
    identity=dict(protocol=RUN_PROTOCOL,source_files=bundle['files'],models=models,
        benchmarks=args.benchmarks,subsets={b:digest(s) for b,s in subsets.items()},groups=[g.to_dict() for g in args.groups],
        generation_lengths=args.generation_lengths,update_caps=args.update_caps,options=options,warmups=args.warmups,
        remask_divisors=args.remask_divisors,
        temperature=0,seed=42,cuda_visible_devices=visible,evaluator_controls=controls)
    fingerprint=digest(identity);output=args.output
    if output.exists() and any(output.iterdir()):
        if not args.resume or not (output/'manifest.json').exists():raise ValueError('Use a fresh output or identical --resume')
        if verify(read(output/'manifest.json'))['identity']!=identity:raise ValueError('Resume source/model/data/config/evaluator identity differs')
    # Validate existing generation receipts before loading a model.
    cleans={}
    prior_runtime=verify(read(output/'runtime.json')) if (output/'runtime.json').exists() else None
    for b in args.benchmarks:
        for g in args.groups:
            d=output/b/g.name;files=list((d/'tasks').glob('*.json'));rows={}
            for p in files:
                i=int(p.stem)
                if p.name!=f'{i:05}.json' or not 0<=i<len(subsets[b]['tasks']):raise ValueError('Unexpected clean index')
                rows[i]=load_clean(p,i,subsets[b]['tasks'][i],g,fingerprint,args.generation_lengths[b])
                if prior_runtime is None or rows[i]['runtime_sha256']!=prior_runtime['record_sha256']:raise ValueError('Saved runtime binding differs')
            cleans[b,g.name]=rows
    import torch
    import importlib.metadata
    from ..models.api import load_model
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one visible CUDA GPU required')
    torch.manual_seed(42)
    runtime=seal(dict(python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,
        packages={n:importlib.metadata.version(n) for n in ['transformers','tokenizers','numpy']},
        device=torch.cuda.get_device_name(0),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32))
    model=tokenizer=metadata=None;active_model=None
    with lock(output):
        if (output/'runtime.json').exists() and read(output/'runtime.json')!=runtime:raise ValueError('Runtime differs from saved clean')
        if not (output/'manifest.json').exists():write(output/'manifest.json',seal(dict(identity=identity,created_utc=now())))
        write(output/'runtime.json',runtime)
        write(output/'preflight.json',seal(dict(controls=controls,environment=env,created_utc=now())))
        for b in args.benchmarks:
            adapter=get(b);subset=subsets[b];tasks=subset['tasks'];write(output/b/'subset.json',subset)
            for group in args.groups:
                directory=output/b/group.name;clean=cleans[b,group.name]
                group_options=options_for_group(options[b],group)
                need_clean=len(clean)<len(tasks)
                if need_clean:
                    if active_model!=group.model:
                        model=tokenizer=metadata=None;gc.collect();torch.cuda.empty_cache()
                        model,tokenizer,metadata=load_model(group.model,args.model_paths[group.model])
                        active_model=group.model;write(output/'models'/f'{group.model}.json',metadata)
                    generation_options=adapter.generation_options(subset)
                    generation_options['native_algorithm']=args.native_algorithm
                    if group.algorithm!='native':
                        generation_options['rollback_divisor']=args.remask_divisors[group.model]
                    call=generate_call(model,tokenizer,metadata,group,args.generation_lengths[b],args.update_caps[b],generation_options)
                    warmup=subset.get('warmup_task',tasks[0])
                    interruption(directory,args.retry_interrupted)
                    warm=[task_generation(adapter,warmup,group_options,call) for _ in range(args.warmups)]
                    write(directory/'warmups.json',dict(excluded=True,rows=warm))
                    for i,task in enumerate(tasks):
                        if i in clean:continue
                        marker=directory/'clean_inflight.json';write(marker,dict(index=i,task_id=str(task['task_id']),created_utc=now()))
                        row=task_generation(adapter,task,group_options,call)
                        row=seal(dict(index=i,task_id=str(task['task_id']),group=group.to_dict(),identity_sha256=fingerprint,runtime_sha256=runtime['record_sha256'],**row))
                        write(directory/'tasks'/f'{i:05}.json',row);clean[i]=row;marker.unlink()
                        print(f'CLEAN {b} {group.name} {i+1}/{len(tasks)}: {row["steps"]} updates {row["seconds"]:.6f}s',flush=True)
            score_groups(output,b,subset,args.groups,cleans,options[b],fingerprint)
            summarize(output,args.benchmarks,args.groups)
    from .release import verify_bundle
    verify_bundle()
