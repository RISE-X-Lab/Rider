"""Dream rollback decoding with optional Rider caching and threshold filtering.

Saber transition follows Archer/run_backup/src/archer/dream.py, itself adapted
from Saber a5433184cd627d9a0e31f26981736eca72802e47. n=2, configurable
Dream rollback divisor, first-ever acceptance confidence, CURRENT committed-token ranking. Delta
filters that ranking; it never silently replaces it with LLaDA ranking.
"""
import math
from contextlib import nullcontext
from types import SimpleNamespace
import torch
from ..catalog import rollback_divisor
from .executor import DreamExecutor


@torch.inference_mode()
def generate_native(model,prompt,group,length,max_updates,options=None):
    options=options or {};alg=options.get('native_algorithm','entropy')
    if alg not in ('entropy','origin','maskgit_plus','topk_margin'):
        raise ValueError('Unsupported released Dream native algorithm')
    if max_updates<length:
        raise ValueError('Native fixed-step schedule requires max-updates >= generation length')
    kwargs=dict(max_new_tokens=length,steps=length,temperature=0.,alg=alg,alg_temp=0.,
                output_history=False,return_dict_in_generate=True)
    out=model.diffusion_generate(prompt,attention_mask=None,**kwargs)
    tokens=out.sequences
    result=dict(tokens=tokens,steps=length,nfe=length,
        finished=not bool((tokens[:,prompt.shape[1]:]==model.config.mask_token_id).any()),
        native_recipe=dict(algorithm=alg,steps=length,temperature=0.,alg_temp=0.,released_api=True))
    return result


@torch.inference_mode()
def generate_with_rollback(model,prompt,group,length,max_updates,options=None):
    options=options or {};p=prompt.shape[1];total=p+length;mask=int(model.config.mask_token_id)
    remask_divisor=rollback_divisor(group.model,options)
    from ...decoding.cache import StabilityCache
    config=SimpleNamespace(mask_token_id=mask,stable_steps=group.stable_steps,check_interval=group.check_interval)
    x=prompt.new_full((1,total),mask);x[:,:p]=prompt
    policy=StabilityCache(x,config)
    cached = group.algorithm in ('caster', 'rider')
    filtered = cached and group.threshold_enabled
    first=torch.full(x.shape,float('nan'),dtype=torch.float32,device=x.device)
    progress=torch.zeros((),device=x.device)
    # Every generated target i reads model row i-1. Cached distributions belong
    # to generation targets only, not the potentially long prompt.
    distributions=None;last_pmax=torch.zeros((length,),device=x.device,dtype=torch.float32)
    prediction=torch.empty((length,),device=x.device,dtype=torch.long);pmax=None
    all_rows=torch.arange(total,device=x.device)
    executor=DreamExecutor(model,total) if cached else None
    with executor if cached else nullcontext():
        for step in range(1,max_updates+1):
            if cached:
                active=policy.select(x,step)
                # MASK inputs execute normally; MASK target predictions also
                # need their predecessor input row, even when it is stable.
                need=(x[0]==mask).nonzero(as_tuple=True)[0]-1
                active=torch.unique(torch.cat((active,need[need>=0])),sorted=True)
                logits=executor.forward(x,active)
            else:
                active=all_rows;logits=model(x,attention_mask='full',use_cache=False,return_dict=True).logits
            fresh_argmax=logits.argmax(-1)
            probabilities=logits.softmax(-1)
            if distributions is None:
                distributions=probabilities.new_zeros((length,probabilities.shape[-1]))
                pmax=probabilities.new_empty((length,))
            active_targets=active+1;take=(active_targets>=p)&(active_targets<total)
            targets=active_targets[take]-p;new_probs=probabilities[0,take]
            prediction[targets]=fresh_argmax[0,take]
            distributions.index_copy_(0,targets,new_probs)
            pmax[targets]=probabilities.gather(-1,fresh_argmax.unsqueeze(-1)).squeeze(-1)[0,take]
            if filtered:
                delta=pmax-last_pmax
                last_pmax=pmax.clone()
            if cached:policy.observe(x,active,fresh_argmax,step)
            progress=torch.maximum(progress,(x[0,p:]!=mask).sum().float()/length)
            tau=torch.where(progress<group.switch_progress,
                progress.new_tensor(group.early),progress.new_tensor(group.late)) if filtered else None
            masked=(x[0,p:]==mask);masked_positions=masked.nonzero(as_tuple=True)[0]
            history=first[~torch.isnan(first)]
            threshold=history.mean() if history.numel() else 1.
            chosen=masked_positions[pmax[masked_positions]>threshold]
            if chosen.numel()<2:
                k=min(2,masked_positions.numel())
                chosen=masked_positions[torch.topk(pmax[masked_positions],k=k).indices]
            accepted=torch.zeros_like(x,dtype=torch.bool);accepted[0,p+chosen]=True
            x[0,p+chosen]=prediction[chosen]
            record=accepted&torch.isnan(first)
            full_conf=first.new_full(x.shape,-torch.inf);full_conf[0,p:]=pmax
            first[record]=full_conf[record]
            done=not bool((x==mask).any());rolled=torch.zeros_like(accepted);raw=x.new_empty(0);count=0
            current_token=distributions.gather(1,x[0,p:].unsqueeze(-1)).squeeze(-1)
            if not done:
                positions=(x[0,p:]!=mask).nonzero(as_tuple=True)[0]
                if positions.numel()>1:
                    new_count=int(chosen.numel())
                    count=min(max(1,min(math.ceil(new_count/remask_divisor),new_count-1)),positions.numel()-1)
                    raw=positions[torch.topk(-current_token[positions],k=count).indices]
                    removed=raw if tau is None else raw[delta[raw].float()<-tau]
                    rolled[0,p+removed]=True;x[rolled]=mask
            if cached:
                # No delta/history reset, including same-update accept/remask.
                changed=torch.zeros_like(accepted);changed[0,p+chosen]=True
                policy.invalidate(changed|rolled)
            if done:break
    result=dict(tokens=x,steps=step,nfe=step,finished=done,
        transition=dict(family='dream',min_unmask=2,remask_divisor=remask_divisor,
            ranking='current_committed_token_probability',logit_shift=1,
            history='first-ever acceptance',delta_basis='pmax',
            cache_clock='input row and raw-row argmax; MASK target predecessors forced fresh'))
    return result
