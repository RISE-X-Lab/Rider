"""Model loading and generation only. No benchmark import or scoring logic."""
import hashlib
import json
import os
from pathlib import Path


def load_model(family,path,device='cuda:0',dtype='bfloat16'):
    import torch
    from transformers import AutoModel,AutoTokenizer
    from .catalog import MODELS
    family=family.lower()
    spec=MODELS[family];directory=Path(path).expanduser().resolve()
    if family=='llada':
        from .llada.vendor.modeling_llada_fast import LLaDAModelLM
        cls=LLaDAModelLM
    else:
        for name,expected in spec['source_sha256'].items():
            file=directory/name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Pinned {family} model code/config differs: {file}; download the documented snapshot')
        cls=AutoModel
    options=dict(local_files_only=True)
    if family!='llada':options['trust_remote_code']=True
    tokenizer=AutoTokenizer.from_pretrained(directory,**options)
    model=cls.from_pretrained(directory,torch_dtype=getattr(torch,dtype),**options).to(device).eval()
    model._rider_family=family
    mask=int(model.config.mask_token_id)
    if mask!=spec['mask_token_id']:raise ValueError('Unexpected model mask token')
    eos=tokenizer.eos_token_id
    end_ids=[eos] if isinstance(eos,int) else list(eos or [])
    vocab=tokenizer.get_vocab()
    for label in ['<|im_end|>','<|dlm_pad|>','<|eot_id|>']:
        if label in vocab:end_ids.append(vocab[label])
    metadata=dict(family=family,model_path=str(directory),mask_token_id=mask,
        repository=spec.get('repo_id'),revision=spec.get('revision'),
        end_token_ids=sorted(set(end_ids)),native_recipe=spec['native_recipe'],
        model_specific_policy='LLaDA exact preserved engine' if family=='llada' else
            'Dream shifted logits; model-native end-token behavior; no inherited LLaDA numeric-ID constraints')
    return model,tokenizer,metadata


def generate(model,prompt,group,length,max_updates,generation_options=None):
    import torch
    options=generation_options or {}
    family=group.model
    loaded_family = getattr(model, '_rider_family', getattr(model, '_racer_family', family))
    if loaded_family != family:
        raise ValueError('Group/model family differs')
    if prompt.ndim!=2 or prompt.shape[0]!=1 or prompt.shape[1]<1 or prompt.dtype!=torch.long:
        raise ValueError('Nonempty unpadded batch-one long input required')
    if bool((prompt==model.config.mask_token_id).any()):raise ValueError('Prompt contains model MASK')
    if length<2 or max_updates<1:raise ValueError('Invalid generation budget')
    if family=='llada':
        from ..decoding.config import RiderConfig
        from .catalog import rollback_divisor
        from .llada.generation import generate as generate_llada
        from .llada.methods import method_name, method_spec
        if group.algorithm=='native':method='llada'
        elif group.algorithm=='saber':method='saber'
        else:
            method=method_name(group.stable_steps,group.check_interval,
                group.early if group.threshold_enabled else -1,
                group.late if group.threshold_enabled else -1,
                group.switch_progress)
        spec=method_spec(method)
        config=RiderConfig(stable_steps=spec['stable_steps'],check_interval=spec['check_interval'],
            generation_length=length,max_steps=max_updates,mask_token_id=int(model.config.mask_token_id),threshold_rollback=spec['threshold_rollback'],
            rollback_threshold_start=spec['threshold_start'],rollback_threshold_end=spec['threshold_end'],
            rollback_switch_progress=spec['switch_progress'],
            rollback_divisor=rollback_divisor(family, options if group.algorithm != 'native' else None))
        result=generate_llada(model,prompt,method,config=config)
        if group.algorithm != 'native':
            result['transition'] = dict(min_unmask=config.acceptance_floor, remask_divisor=config.rollback_divisor)
        return result
    if family not in ('dream','diffucoder'):
        raise ValueError('Unsupported model family')
    from .dream.generation import generate_native,generate_with_rollback
    fn=generate_native if group.algorithm=='native' else generate_with_rollback
    # Benchmark prompts/scorers are preserved. The numeric-ID LLaDA-only
    # decoding rules cannot be transplanted into a different vocabulary.
    with torch.inference_mode():
        result=fn(model,prompt,group,length,max_updates,options)
    result['effective_generation_options']=dict(native_algorithm=options.get('native_algorithm','entropy'),
        end_token_policy='model-native',suppress_end_acceptance=False,
        ignored_llada_options={k:v for k,v in options.items() if k in ('suppress_end_acceptance','end_token_policy')},
        logit_shift=1)
    return result
