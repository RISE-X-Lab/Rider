"""LLaDA generation with stability-guided cached rows and pmax rollback."""
from dataclasses import asdict
import torch
from ...decoding.config import RiderConfig
from .executor import LLaDAExecutor
from ...decoding.cache import StabilityCache
from ...decoding.saber import Saber
from .methods import method_spec


@torch.inference_mode()
def _generate(model,prompt,config):
    p = prompt.shape[1]
    length = p + config.generation_length
    tokens = prompt.new_full((1, length), config.mask_token_id)
    tokens[:, :p] = prompt
    policy = StabilityCache(tokens, config)
    sampler = Saber(tokens,p,config)
    prediction = torch.empty_like(tokens)
    probability = None
    with LLaDAExecutor(model, length) as executor:
        for step in range(1, config.max_steps + 1):
            active = policy.select(tokens, step)
            logits = executor.forward(tokens, active)
            fresh = logits.argmax(-1)
            probabilities = logits.softmax(-1)
            pm = probabilities.gather(-1, fresh.unsqueeze(-1)).squeeze(-1)
            if probability is None:
                probability = pm.new_empty(tokens.shape)
            prediction[:, active] = fresh
            probability[:, active] = pm
            policy.observe(tokens, active, fresh, step)
            before = tokens.clone()
            decision = sampler.step(tokens, prediction, probability)
            policy.invalidate((tokens != before) | decision.rolled_back)
            if decision.done:
                break
    return dict(tokens=tokens, steps=step, nfe=step, finished=bool(decision.done))


@torch.inference_mode()
def generate(model,prompt,method,*,config=None):
    spec = method_spec(method)
    config = config or RiderConfig(stable_steps=spec['stable_steps'], check_interval=spec['check_interval'],
        threshold_rollback=spec['threshold_rollback'], rollback_threshold_start=spec['threshold_start'],
        rollback_threshold_end=spec['threshold_end'], rollback_switch_progress=spec['switch_progress'])
    if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0 or prompt.dtype != torch.long:
        raise ValueError('Nonempty batch-one long prompt required')
    if bool((prompt == config.mask_token_id).any()) or prompt.device != model.device:
        raise ValueError('Prompt contains MASK or prompt/model devices differ')
    expected = (spec['stable_steps'], spec['check_interval'], spec['threshold_rollback'],
                spec['threshold_start'], spec['threshold_end'], spec['switch_progress'])
    actual = (config.stable_steps, config.check_interval, config.threshold_rollback,
              config.rollback_threshold_start, config.rollback_threshold_end, config.rollback_switch_progress)
    if expected != actual:
        raise ValueError('Method settings differ from supplied config')
    if method in ('llada','saber'):
        from .baselines import generate as baseline_generate
        result=baseline_generate(model,prompt,config,method)
    else:
        result=_generate(model,prompt,config)
    result.update(method=method, config=asdict(config), method_config=spec)
    return result
