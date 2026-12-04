"""Full-forward Saber and original LLaDA low-confidence schedule, batch one."""
import torch
from ...decoding.saber import Saber
@torch.inference_mode()
def generate(model, prompt, config, method):
    p = prompt.shape[1]
    tokens = prompt.new_full((1, p + config.generation_length), config.mask_token_id)
    tokens[:, :p] = prompt
    is_llada = method == 'llada'
    if not is_llada:
        sampler=Saber(tokens,p,config)
    # LLaDA steps=length, block_length=length, CFG=0, temperature=0,
    # low_confidence. At this setting official uniform transfer is one/update.
    # Logits/softmax keep the original dtype. No EOS/logit/think boosts.
    limit = config.generation_length if is_llada else config.max_steps
    for step in range(1, limit + 1):
        logits = model(tokens, use_cache=False, return_dict=True).logits
        prediction = logits.argmax(-1)
        probability = logits.softmax(-1).gather(-1, prediction.unsqueeze(-1)).squeeze(-1)
        if is_llada:
            mask = tokens == config.mask_token_id
            confidence = torch.where(mask, probability, -torch.inf)
            accepted = torch.zeros_like(mask)
            selected = torch.topk(confidence[0], k=1).indices
            accepted[0, selected] = True
            tokens[accepted] = prediction[accepted]
            done = step == limit
        else:
            done = sampler.step(tokens,prediction,probability).done
        if done: break
    result = dict(tokens=tokens, steps=step, nfe=step, finished=bool(done))
    return result
