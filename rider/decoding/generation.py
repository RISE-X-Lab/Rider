"""Model execution → fresh observations → Saber decisions → cache invalidation."""

from dataclasses import dataclass

import torch

from ..models.llada.executor import LLaDAExecutor
from .cache import StabilityCache
from .config import RiderConfig
from .saber import Saber


@dataclass
class GenerationResult:
    tokens: torch.Tensor
    steps: int
    nfe: int
    stats: dict
    trace: list[dict]


@torch.inference_mode()
def generate(model, prompt: torch.Tensor, config: RiderConfig | None = None, *, trace: bool = False):
    """Greedy, batch-one, single-block generation with per-position caching.

    check_interval=1 disables cache reuse. Set threshold_rollback=False as well
    to reproduce the original Saber decisions.
    """
    config = config or RiderConfig()
    if prompt.ndim != 2 or prompt.shape[0] != 1 or prompt.shape[1] == 0 or prompt.dtype != torch.long:
        raise ValueError("prompt must be a nonempty [1, length] long tensor")
    if (prompt == config.mask_token_id).any():
        raise ValueError("prompt must not contain MASK tokens")
    if prompt.device != model.device:
        raise ValueError("prompt and model must be on the same device")
    prompt_length = prompt.shape[1]
    length = prompt_length + config.generation_length
    tokens = prompt.new_full((1, length), config.mask_token_id)
    tokens[:, :prompt_length] = prompt
    policy = StabilityCache(tokens, config)
    sampler = Saber(tokens, prompt_length, config)
    prediction = torch.empty_like(tokens)
    probability = None
    history = []
    counts = []

    with LLaDAExecutor(model, length) as executor:
        for step in range(1, config.max_steps + 1):
            active = policy.select(tokens, step)
            logits = executor.forward(tokens, active)
            fresh = logits.argmax(dim=-1)
            fresh_probability = logits.softmax(dim=-1).gather(-1, fresh.unsqueeze(-1)).squeeze(-1)
            if probability is None:
                probability = fresh_probability.new_empty((1, length))
            prediction[:, active] = fresh
            probability[:, active] = fresh_probability
            policy.observe(tokens, active, fresh, step)
            before = tokens.clone()
            decision = sampler.step(tokens, prediction, probability)
            policy.invalidate((tokens != before) | decision.rolled_back)
            counts.append(
                torch.stack(
                    (
                        (active < prompt_length).sum(),
                        (active >= prompt_length).sum(),
                        decision.accepted.sum(),
                        decision.rolled_back.sum(),
                        decision.threshold_filtered_rollback.sum(),
                    )
                )
            )
            if trace:
                history.append(
                    {
                        "step": step,
                        "input": before.cpu(),
                        "active": active.cpu(),
                        "prediction": prediction.cpu().clone(),
                        "probability": probability.cpu().clone(),
                        "confidence_delta": decision.confidence_delta.cpu(),
                        "accepted": decision.accepted.cpu(),
                        "rolled_back": decision.rolled_back.cpu(),
                        "threshold_filtered_rollback": decision.threshold_filtered_rollback.cpu(),
                        "rollback_threshold": (
                            decision.rollback_threshold.item() if decision.rollback_threshold is not None else None
                        ),
                        "rollback_progress": (
                            decision.rollback_progress.item() if decision.rollback_progress is not None else None
                        ),
                        "output": tokens.cpu().clone(),
                        "streak": policy.streak.cpu().clone(),
                        "next_check": policy.next_check.cpu().clone(),
                    }
                )
            if decision.done:
                totals = torch.stack(counts).sum(0).tolist()
                computed = totals[0] + totals[1]
                stats = {
                    "prompt_rows": totals[0],
                    "generation_rows": totals[1],
                    "computed_rows": computed,
                    "dense_rows": step * length,
                    "reused_fraction": 1 - computed / (step * length),
                    "accepted": totals[2],
                    "rolled_back": totals[3],
                    "threshold_filtered_rollbacks": totals[4],
                }
                return GenerationResult(tokens, step, step, stats, history)
    raise RuntimeError(f"Saber did not finish within max_steps={config.max_steps}")
