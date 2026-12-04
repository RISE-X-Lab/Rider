"""Greedy, single-block Saber decisions, separated from model execution.

Adapted from zhaoyMa/Saber decoding.py at a5433184cd627d9a0e31f26981736eca72802e47.
The original full-forward implementation is the test oracle. See third-party notices.
"""

from dataclasses import dataclass

import torch


@dataclass
class Decision:
    accepted: torch.Tensor
    rolled_back: torch.Tensor
    done: bool
    threshold_filtered_rollback: torch.Tensor
    rollback_threshold: torch.Tensor | None
    rollback_progress: torch.Tensor | None
    confidence_delta: torch.Tensor


class Saber:
    def __init__(self, tokens: torch.Tensor, prompt_length: int, config):
        self.config = config
        self.generation = torch.zeros_like(tokens, dtype=torch.bool)
        self.generation[:, prompt_length:] = True
        self.committed = torch.zeros_like(self.generation)
        self.final_confidence = torch.full_like(tokens, -torch.inf, dtype=torch.float32)
        self.last_confidence = torch.zeros_like(tokens, dtype=torch.float32)
        self.rollback_progress = torch.zeros((), device=tokens.device)
        self.generation_length = tokens.shape[1] - prompt_length

    def step(self, tokens: torch.Tensor, prediction: torch.Tensor, probability: torch.Tensor) -> Decision:
        confidence = torch.where(self.generation, probability, -torch.inf)
        delta = confidence - self.last_confidence
        delta = torch.where(torch.isfinite(delta), delta, torch.inf)
        self.last_confidence = confidence
        rollback_threshold = None
        if self.config.threshold_rollback:
            # Measure before acceptance; rollbacks cannot move the switch back.
            filled_fraction = self.committed.sum().float() / self.generation_length
            self.rollback_progress = torch.maximum(self.rollback_progress, filled_fraction)
            rollback_threshold = torch.where(
                self.rollback_progress < self.config.rollback_switch_progress,
                torch.full_like(self.rollback_progress, self.config.rollback_threshold_start),
                torch.full_like(self.rollback_progress, self.config.rollback_threshold_end),
            )
        available = torch.where(self.committed, -torch.inf, confidence)

        # Keep full-sequence topk ordering, including upstream tie behavior.
        history = self.final_confidence[0]
        history = history[history > -torch.inf]
        threshold = history.mean() if history.numel() else 1
        selected = (available[0] > threshold).nonzero(as_tuple=True)[0]
        n, mu = self.config.acceptance_floor, self.config.rollback_divisor
        if selected.numel() < n:
            selected = torch.topk(available[0], k=n).indices
            if self.config.threshold_rollback:
                # Fewer rollbacks can leave one MASK. Do not pad acceptance
                # with an already committed token or a prompt position.
                selected = selected[torch.isfinite(available[0, selected])]
        accepted = torch.zeros_like(self.generation)
        accepted[0, selected] = True
        self.committed |= accepted
        candidates = torch.where(self.generation, prediction, tokens)
        tokens[accepted] = candidates[accepted]
        self.final_confidence = torch.where(accepted, probability, self.final_confidence)

        rolled_back = torch.zeros_like(accepted)
        threshold_filtered_rollback = torch.zeros_like(accepted)
        done = bool(self.committed[self.generation].all()) or bool((tokens != self.config.mask_token_id).all())
        if not done:
            removal = torch.where(self.generation & (tokens != self.config.mask_token_id), delta, torch.inf)
            fixed = max(n, selected.numel())
            count = min(max(n // 2, (fixed + mu - 1) // mu), fixed - 1)
            removed = torch.topk(removal[0], k=count, largest=False).indices
            # Archer's boundary filter: degenerate all-inf ties must not remask prompt.
            removed = removed[self.generation[0, removed]]
            if rollback_threshold is not None:
                # Preserve the candidate ranking, using the old quota as a cap.
                # No decline above tau means no rollback and no replacement.
                qualifies = delta[0, removed].float() < -rollback_threshold
                threshold_filtered_rollback[0, removed[~qualifies]] = True
                removed = removed[qualifies]
            rolled_back[0, removed] = True
            tokens[rolled_back] = self.config.mask_token_id
            self.committed[rolled_back] = False
            # Upstream intentionally keeps historical final_confidence on rollback.
        return Decision(
            accepted,
            rolled_back,
            done,
            threshold_filtered_rollback,
            rollback_threshold,
            self.rollback_progress if rollback_threshold is not None else None,
            delta,
        )
