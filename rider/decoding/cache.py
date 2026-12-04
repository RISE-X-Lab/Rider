"""One position policy for both prompt and response; no prefix special case."""

import torch

from .config import RiderConfig


class StabilityCache:
    def __init__(self, tokens: torch.Tensor, config: RiderConfig):
        self.config = config
        self.last_input = torch.full_like(tokens, -1)
        self.last_prediction = torch.full_like(tokens, -1)
        self.streak = torch.zeros_like(tokens)
        self.next_check = torch.zeros_like(tokens)

    def select(self, tokens: torch.Tensor, step: int) -> torch.Tensor:
        """Return absolute positions whose Q/K/V, FFN and logits must be computed."""
        active = (
            (tokens == self.config.mask_token_id)
            | (tokens != self.last_input)
            | (self.streak < self.config.stable_steps)
            | (step >= self.next_check)
        )
        return active[0].nonzero(as_tuple=True)[0]

    def observe(self, tokens: torch.Tensor, positions: torch.Tensor, predictions: torch.Tensor, step: int):
        """Only real forward outputs are evidence. Skipped rounds never grow a streak."""
        inputs = tokens[:, positions]
        unchanged = (inputs == self.last_input[:, positions]) & (predictions == self.last_prediction[:, positions])
        streak = torch.where(unchanged, self.streak[:, positions] + 1, 1)
        streak = streak.clamp(max=self.config.stable_steps)
        streak = torch.where(inputs == self.config.mask_token_id, 0, streak)
        self.streak[:, positions] = streak
        self.last_input[:, positions] = inputs
        self.last_prediction[:, positions] = predictions
        interval = torch.where(streak >= self.config.stable_steps, self.config.check_interval, 1)
        self.next_check[:, positions] = step + interval

    def invalidate(self, changed: torch.Tensor):
        """Also invalidate explicit rollback events, including MASK→A→MASK in one round."""
        self.streak.masked_fill_(changed, 0)
        self.last_input.masked_fill_(changed, -1)
        self.last_prediction.masked_fill_(changed, -1)
        self.next_check.masked_fill_(changed, 0)
