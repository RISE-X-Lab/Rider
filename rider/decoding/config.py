"""Position-level caching and probability-decline rollback settings."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RiderConfig:
    stable_steps: int = 3
    check_interval: int = 16
    generation_length: int = 256
    max_steps: int = 1024
    mask_token_id: int = 126336
    acceptance_floor: int = 2  # Saber n
    rollback_divisor: int = 2  # Saber mu
    threshold_rollback: bool = True
    rollback_threshold_start: float = 0.0
    rollback_threshold_end: float = 0.05
    rollback_switch_progress: float = 0.5

    def __post_init__(self):
        for name in (
            "stable_steps",
            "check_interval",
            "generation_length",
            "max_steps",
            "acceptance_floor",
            "rollback_divisor",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.acceptance_floor > self.generation_length:
            raise ValueError("acceptance_floor must not exceed generation_length")
        if type(self.mask_token_id) is not int or self.mask_token_id < 0:
            raise ValueError("mask_token_id must be a nonnegative integer")
        if type(self.threshold_rollback) is not bool:
            raise ValueError("threshold_rollback must be a bool")
        for name in ("rollback_threshold_start", "rollback_threshold_end", "rollback_switch_progress"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")


CasterConfig = RiderConfig
