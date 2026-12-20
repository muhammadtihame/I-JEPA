"""Step-indexed learning-rate schedulers (cosine with linear warmup, constant)."""

from __future__ import annotations

import math
from typing import Any

from torch.optim import Optimizer


class LRScheduler:
    """Lightweight learning-rate scheduler indexed by actual optimizer updates."""

    def __init__(
        self,
        optimizer: Optimizer,
        name: str = "cosine",
        base_lr: float = 3e-4,
        min_lr: float = 1e-6,
        warmup_steps: int = 0,
        total_steps: int = 1,
    ) -> None:
        if name not in {"cosine", "constant"}:
            raise ValueError(f"Unsupported scheduler '{name}'. Use 'cosine' or 'constant'.")
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")

        self.optimizer = optimizer
        self.name = name
        self.base_lr = float(base_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self._last_lr = self.base_lr
        self.lr_scale = 1.0

    def get_lr(self, step: int) -> float:
        """Compute learning rate for 0-based optimizer step ``step``."""
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.lr_scale * self.base_lr * float(step + 1) / float(self.warmup_steps)
        if self.name == "constant":
            return self.lr_scale * self.base_lr
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(max(step - self.warmup_steps, 0), decay_steps) / float(decay_steps)
        return self.lr_scale * (
            self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * progress))
        )

    def step(self, step: int) -> float:
        """Set optimizer learning rates for the given step and return the applied LR."""
        lr = self.get_lr(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self._last_lr = lr
        return lr

    @property
    def last_lr(self) -> float:
        return self._last_lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_lr": self.base_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "last_lr": self._last_lr,
            "lr_scale": self.lr_scale,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.name = str(state["name"])
        self.base_lr = float(state["base_lr"])
        self.min_lr = float(state["min_lr"])
        self.warmup_steps = int(state["warmup_steps"])
        self.total_steps = int(state["total_steps"])
        self._last_lr = float(state["last_lr"])
        self.lr_scale = float(state.get("lr_scale", 1.0))
