"""Exponential Moving Average (EMA) target encoder updater and scheduler."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn


class EMAScheduler:
    """Compute EMA momentum m_t indexed by actual optimizer update count t."""

    def __init__(
        self,
        start: float = 0.996,
        end: float = 1.0,
        total_steps: int = 1,
        schedule: str = "cosine",
    ) -> None:
        if not (0.0 <= start <= 1.0) or not (0.0 <= end <= 1.0):
            raise ValueError(f"EMA momenta must be in [0, 1], got start={start}, end={end}")
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        if schedule not in {"cosine", "constant"}:
            raise ValueError(f"Unsupported EMA schedule '{schedule}'. Use 'cosine' or 'constant'.")
        self.start = float(start)
        self.end = float(end)
        self.total_steps = int(total_steps)
        self.schedule = schedule
        self._last_momentum = self.start

    def get_momentum(self, step: int) -> float:
        """Return momentum for 0-based optimizer step ``step``."""
        if self.schedule == "constant":
            val = self.start
        elif self.total_steps <= 1:
            val = self.end
        else:
            progress = min(max(step, 0), self.total_steps - 1) / float(self.total_steps - 1)
            # Standard cosine interpolation from start to end
            val = self.end - (self.end - self.start) * 0.5 * (1.0 + math.cos(math.pi * progress))
        self._last_momentum = float(val)
        return self._last_momentum

    @property
    def last_momentum(self) -> float:
        return self._last_momentum

    def state_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "total_steps": self.total_steps,
            "schedule": self.schedule,
            "last_momentum": self._last_momentum,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.start = float(state["start"])
        self.end = float(state["end"])
        self.total_steps = int(state["total_steps"])
        self.schedule = str(state["schedule"])
        self._last_momentum = float(state["last_momentum"])


def validate_matching_parameters(source: nn.Module, target: nn.Module) -> None:
    """Validate that source and target share identical parameter names and shapes."""
    src_params = dict(source.named_parameters())
    tgt_params = dict(target.named_parameters())

    if set(src_params.keys()) != set(tgt_params.keys()):
        missing = sorted(set(src_params.keys()) - set(tgt_params.keys()))
        extra = sorted(set(tgt_params.keys()) - set(src_params.keys()))
        raise ValueError(
            f"EMA parameter name mismatch: missing_in_target={missing}, extra_in_target={extra}"
        )

    for name in src_params:
        if src_params[name].shape != tgt_params[name].shape:
            raise ValueError(
                f"EMA parameter shape mismatch for '{name}': "
                f"source={tuple(src_params[name].shape)} vs target={tuple(tgt_params[name].shape)}"
            )


def copy_parameters_and_buffers(source: nn.Module, target: nn.Module) -> None:
    """Copy all parameters and buffers from source to target without gradients."""
    validate_matching_parameters(source, target)
    src_params = dict(source.named_parameters())
    tgt_params = dict(target.named_parameters())
    src_bufs = dict(source.named_buffers())
    tgt_bufs = dict(target.named_buffers())

    with torch.no_grad():
        for name, tgt_p in tgt_params.items():
            tgt_p.data.copy_(src_params[name].data)
            tgt_p.requires_grad_(False)
        for name, tgt_b in tgt_bufs.items():
            if name in src_bufs and tgt_b.shape == src_bufs[name].shape:
                tgt_b.data.copy_(src_bufs[name].data)


@torch.no_grad()
def update_ema(
    source: nn.Module,
    target: nn.Module,
    momentum: float,
    copy_buffers: bool = True,
) -> None:
    """Perform safe in-place EMA update: phi = m * phi + (1 - m) * theta.

    Buffers (such as fixed 2D sincos positional embeddings) are copied directly
    when ``copy_buffers=True`` rather than exponentially averaged.
    """
    if not (0.0 <= momentum <= 1.0):
        raise ValueError(f"EMA momentum must be in [0, 1], got {momentum}")
    validate_matching_parameters(source, target)

    src_params = dict(source.named_parameters())
    tgt_params = dict(target.named_parameters())

    for name, tgt_p in tgt_params.items():
        src_p = src_params[name].data.to(device=tgt_p.device, dtype=tgt_p.dtype)
        tgt_p.data.mul_(momentum).add_(src_p, alpha=1.0 - momentum)

    if copy_buffers:
        src_bufs = dict(source.named_buffers())
        tgt_bufs = dict(target.named_buffers())
        for name, tgt_b in tgt_bufs.items():
            if name in src_bufs and tgt_b.shape == src_bufs[name].shape:
                tgt_b.data.copy_(src_bufs[name].data.to(device=tgt_b.device, dtype=tgt_b.dtype))
