"""Lightweight scalar metric accumulator for training and validation."""

from __future__ import annotations

from collections import defaultdict


class AverageMeterGroup:
    """Track weighted running averages for a dictionary of scalar metrics."""

    def __init__(self) -> None:
        self._sums: dict[str, float] = defaultdict(float)
        self._counts: dict[str, float] = defaultdict(float)

    def update(self, values: dict[str, float], n: float = 1.0) -> None:
        for k, v in values.items():
            self._sums[k] += float(v) * n
            self._counts[k] += n

    def averages(self) -> dict[str, float]:
        return {k: self._sums[k] / self._counts[k] for k in self._sums if self._counts[k] > 0}
