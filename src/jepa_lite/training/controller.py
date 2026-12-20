"""Collapse-Aware Adaptive Controller (CAAC) for tiny-scale JEPA training.

Static JEPA recipes rely on EMA/stop-gradient heuristics and only *detect*
representation collapse after the fact.  CAAC closes the loop during
training: it monitors pooled context-embedding statistics (per-dimension
variance, effective-rank ratio, mean pairwise cosine) over a rolling
window, converts them into a bounded collapse-risk score with hysteresis,
and adapts the variance/covariance regularization weights and an EMA
momentum offset within configured bounds.  Every state transition and
adaptation is recorded as an intervention event so runs can be audited
afterwards (when did it fire, on what evidence, and what did it change?).

The controller is deliberately conservative: it never touches the
prediction loss, never exceeds its configured weight/offset bounds, and
can be disabled entirely (``controller.enabled: false``) for clean
ablation against the static recipe.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from jepa_lite.config import ControllerConfig
from jepa_lite.evaluation.representation import compute_embedding_stats


@dataclass
class ControllerState:
    """Current adaptation values produced by the controller."""

    variance_weight: float
    covariance_weight: float
    ema_offset: float
    risk: float = 0.0
    level: str = "normal"  # normal | watch | intervene


@dataclass
class Intervention:
    """One recorded controller event (state transition or adaptation)."""

    step: int
    kind: str
    level: str
    risk: float
    stats: dict[str, float]
    variance_weight: float
    covariance_weight: float
    ema_offset: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "level": self.level,
            "risk": self.risk,
            "stats": self.stats,
            "variance_weight": self.variance_weight,
            "covariance_weight": self.covariance_weight,
            "ema_offset": self.ema_offset,
        }


def collapse_risk(
    stats: dict[str, float],
    variance_floor: float,
    rank_ratio_floor: float,
    cosine_ceiling: float,
) -> float:
    """Map embedding statistics to a collapse-risk score in [0, 1].

    Each signal contributes a saturating term: risk grows as mean variance
    falls below ``variance_floor``, as effective-rank ratio falls below
    ``rank_ratio_floor``, and as mean pairwise cosine rises above
    ``cosine_ceiling``.  The score is the mean of the three terms, so a
    single degraded signal raises risk partially while joint degradation
    (the collapse signature) drives it toward 1.
    """
    var = max(float(stats.get("mean_variance", 0.0)), 0.0)
    rank_ratio = float(stats.get("effective_rank_ratio", 0.0))
    cosine = float(stats.get("mean_pairwise_cosine", 0.0))

    var_term = 1.0 - min(1.0, var / variance_floor) if variance_floor > 0 else 0.0
    rank_term = 1.0 - min(1.0, rank_ratio / rank_ratio_floor) if rank_ratio_floor > 0 else 0.0
    span = max(1.0 - cosine_ceiling, 1e-6)
    cos_term = min(1.0, max(0.0, (cosine - cosine_ceiling) / span))
    return float((var_term + rank_term + cos_term) / 3.0)


@dataclass
class CollapseAwareController:
    """Closed-loop adaptation of regularization weights and EMA offset.

    Feed pooled context embeddings via :meth:`observe` each micro-batch;
    call :meth:`maybe_update` after each optimizer step.  The returned
    :class:`ControllerState` carries the weights the trainer should apply
    to the loss and the offset to add to the scheduled EMA momentum
    (clamped by the trainer into [0, 1]).
    """

    config: ControllerConfig
    base_variance_weight: float = 0.0
    base_covariance_weight: float = 0.0
    _window: deque[torch.Tensor] = field(default_factory=lambda: deque(maxlen=4096))
    _window_size: int = 0
    state: ControllerState = field(init=False)
    interventions: list[Intervention] = field(default_factory=list)
    evaluations: int = 0

    def __post_init__(self) -> None:
        cfg = self.config
        self._window = deque(maxlen=max(1, cfg.window_batches))
        self.state = ControllerState(
            variance_weight=float(self.base_variance_weight),
            covariance_weight=float(self.base_covariance_weight),
            ema_offset=0.0,
        )

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def observe(self, pooled_embeddings: torch.Tensor) -> None:
        """Add pooled per-image context embeddings [B, D] to the window."""
        if not self.enabled:
            return
        emb = pooled_embeddings.detach().float().cpu()
        if emb.ndim != 2 or emb.shape[0] == 0:
            return
        if len(self._window) == self._window.maxlen:
            self._window_size -= int(self._window[0].shape[0])
        self._window.append(emb)
        self._window_size += int(emb.shape[0])
        # Cap total pooled vectors to bound SVD cost/memory.
        while self._window_size > self.config.max_window_samples and len(self._window) > 1:
            dropped = self._window.popleft()
            self._window_size -= int(dropped.shape[0])

    def _level_for_risk(self, risk: float, current: str) -> str:
        cfg = self.config
        # Hysteresis: entering a level needs risk >= enter threshold;
        # leaving it needs risk < exit threshold (strictly lower).
        if current == "intervene":
            if risk < cfg.watch_exit_risk:
                return "normal"
            if risk < cfg.intervene_exit_risk:
                return "watch"
            return "intervene"
        if current == "watch":
            if risk >= cfg.intervene_enter_risk:
                return "intervene"
            if risk < cfg.watch_exit_risk:
                return "normal"
            return "watch"
        if risk >= cfg.intervene_enter_risk:
            return "intervene"
        if risk >= cfg.watch_enter_risk:
            return "watch"
        return "normal"

    def _targets_for_level(self, level: str) -> tuple[float, float, float]:
        cfg = self.config
        if level == "intervene":
            return (
                min(
                    cfg.max_variance_weight,
                    max(self.base_variance_weight, cfg.intervene_variance_weight),
                ),
                min(
                    cfg.max_covariance_weight,
                    max(self.base_covariance_weight, cfg.intervene_covariance_weight),
                ),
                cfg.intervene_ema_offset,
            )
        if level == "watch":
            return (
                min(
                    cfg.max_variance_weight,
                    max(self.base_variance_weight, cfg.watch_variance_weight),
                ),
                min(
                    cfg.max_covariance_weight,
                    max(self.base_covariance_weight, cfg.watch_covariance_weight),
                ),
                cfg.watch_ema_offset,
            )
        return (float(self.base_variance_weight), float(self.base_covariance_weight), 0.0)

    def maybe_update(self, step: int) -> ControllerState:
        """Evaluate collapse risk (on schedule) and adapt bounded weights."""
        if not self.enabled:
            return self.state
        cfg = self.config
        if step < cfg.warmup_steps or step % cfg.eval_interval_steps != 0:
            return self.state
        if self._window_size < cfg.min_window_samples:
            return self.state

        matrix = torch.cat(list(self._window), dim=0)
        stats = compute_embedding_stats(matrix)
        risk = collapse_risk(
            stats,
            variance_floor=cfg.variance_floor,
            rank_ratio_floor=cfg.rank_ratio_floor,
            cosine_ceiling=cfg.cosine_ceiling,
        )
        self.evaluations += 1
        # Smooth risk to avoid reacting to a single noisy window.
        smoothed = cfg.risk_smoothing * self.state.risk + (1.0 - cfg.risk_smoothing) * risk
        level = self._level_for_risk(smoothed, self.state.level)
        var_w, cov_w, ema_off = self._targets_for_level(level)
        # Hard bounds, regardless of configuration arithmetic above.
        var_w = min(max(var_w, 0.0), cfg.max_variance_weight)
        cov_w = min(max(cov_w, 0.0), cfg.max_covariance_weight)
        ema_off = min(max(ema_off, -cfg.max_ema_offset), cfg.max_ema_offset)

        changed = (
            level != self.state.level
            or not math.isclose(var_w, self.state.variance_weight)
            or not math.isclose(cov_w, self.state.covariance_weight)
            or not math.isclose(ema_off, self.state.ema_offset)
        )
        self.state = ControllerState(
            variance_weight=var_w,
            covariance_weight=cov_w,
            ema_offset=ema_off,
            risk=float(smoothed),
            level=level,
        )
        if changed:
            self.interventions.append(
                Intervention(
                    step=int(step),
                    kind="adapt",
                    level=level,
                    risk=float(smoothed),
                    stats={k: float(v) for k, v in stats.items()},
                    variance_weight=var_w,
                    covariance_weight=cov_w,
                    ema_offset=ema_off,
                )
            )
        return self.state

    def summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "evaluations": self.evaluations,
            "interventions": len(self.interventions),
            "final_level": self.state.level,
            "final_risk": self.state.risk,
            "final_variance_weight": self.state.variance_weight,
            "final_covariance_weight": self.state.covariance_weight,
            "final_ema_offset": self.state.ema_offset,
        }

    def write_interventions(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for event in self.interventions:
                f.write(json.dumps(event.to_dict()) + "\n")
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "state": {
                "variance_weight": self.state.variance_weight,
                "covariance_weight": self.state.covariance_weight,
                "ema_offset": self.state.ema_offset,
                "risk": self.state.risk,
                "level": self.state.level,
            },
            "evaluations": self.evaluations,
            "interventions": [e.to_dict() for e in self.interventions],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        s = state.get("state", {})
        self.state = ControllerState(
            variance_weight=float(s.get("variance_weight", self.base_variance_weight)),
            covariance_weight=float(s.get("covariance_weight", self.base_covariance_weight)),
            ema_offset=float(s.get("ema_offset", 0.0)),
            risk=float(s.get("risk", 0.0)),
            level=str(s.get("level", "normal")),
        )
        self.evaluations = int(state.get("evaluations", 0))
        self.interventions = [
            Intervention(
                step=int(e["step"]),
                kind=str(e["kind"]),
                level=str(e["level"]),
                risk=float(e["risk"]),
                stats={k: float(v) for k, v in e.get("stats", {}).items()},
                variance_weight=float(e["variance_weight"]),
                covariance_weight=float(e["covariance_weight"]),
                ema_offset=float(e["ema_offset"]),
            )
            for e in state.get("interventions", [])
        ]
