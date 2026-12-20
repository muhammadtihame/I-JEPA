"""Tests for the Collapse-Aware Adaptive Controller."""

from __future__ import annotations

import torch

from jepa_lite.config import ControllerConfig
from jepa_lite.training.controller import CollapseAwareController, collapse_risk


def _cfg(**kw: object) -> ControllerConfig:
    base: dict[str, object] = {
        "enabled": True,
        "warmup_steps": 0,
        "eval_interval_steps": 1,
        "min_window_samples": 32,
        "max_window_samples": 512,
        "risk_smoothing": 0.0,
    }
    base.update(kw)
    return ControllerConfig(**base)  # type: ignore[arg-type]


def test_collapse_risk_bounds() -> None:
    healthy = {"mean_variance": 1.0, "effective_rank_ratio": 0.9, "mean_pairwise_cosine": 0.0}
    collapsed = {"mean_variance": 0.0, "effective_rank_ratio": 0.0, "mean_pairwise_cosine": 1.0}
    assert collapse_risk(healthy, 0.01, 0.10, 0.80) == 0.0
    assert collapse_risk(collapsed, 0.01, 0.10, 0.80) == 1.0


def test_disabled_controller_never_adapts() -> None:
    ctl = CollapseAwareController(_cfg(enabled=False), base_variance_weight=0.1)
    ctl.observe(torch.zeros(64, 16))
    state = ctl.maybe_update(100)
    assert state.level == "normal"
    assert state.variance_weight == 0.1
    assert ctl.interventions == []


def test_collapsed_embeddings_trigger_intervention_within_bounds() -> None:
    cfg = _cfg(max_variance_weight=1.0, intervene_variance_weight=5.0)
    ctl = CollapseAwareController(cfg)
    # Constant embeddings: zero variance, rank ratio ~0, cosine 1.
    ctl.observe(torch.ones(128, 16))
    state = ctl.maybe_update(1)
    assert state.level == "intervene"
    assert state.variance_weight == 1.0  # clamped to max bound
    assert abs(state.ema_offset) <= cfg.max_ema_offset
    assert len(ctl.interventions) == 1
    assert ctl.interventions[0].level == "intervene"


def test_healthy_embeddings_stay_normal() -> None:
    ctl = CollapseAwareController(_cfg())
    gen = torch.Generator().manual_seed(0)
    ctl.observe(torch.randn(256, 32, generator=gen))
    state = ctl.maybe_update(1)
    assert state.level == "normal"
    assert state.variance_weight == 0.0
    assert ctl.interventions == []


def test_hysteresis_prevents_oscillation() -> None:
    ctl = CollapseAwareController(_cfg())
    # Force intervene, then feed borderline risk between exit and enter.
    ctl.observe(torch.ones(128, 16))
    assert ctl.maybe_update(1).level == "intervene"
    # Directly exercise the level machine around thresholds.
    assert ctl._level_for_risk(0.50, "intervene") == "intervene"  # > exit 0.45
    assert ctl._level_for_risk(0.40, "intervene") == "watch"
    assert ctl._level_for_risk(0.30, "watch") == "watch"  # > exit 0.25, < enter 0.35
    assert ctl._level_for_risk(0.20, "watch") == "normal"
    assert ctl._level_for_risk(0.30, "normal") == "normal"


def test_state_dict_roundtrip(tmp_path: object) -> None:
    ctl = CollapseAwareController(_cfg())
    ctl.observe(torch.ones(128, 16))
    ctl.maybe_update(1)
    restored = CollapseAwareController(_cfg())
    restored.load_state_dict(ctl.state_dict())
    assert restored.state.level == "intervene"
    assert len(restored.interventions) == 1
    assert restored.summary()["interventions"] == 1
