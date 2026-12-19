"""Collapse detection diagnostic tests."""

from __future__ import annotations

import torch

from jepa_lite.evaluation.representation import (
    compute_effective_rank,
    compute_embedding_stats,
    detect_collapse_warnings,
)


def test_collapse_stats_distinguish_constant_low_rank_and_diverse() -> None:
    constant = torch.ones(32, 16)
    low_rank = torch.randn(32, 1) @ torch.randn(1, 16)
    diverse = torch.randn(64, 16)

    c_stats = compute_embedding_stats(constant)
    l_stats = compute_embedding_stats(low_rank)
    d_stats = compute_embedding_stats(diverse)

    assert c_stats["mean_variance"] == 0.0
    assert c_stats["near_constant_frac"] == 1.0
    assert len(detect_collapse_warnings(c_stats)) >= 1

    assert compute_effective_rank(low_rank) < compute_effective_rank(diverse)
    assert d_stats["effective_rank_ratio"] > l_stats["effective_rank_ratio"]
    assert d_stats["mean_variance"] > c_stats["mean_variance"]
