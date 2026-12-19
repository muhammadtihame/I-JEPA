"""Exact mathematical and validation tests for EMA updates and schedules."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from jepa_lite.models.ema import EMAScheduler, copy_parameters_and_buffers, update_ema


def test_ema_exact_math() -> None:
    src = nn.Linear(4, 2, bias=False)
    tgt = nn.Linear(4, 2, bias=False)
    with torch.no_grad():
        src.weight.fill_(4.0)
        tgt.weight.fill_(2.0)

    update_ema(src, tgt, momentum=0.9)
    assert torch.allclose(tgt.weight, torch.full_like(tgt.weight, 2.2), atol=1e-6)

    # Momentum 1.0 leaves target unchanged
    with torch.no_grad():
        src.weight.fill_(10.0)
    update_ema(src, tgt, momentum=1.0)
    assert torch.allclose(tgt.weight, torch.full_like(tgt.weight, 2.2), atol=1e-6)

    # Momentum 0.0 copies source exactly
    update_ema(src, tgt, momentum=0.0)
    assert torch.allclose(tgt.weight, torch.full_like(tgt.weight, 10.0), atol=1e-6)


def test_ema_copy_and_mismatch_errors() -> None:
    src = nn.Linear(4, 2)
    tgt = nn.Linear(4, 2)
    copy_parameters_and_buffers(src, tgt)
    assert torch.equal(src.weight, tgt.weight)
    assert not tgt.weight.requires_grad

    bad_shape = nn.Linear(4, 3)
    with pytest.raises(ValueError, match="shape mismatch"):
        update_ema(src, bad_shape, momentum=0.9)

    bad_name = nn.Sequential(nn.Linear(4, 2))
    with pytest.raises(ValueError, match="name mismatch"):
        update_ema(src, bad_name, momentum=0.9)


def test_ema_scheduler_cosine_and_constant() -> None:
    sched = EMAScheduler(start=0.996, end=1.0, total_steps=11, schedule="cosine")
    assert sched.get_momentum(0) == pytest.approx(0.996)
    assert sched.get_momentum(5) == pytest.approx(0.998)
    assert sched.get_momentum(10) == pytest.approx(1.0)

    const = EMAScheduler(start=0.99, end=1.0, total_steps=11, schedule="constant")
    assert const.get_momentum(0) == pytest.approx(0.99)
    assert const.get_momentum(10) == pytest.approx(0.99)
