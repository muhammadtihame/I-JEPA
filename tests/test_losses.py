"""Loss function correctness, masking, and stop-gradient tests."""

from __future__ import annotations

import pytest
import torch

from jepa_lite.training.losses import JEPALoss


@pytest.mark.parametrize("loss_name", ["smooth_l1", "cosine", "mse"])
def test_identical_inputs_yield_zero_loss(loss_name: str) -> None:
    x = torch.randn(2, 3, 4, 16)
    loss_fn = JEPALoss(name=loss_name)
    out = loss_fn(x, x)
    assert out.total.item() == pytest.approx(0.0, abs=1e-5)


def test_padding_contributes_zero_loss() -> None:
    pred = torch.randn(1, 2, 4, 8)
    tgt = pred.clone()
    # Corrupt padded positions wildly
    pred[0, :, 3, :] = 1000.0
    tgt[0, :, 3, :] = -1000.0
    valid = torch.tensor([[[True, True, True, False], [True, True, True, False]]])
    out = JEPALoss(name="smooth_l1")(pred, tgt, valid_mask=valid)
    assert out.total.item() == pytest.approx(0.0, abs=1e-5)


def test_loss_gradients_flow_only_to_predictions() -> None:
    pred = torch.randn(2, 2, 4, 8, requires_grad=True)
    tgt = torch.randn(2, 2, 4, 8, requires_grad=True)
    out = JEPALoss(name="smooth_l1", variance_weight=0.1, covariance_weight=0.05)(pred, tgt)
    assert torch.isfinite(out.total)
    out.total.backward()
    assert pred.grad is not None and pred.grad.abs().sum().item() > 0
    assert tgt.grad is None
