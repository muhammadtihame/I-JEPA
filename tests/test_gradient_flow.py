"""Gradient isolation and target-encoder freezing tests."""

from __future__ import annotations

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.optimizer import build_optimizer


def test_gradient_isolation_and_eval_mode(smoke_config: JEPAConfig) -> None:
    model = JEPAModel.from_config(smoke_config)
    model.train()

    # Target encoder must stay in eval() mode even after model.train()
    assert model.context_encoder.training is True
    assert model.predictor.training is True
    assert model.target_encoder.training is False

    # Target params must not be in optimizer
    opt = build_optimizer(model, smoke_config.optimizer)
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    for p in model.target_encoder.parameters():
        assert not p.requires_grad
        assert id(p) not in opt_param_ids

    mask_gen = build_mask_generator(smoke_config.masking, model.grid_size, seed=42)
    masks = mask_gen.sample(2)
    images = torch.randn(2, 3, 32, 32)
    out = model(
        images,
        masks.context_indices,
        masks.target_indices,
        masks.context_valid_mask,
        masks.target_valid_mask,
    )
    assert not out.target_embeddings.requires_grad
    assert out.predicted_embeddings.requires_grad

    ctx_before = {n: p.clone() for n, p in model.context_encoder.named_parameters()}
    pred_before = {n: p.clone() for n, p in model.predictor.named_parameters()}
    tgt_before = {n: p.clone() for n, p in model.target_encoder.named_parameters()}

    loss = JEPALoss.from_config(smoke_config.loss)(
        out.predicted_embeddings, out.target_embeddings, masks.target_valid_mask
    ).total
    loss.backward()

    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.context_encoder.parameters()
    )
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.predictor.parameters())
    assert all(p.grad is None for p in model.target_encoder.parameters())

    opt.step()
    assert any(
        not torch.equal(ctx_before[n], p) for n, p in model.context_encoder.named_parameters()
    )
    assert any(not torch.equal(pred_before[n], p) for n, p in model.predictor.named_parameters())
    assert all(torch.equal(tgt_before[n], p) for n, p in model.target_encoder.named_parameters())
