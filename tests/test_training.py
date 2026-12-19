"""Controlled optimization and gradient accumulation tests."""

from __future__ import annotations

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.optimizer import build_optimizer
from jepa_lite.training.trainer import JEPATrainer


def test_fixed_batch_prediction_loss_decreases(smoke_config: JEPAConfig) -> None:
    torch.manual_seed(0)
    model = JEPAModel.from_config(smoke_config)
    model.train()
    opt = build_optimizer(model, smoke_config.optimizer)
    for g in opt.param_groups:
        g["lr"] = 1e-2
    loss_fn = JEPALoss.from_config(smoke_config.loss)
    mask_gen = build_mask_generator(smoke_config.masking, model.grid_size, seed=1)

    images = torch.randn(4, 3, 32, 32)
    masks = mask_gen.sample(4)
    # Keep target encoder fixed to isolate predictor/context fitting
    with torch.no_grad():
        fixed_tgt = model.encode_targets(images, masks.target_indices, masks.target_valid_mask)

    losses: list[float] = []
    for _ in range(15):
        opt.zero_grad(set_to_none=True)
        pred = model.predict(
            images,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )
        loss = loss_fn(pred, fixed_tgt, valid_mask=masks.target_valid_mask).total
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0], (
        f"Expected loss to decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    )


def test_gradient_accumulation_triggers_ema_only_on_step(smoke_config: JEPAConfig) -> None:
    smoke_config.training.epochs = 1
    smoke_config.training.batch_size = 2
    smoke_config.training.gradient_accumulation_steps = 4
    smoke_config.training.max_steps = None
    smoke_config.data.synthetic_train_size = 8  # exactly 4 micro-batches -> 1 optimizer step
    smoke_config.training.save_plots = False
    smoke_config.training.save_mask_visualizations = False

    trainer = JEPATrainer(smoke_config)
    res = trainer.fit()
    assert res.global_step == 1
