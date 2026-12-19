"""Checkpoint saving, loading, export, and validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.models.ema import EMAScheduler
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.checkpoint import export_model_weights, load_checkpoint, save_checkpoint
from jepa_lite.training.optimizer import build_optimizer
from jepa_lite.training.scheduler import LRScheduler


def test_checkpoint_roundtrip_and_export(smoke_config: JEPAConfig, tmp_path: Path) -> None:
    model = JEPAModel.from_config(smoke_config)
    opt = build_optimizer(model, smoke_config.optimizer)
    lr_sched = LRScheduler(opt, total_steps=10)
    ema_sched = EMAScheduler(total_steps=10)
    mask_gen = build_mask_generator(smoke_config.masking, model.grid_size, seed=7)

    ckpt_path = tmp_path / "ckpt.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=lr_sched,
        ema_scheduler=ema_sched,
        epoch=1,
        global_step=5,
        best_val_loss=0.42,
        config=smoke_config,
        mask_generator=mask_gen,
    )

    reloaded = JEPAModel.from_config(smoke_config)
    ckpt = load_checkpoint(ckpt_path, model=reloaded, map_location="cpu")
    assert ckpt["epoch"] == 1
    assert ckpt["global_step"] == 5

    model.eval()
    reloaded.eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(model.encode(x), reloaded.encode(x), atol=1e-6)

    export_path = tmp_path / "model_only.pt"
    export_model_weights(export_path, model, smoke_config)
    from_export = JEPAModel.from_checkpoint(export_path, device="cpu")
    from_export.eval()
    with torch.no_grad():
        assert torch.allclose(model.encode(x), from_export.encode(x), atol=1e-6)


def test_incompatible_checkpoint_raises(smoke_config: JEPAConfig, tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.pt"
    torch.save({"format_version": 999}, bad_path)
    model = JEPAModel.from_config(smoke_config)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoint(bad_path, model=model)
