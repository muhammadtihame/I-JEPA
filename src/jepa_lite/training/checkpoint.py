"""Atomic checkpoint saving, validation, retention, resuming, and weight export."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.models.ema import EMAScheduler
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.scheduler import LRScheduler
from jepa_lite.utils.seed import capture_rng_state, restore_rng_state

CHECKPOINT_FORMAT_VERSION = 1


def _atomic_save(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    return path


def save_checkpoint(
    path: str | Path,
    model: JEPAModel,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    ema_scheduler: EMAScheduler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    config: JEPAConfig,
    scaler: torch.amp.GradScaler | None = None,
    mask_generator: Any = None,
    dataloader_generator: torch.Generator | None = None,
) -> Path:
    """Save a complete resumable training checkpoint atomically."""
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_type": "training",
        "context_encoder_state": model.context_encoder.state_dict(),
        "target_encoder_state": model.target_encoder.state_dict(),
        "predictor_state": model.predictor.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "ema_scheduler_state": ema_scheduler.state_dict(),
        "scaler_state": scaler.state_dict() if scaler is not None else None,
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_loss": float(best_val_loss),
        "config": config.to_dict(),
        "rng_state": capture_rng_state(),
        "mask_rng_state": mask_generator.state_dict() if mask_generator is not None else None,
        "dataloader_rng_state": (
            dataloader_generator.get_state().cpu() if dataloader_generator is not None else None
        ),
    }
    return _atomic_save(payload, Path(path))


def export_model_weights(
    path: str | Path,
    model: JEPAModel,
    config: JEPAConfig,
) -> Path:
    """Export a portable model-only checkpoint without optimizer or RNG state."""
    payload: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "checkpoint_type": "model_only",
        "context_encoder_state": model.context_encoder.state_dict(),
        "target_encoder_state": model.target_encoder.state_dict(),
        "predictor_state": model.predictor.state_dict(),
        "config": config.to_dict(),
    }
    return _atomic_save(payload, Path(path))


def load_checkpoint(
    path: str | Path,
    model: JEPAModel,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    ema_scheduler: EMAScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    mask_generator: Any = None,
    dataloader_generator: torch.Generator | None = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Load and validate a checkpoint, restoring model and optional training state."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Only load full training checkpoints with weights_only=False when explicitly trusted.
    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Invalid checkpoint object in {ckpt_path}: expected dict")

    version = ckpt.get("format_version")
    if version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Incompatible checkpoint format_version={version!r} "
            f"(expected {CHECKPOINT_FORMAT_VERSION}) in {ckpt_path}"
        )

    for key in ("context_encoder_state", "target_encoder_state", "predictor_state"):
        if key not in ckpt:
            raise ValueError(f"Checkpoint {ckpt_path} is missing required key '{key}'")

    model.context_encoder.load_state_dict(ckpt["context_encoder_state"], strict=True)
    model.target_encoder.load_state_dict(ckpt["target_encoder_state"], strict=True)
    model.predictor.load_state_dict(ckpt["predictor_state"], strict=True)
    for p in model.target_encoder.parameters():
        p.requires_grad_(False)
    model.target_encoder.eval()

    if optimizer is not None and ckpt.get("optimizer_state") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    if scheduler is not None and ckpt.get("scheduler_state") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state"])
    if ema_scheduler is not None and ckpt.get("ema_scheduler_state") is not None:
        ema_scheduler.load_state_dict(ckpt["ema_scheduler_state"])
    if scaler is not None and ckpt.get("scaler_state") is not None:
        scaler.load_state_dict(ckpt["scaler_state"])
    if mask_generator is not None and ckpt.get("mask_rng_state") is not None:
        mask_generator.load_state_dict(ckpt["mask_rng_state"])
    if dataloader_generator is not None and ckpt.get("dataloader_rng_state") is not None:
        dataloader_generator.set_state(ckpt["dataloader_rng_state"].cpu())
    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])

    return ckpt


def prune_old_checkpoints(checkpoint_dir: Path, keep_last_n: int) -> None:
    """Keep only the most recent ``keep_last_n`` periodic epoch checkpoints."""
    if keep_last_n <= 0 or not checkpoint_dir.exists():
        return
    epoch_ckpts = sorted(checkpoint_dir.glob("epoch_*.pt"))
    while len(epoch_ckpts) > keep_last_n:
        oldest = epoch_ckpts.pop(0)
        oldest.unlink(missing_ok=True)
