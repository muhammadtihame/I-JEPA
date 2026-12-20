"""Atomic checkpoint saving, validation, retention, resuming, and weight export."""

from __future__ import annotations

import hashlib
import json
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
    controller: Any = None,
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
        "controller_state": controller.state_dict() if controller is not None else None,
        "config_sha256": config_hash(config),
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


# --- v0.2: integrity manifest + safe model-only export ---------------------


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file, read in bounded chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config: JEPAConfig | dict[str, Any]) -> str:
    """Canonical SHA-256 of a config (stable key order, compact separators)."""
    data = config.to_dict() if isinstance(config, JEPAConfig) else config
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_manifest(
    artifact_path: str | Path,
    config: JEPAConfig | dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``<artifact>.manifest.json`` binding file hash + config hash."""
    artifact = Path(artifact_path)
    manifest: dict[str, Any] = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "artifact": artifact.name,
        "artifact_sha256": sha256_file(artifact),
        "artifact_bytes": artifact.stat().st_size,
        "config_sha256": config_hash(config),
    }
    if extra:
        manifest.update(extra)
    out = artifact.with_suffix(artifact.suffix + ".manifest.json")
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def verify_manifest(artifact_path: str | Path) -> dict[str, Any]:
    """Verify an artifact against its sidecar manifest; raise on mismatch."""
    artifact = Path(artifact_path)
    manifest_path = artifact.with_suffix(artifact.suffix + ".manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = sha256_file(artifact)
    if actual != manifest.get("artifact_sha256"):
        raise ValueError(
            f"SHA-256 mismatch for {artifact}: manifest={manifest.get('artifact_sha256')} "
            f"actual={actual}"
        )
    if artifact.stat().st_size != manifest.get("artifact_bytes"):
        raise ValueError(f"Size mismatch for {artifact} vs manifest")
    return manifest


def export_safe_model(
    output_dir: str | Path,
    model: JEPAModel,
    config: JEPAConfig,
) -> dict[str, Any]:
    """Export model-only weights with an integrity manifest.

    Uses safetensors (no pickle execution on load) when the optional
    ``safetensors`` package is installed; otherwise falls back to the
    torch model-only export and records ``format: torch`` in the manifest
    so consumers know the trust requirement.  Config is written as JSON
    alongside, never pickled into the weights file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.json"
    config_path.write_text(
        json.dumps(config.to_dict(), indent=2, default=str) + "\n", encoding="utf-8"
    )
    state: dict[str, torch.Tensor] = {}
    for prefix, module in (
        ("context_encoder", model.context_encoder),
        ("target_encoder", model.target_encoder),
        ("predictor", model.predictor),
    ):
        for key, value in module.state_dict().items():
            state[f"{prefix}.{key}"] = value.detach().cpu()
    try:
        from safetensors.torch import save_file

        weights_path = out_dir / "model.safetensors"
        save_file(state, str(weights_path), metadata={"format": "pt"})
        fmt = "safetensors"
    except ImportError:
        weights_path = out_dir / "model_only.pt"
        _atomic_save(
            {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "checkpoint_type": "model_only",
                "context_encoder_state": model.context_encoder.state_dict(),
                "target_encoder_state": model.target_encoder.state_dict(),
                "predictor_state": model.predictor.state_dict(),
                "config": config.to_dict(),
            },
            weights_path,
        )
        fmt = "torch"
    manifest_path = write_manifest(
        weights_path,
        config,
        extra={"export_format": fmt, "config_file": config_path.name},
    )
    return {
        "weights": str(weights_path),
        "format": fmt,
        "config": str(config_path),
        "manifest": str(manifest_path),
        "weights_sha256": sha256_file(weights_path),
        "config_sha256": config_hash(config),
    }
