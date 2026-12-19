"""Parameter count, static memory estimation, and runtime memory helpers."""

from __future__ import annotations

import contextlib
import resource
import sys
from typing import Any

import torch
import torch.nn as nn


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Count total, trainable, and frozen parameters of a module."""
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


def estimate_parameter_memory_mb(module: nn.Module) -> float:
    """Compute static memory occupied by parameters and buffers in MiB."""
    param_bytes = sum(p.numel() * p.element_size() for p in module.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in module.buffers())
    return (param_bytes + buf_bytes) / (1024**2)


def estimate_adamw_state_memory_mb(module: nn.Module) -> float:
    """Estimate AdamW state memory (m, v in FP32) for trainable params in MiB."""
    trainable_numel = sum(p.numel() for p in module.parameters() if p.requires_grad)
    # Two FP32 moment buffers (4 bytes each)
    return (trainable_numel * 8) / (1024**2)


def reset_peak_memory(device: torch.device) -> None:
    """Reset accelerator peak memory counters when supported."""
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def measure_memory_mb(device: torch.device) -> dict[str, float | None]:
    """Measure process RSS and accelerator memory where supported."""
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes
    rss_mb = rss_raw / (1024**2) if sys.platform == "darwin" else rss_raw / 1024.0
    result: dict[str, float | None] = {
        "process_max_rss_mb": round(float(rss_mb), 2),
        "accelerator_allocated_mb": None,
        "accelerator_peak_mb": None,
    }
    if device.type == "cuda" and torch.cuda.is_available():
        result["accelerator_allocated_mb"] = round(
            torch.cuda.memory_allocated(device) / (1024**2), 2
        )
        result["accelerator_peak_mb"] = round(
            torch.cuda.max_memory_allocated(device) / (1024**2), 2
        )
    elif (
        device.type == "mps"
        and hasattr(torch, "mps")
        and hasattr(torch.mps, "current_allocated_memory")
    ):
        with contextlib.suppress(Exception):
            result["accelerator_allocated_mb"] = round(
                torch.mps.current_allocated_memory() / (1024**2), 2
            )
    return result


def summarize_model_stats(model: Any) -> dict[str, Any]:
    """Build a structured inspection report from an instantiated JEPAModel."""
    all_params = count_parameters(model)
    ctx_params = count_parameters(model.context_encoder)
    tgt_params = count_parameters(model.target_encoder)
    pred_params = count_parameters(model.predictor)

    param_mb = estimate_parameter_memory_mb(model)
    opt_mb = estimate_adamw_state_memory_mb(model)
    grid_h, grid_w = model.context_encoder.grid_size
    num_patches = grid_h * grid_w

    return {
        "total_parameters": all_params["total"],
        "trainable_parameters": all_params["trainable"],
        "frozen_parameters": all_params["frozen"],
        "context_encoder_parameters": ctx_params["total"],
        "target_encoder_parameters": tgt_params["total"],
        "predictor_parameters": pred_params["total"],
        "image_size": model.image_size,
        "patch_size": model.patch_size,
        "grid_size": [grid_h, grid_w],
        "num_patches": num_patches,
        "encoder_embed_dim": model.context_encoder.embed_dim,
        "predictor_embed_dim": model.predictor.predictor_embed_dim,
        "estimated_parameter_memory_mb": round(param_mb, 3),
        "estimated_optimizer_state_memory_mb": round(opt_mb, 3),
    }
