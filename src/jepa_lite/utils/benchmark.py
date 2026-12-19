"""Latency, throughput, and memory benchmarking for JEPA models."""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.optimizer import build_optimizer
from jepa_lite.utils.device import autocast_context, select_device, synchronize_device
from jepa_lite.utils.environment import collect_environment_info
from jepa_lite.utils.memory import measure_memory_mb, reset_peak_memory, summarize_model_stats


def _summarize_times(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean_ms": 0.0, "median_ms": 0.0, "std_ms": 0.0}
    return {
        "mean_ms": round(statistics.mean(values) * 1000.0, 3),
        "median_ms": round(statistics.median(values) * 1000.0, 3),
        "std_ms": round(statistics.pstdev(values) * 1000.0, 3),
    }


def benchmark_model(
    config: JEPAConfig,
    device_override: str | None = None,
    warmup: int = 3,
    iterations: int = 10,
) -> dict[str, Any]:
    """Measure synchronized forward, backward, and optimizer-step timings."""
    dev_str = device_override or config.device.accelerator
    device = select_device(dev_str)
    model = JEPAModel.from_config(config).to(device)
    model.train()
    loss_fn = JEPALoss.from_config(config.loss, config.regularization)
    optimizer = build_optimizer(model, config.optimizer)
    mask_gen = build_mask_generator(config.masking, model.grid_size, seed=config.project.seed)

    b = config.training.batch_size
    images = torch.randn(
        b, config.data.channels, config.data.image_size, config.data.image_size, device=device
    )
    masks = mask_gen.sample(b, seed=config.project.seed, device=device)

    # Warmup iterations
    for _ in range(max(0, warmup)):
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, config.device.precision):
            out = model(
                images,
                masks.context_indices,
                masks.target_indices,
                masks.context_valid_mask,
                masks.target_valid_mask,
            )
            loss = loss_fn(
                out.predicted_embeddings, out.target_embeddings, masks.target_valid_mask
            ).total
        loss.backward()
        optimizer.step()
    synchronize_device(device)

    reset_peak_memory(device)
    fwd_times: list[float] = []
    bwd_times: list[float] = []
    opt_times: list[float] = []
    step_times: list[float] = []

    for _ in range(max(1, iterations)):
        optimizer.zero_grad(set_to_none=True)
        synchronize_device(device)
        t0 = time.perf_counter()
        with autocast_context(device, config.device.precision):
            out = model(
                images,
                masks.context_indices,
                masks.target_indices,
                masks.context_valid_mask,
                masks.target_valid_mask,
            )
            loss = loss_fn(
                out.predicted_embeddings, out.target_embeddings, masks.target_valid_mask
            ).total
        synchronize_device(device)
        t1 = time.perf_counter()
        loss.backward()
        synchronize_device(device)
        t2 = time.perf_counter()
        optimizer.step()
        synchronize_device(device)
        t3 = time.perf_counter()

        fwd_times.append(t1 - t0)
        bwd_times.append(t2 - t1)
        opt_times.append(t3 - t2)
        step_times.append(t3 - t0)

    mean_step_s = statistics.mean(step_times)
    images_per_sec = b / max(mean_step_s, 1e-9)

    return {
        "device": str(device),
        "precision": config.device.precision,
        "batch_size": b,
        "warmup": warmup,
        "iterations": iterations,
        "forward": _summarize_times(fwd_times),
        "backward": _summarize_times(bwd_times),
        "optimizer_step": _summarize_times(opt_times),
        "total_step": _summarize_times(step_times),
        "images_per_second": round(images_per_sec, 2),
        "model_stats": summarize_model_stats(model),
        "memory": measure_memory_mb(device),
        "environment": collect_environment_info(dev_str),
    }
