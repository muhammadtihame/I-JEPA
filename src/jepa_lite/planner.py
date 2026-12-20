"""Hardware-budget autoconfiguration (``jepa-lite plan``).

Given a device, RAM budget, and optional time budget, recommend a
JEPA-Lite configuration (model preset, micro-batch, accumulation,
precision, predictor mode) with predicted epoch time and peak memory.
Predictions are transparent: static memory from parameter/optimizer
accounting plus a measured short benchmark when ``verify=True`` (the
prediction error against that measurement is reported, not hidden).
"""

from __future__ import annotations

from typing import Any

from jepa_lite.config import JEPAConfig
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.utils.benchmark import benchmark_model
from jepa_lite.utils.memory import summarize_model_stats

# Candidate presets as (name, model/predictor overrides).  Ordered small->large.
PRESETS: list[tuple[str, dict[str, Any]]] = [
    (
        "smoke",
        {
            "model": {"embed_dim": 64, "depth": 2, "num_heads": 4},
            "predictor": {"embed_dim": 32, "depth": 1, "num_heads": 4},
        },
    ),
    (
        "tiny",
        {
            "model": {"embed_dim": 128, "depth": 4, "num_heads": 4},
            "predictor": {"embed_dim": 64, "depth": 2, "num_heads": 4},
        },
    ),
    (
        "small",
        {
            "model": {"embed_dim": 256, "depth": 6, "num_heads": 8},
            "predictor": {"embed_dim": 128, "depth": 3, "num_heads": 4},
        },
    ),
]

# Rough activation allowance per sample (MB) at 32x32, scaled by tokens*dim.
# Deliberately conservative; the verify benchmark reports measured RSS.
_ACTIVATION_MB_PER_SAMPLE_TINY = 1.5


def _preset_config(base: JEPAConfig, overrides: dict[str, Any]) -> JEPAConfig:
    from jepa_lite.config import apply_overrides, config_from_dict

    flat: list[str] = []
    for section, values in overrides.items():
        for key, value in values.items():
            flat.append(f"{section}.{key}={value}")
    return config_from_dict(apply_overrides(base.to_dict(), flat))


def estimate_memory_mb(cfg: JEPAConfig, batch_size: int) -> dict[str, float]:
    """Static memory estimate: params + optimizer + activations + overhead."""
    model = JEPAModel.from_config(cfg)
    stats = summarize_model_stats(model)
    params_mb = float(stats["estimated_parameter_memory_mb"])
    optim_mb = float(stats["estimated_optimizer_state_memory_mb"])
    tokens = (cfg.data.image_size // cfg.model.patch_size) ** 2
    scale = (tokens / 64.0) * (cfg.model.embed_dim / 128.0) * (cfg.model.depth / 4.0)
    activations_mb = _ACTIVATION_MB_PER_SAMPLE_TINY * scale * batch_size
    # Interpreter + torch + dataset buffers allowance.
    overhead_mb = 600.0
    total = params_mb + optim_mb + activations_mb + overhead_mb
    return {
        "parameters_mb": round(params_mb, 2),
        "optimizer_mb": round(optim_mb, 2),
        "activations_mb_est": round(activations_mb, 2),
        "overhead_mb_allowance": overhead_mb,
        "total_mb_est": round(total, 2),
        "total_parameters": int(stats["total_parameters"]),
    }


def plan(
    base: JEPAConfig,
    ram_gb: float,
    device: str = "cpu",
    dataset_size: int = 45000,
    epochs: int = 20,
    time_budget_minutes: float | None = None,
    effective_batch: int = 32,
    verify: bool = False,
) -> dict[str, Any]:
    """Recommend the largest preset/micro-batch fitting the RAM budget.

    The effective batch is held fixed; micro-batch and accumulation are
    chosen so their product matches it.  Precision is fp32 on CPU/MPS
    (bf16 only suggested for CUDA), matching trainer support.
    """
    if ram_gb <= 0:
        raise ValueError("ram_gb must be positive")
    budget_mb = ram_gb * 1024.0
    # Keep 25% headroom for the OS/other processes on consumer machines.
    usable_mb = budget_mb * 0.75

    candidates: list[dict[str, Any]] = []
    for name, overrides in PRESETS:
        cfg = _preset_config(base, overrides)
        # Measured on consumer CPU: throughput does not improve beyond
        # micro-batch 8-16 (memory-bandwidth bound), so cap CPU/MPS there.
        micro_options = (32, 16, 8, 4, 2) if device == "cuda" else (16, 8, 4, 2)
        for micro in micro_options:
            if effective_batch % micro != 0:
                continue
            mem = estimate_memory_mb(cfg, micro)
            candidates.append(
                {
                    "preset": name,
                    "micro_batch": micro,
                    "accumulation_steps": effective_batch // micro,
                    "memory": mem,
                    "fits": mem["total_mb_est"] <= usable_mb,
                }
            )

    fitting = [c for c in candidates if c["fits"]]
    if not fitting:
        smallest = min(candidates, key=lambda c: c["memory"]["total_mb_est"])
        chosen = smallest
        fits = False
    else:
        # Largest preset, then largest micro-batch within it.
        order = {name: i for i, (name, _) in enumerate(PRESETS)}
        chosen = max(fitting, key=lambda c: (order[c["preset"]], c["micro_batch"]))
        fits = True

    precision = "bf16" if device == "cuda" else "fp32"
    sequential = chosen["micro_batch"] <= 8 or ram_gb <= 8
    result: dict[str, Any] = {
        "device": device,
        "ram_budget_gb": ram_gb,
        "usable_ram_mb_est": round(usable_mb, 1),
        "dataset_size": dataset_size,
        "epochs": epochs,
        "effective_batch": effective_batch,
        "recommendation": {
            "preset": chosen["preset"],
            "micro_batch": chosen["micro_batch"],
            "accumulation_steps": chosen["accumulation_steps"],
            "precision": precision,
            "sequential_predictor": sequential,
            "fits_ram_budget": fits,
            "memory": chosen["memory"],
        },
        "candidates": candidates,
        "notes": [
            "Memory is a static estimate with 25% RAM headroom; verify=true measures throughput/RSS.",
            "Apple Silicon 8 GB: use micro-batch <= 8 with sequential predictor (mac_8gb configs).",
        ],
    }

    if verify:
        overrides = dict(PRESETS)[chosen["preset"]]
        cfg = _preset_config(base, overrides)
        cfg.training.batch_size = int(chosen["micro_batch"])
        cfg.training.gradient_accumulation_steps = int(chosen["accumulation_steps"])
        bench = benchmark_model(cfg, device_override=device, warmup=1, iterations=5)
        img_s = float(bench["images_per_second"])
        epoch_s = dataset_size / img_s if img_s > 0 else float("inf")
        result["verification"] = {
            "measured_images_per_second": img_s,
            "measured_process_max_rss_mb": bench["memory"]["process_max_rss_mb"],
            "predicted_epoch_seconds": round(epoch_s, 1),
            "predicted_total_minutes": round(epoch_s * epochs / 60.0, 1),
            "memory_estimate_error_mb": round(
                float(bench["memory"]["process_max_rss_mb"]) - chosen["memory"]["total_mb_est"], 1
            ),
        }
        if time_budget_minutes is not None:
            result["verification"]["fits_time_budget"] = (
                epoch_s * epochs / 60.0 <= time_budget_minutes
            )
            result["verification"]["max_epochs_in_budget"] = (
                int((time_budget_minutes * 60.0) // epoch_s) if epoch_s > 0 else 0
            )
    elif time_budget_minutes is not None:
        result["notes"].append(
            "Time budget given without verify=true: epoch time not predicted from thin air; "
            "re-run with --verify for a measured throughput."
        )
    return result


def recommended_overrides(plan_result: dict[str, Any]) -> list[str]:
    """CLI --set overrides implementing a plan recommendation."""
    rec = plan_result["recommendation"]
    preset = dict(PRESETS)[rec["preset"]]
    flat: list[str] = []
    for section, values in preset.items():
        for key, value in values.items():
            flat.append(f"{section}.{key}={value}")
    flat += [
        f"training.batch_size={rec['micro_batch']}",
        f"training.gradient_accumulation_steps={rec['accumulation_steps']}",
        f"device.precision={rec['precision']}",
        f"predictor.sequential_blocks={str(rec['sequential_predictor']).lower()}",
    ]
    return flat
