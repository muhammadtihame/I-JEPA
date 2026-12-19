"""Training and representation health curve plots built strictly from logged metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl_metrics(jsonl_path: str | Path) -> list[dict[str, Any]]:
    """Read metric rows from a JSONL file."""
    rows: list[dict[str, Any]] = []
    path = Path(jsonl_path)
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _plot_series(
    rows: list[dict[str, Any]],
    metric_key: str,
    title: str,
    ylabel: str,
    output_path: Path,
    color: str = "#1f77b4",
) -> Path | None:
    xs: list[float] = []
    ys: list[float] = []
    seen_steps: dict[float, int] = {}
    for row in rows:
        if metric_key in row and row[metric_key] is not None:
            # Skip epoch-level val summary rows when plotting step-level train metrics
            if metric_key.startswith("train_") and "val_loss" in row:
                continue
            x = float(row.get("step", row.get("epoch", len(xs))))
            val = float(row[metric_key])
            if x in seen_steps:
                ys[seen_steps[x]] = val
            else:
                seen_steps[x] = len(xs)
                xs.append(x)
                ys.append(val)
    if not xs:
        return None

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(xs, ys, marker="o", markersize=3, linewidth=1.8, color=color)
    ax.set_title(title)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_training_curves(jsonl_path: str | Path, output_dir: str | Path) -> list[Path]:
    """Generate plots for every available recorded metric without fabricating missing data."""
    rows = load_jsonl_metrics(jsonl_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return []

    specs = [
        ("train_loss", "Training Prediction Loss", "Loss", "training_loss.png", "#1f77b4"),
        ("val_loss", "Validation Prediction Loss", "Loss", "validation_loss.png", "#d62728"),
        ("learning_rate", "Learning Rate Schedule", "LR", "learning_rate.png", "#2ca02c"),
        ("ema_momentum", "EMA Momentum Schedule", "Momentum", "ema_momentum.png", "#9467bd"),
        (
            "val_cosine_similarity",
            "Validation Prediction Cosine Similarity",
            "Cosine Similarity",
            "prediction_cosine_similarity.png",
            "#ff7f0e",
        ),
        (
            "val_feature_variance",
            "Validation Image-Level Feature Variance",
            "Mean Variance",
            "feature_variance.png",
            "#17becf",
        ),
        (
            "val_effective_rank",
            "Validation Image-Level Effective Rank",
            "Effective Rank",
            "effective_rank.png",
            "#8c564b",
        ),
    ]
    created: list[Path] = []
    for key, title, ylabel, filename, color in specs:
        p = _plot_series(rows, key, title, ylabel, out_dir / filename, color=color)
        if p is not None:
            created.append(p)
    return created
