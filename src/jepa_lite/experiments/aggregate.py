"""Aggregate multi-seed experiment results into JSON and CSV summaries."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path
from typing import Any


def aggregate_experiment_results(
    results: list[dict[str, Any]],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Group results by experiment base name and compute mean/std across seeds."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        groups.setdefault(str(row["name"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    metric_keys = [
        "best_val_loss",
        "final_train_loss",
        "val_cosine_similarity",
        "val_effective_rank",
        "image_effective_rank",
        "linear_test_accuracy",
        "knn_accuracy",
        "elapsed_seconds",
    ]
    for name, items in groups.items():
        completed = [x for x in items if x.get("status") == "completed"]
        agg: dict[str, Any] = {
            "name": name,
            "runs_total": len(items),
            "runs_completed": len(completed),
            "runs_failed": sum(1 for x in items if x.get("status") == "failed"),
        }
        for key in metric_keys:
            vals = [float(x[key]) for x in completed if x.get(key) is not None]
            if vals:
                agg[f"{key}_mean"] = round(statistics.mean(vals), 6)
                agg[f"{key}_std"] = round(statistics.pstdev(vals), 6) if len(vals) > 1 else 0.0
            else:
                agg[f"{key}_mean"] = None
                agg[f"{key}_std"] = None
        summary_rows.append(agg)

    payload = {"experiments": summary_rows, "raw_runs": results}
    with (out / "aggregate.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with (out / "aggregate.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    return payload
