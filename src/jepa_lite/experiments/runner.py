"""Reproducible multi-config, multi-seed experiment suite runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from jepa_lite.config import load_config
from jepa_lite.evaluation.baselines import evaluate_random_baseline
from jepa_lite.evaluation.knn import evaluate_knn
from jepa_lite.evaluation.linear_probe import evaluate_linear_probe
from jepa_lite.evaluation.representation import analyze_model_representations
from jepa_lite.experiments.aggregate import aggregate_experiment_results
from jepa_lite.training.trainer import JEPATrainer
from jepa_lite.utils.logger import get_logger


def run_experiment_suite(
    suite_path: str | Path,
    force: bool = False,
    device_override: str | None = None,
) -> dict[str, Any]:
    """Execute a YAML suite of JEPA experiments and aggregate metrics."""
    suite_file = Path(suite_path).resolve()
    with suite_file.open("r", encoding="utf-8") as f:
        suite = yaml.safe_load(f) or {}

    logger = get_logger("jepa_lite.experiments")
    suite_name = suite.get("name", suite_file.stem)
    output_root = Path(suite.get("output_dir", f"runs/{suite_name}"))
    output_root.mkdir(parents=True, exist_ok=True)
    seeds: list[int] = [int(s) for s in suite.get("seeds", [42])]
    run_eval: bool = bool(suite.get("evaluate", False))
    experiments: list[dict[str, Any]] = suite.get("experiments", [])

    raw_results: list[dict[str, Any]] = []
    for exp in experiments:
        exp_name = str(exp["name"])
        cfg_path = (suite_file.parent / exp["config"]).resolve()
        if not cfg_path.exists():
            cfg_path = Path(exp["config"]).resolve()
        overrides: list[str] = list(exp.get("overrides", []))
        is_random_only = bool(exp.get("random_baseline", False))

        for seed in seeds:
            run_name = f"{exp_name}-seed{seed}"
            run_dir = output_root / run_name
            summary_path = run_dir / "summary.json"
            if summary_path.exists() and not force:
                logger.info(
                    "Skipping completed experiment '%s' (use force=True to rerun).", run_name
                )
                with summary_path.open("r", encoding="utf-8") as f:
                    existing = json.load(f)
                raw_results.append(existing)
                continue

            exp_overrides = [
                *overrides,
                f"project.seed={seed}",
                f"project.experiment_name={run_name}",
            ]
            if device_override:
                exp_overrides.append(f"device.accelerator={device_override}")

            try:
                cfg = load_config(cfg_path, overrides=exp_overrides)
                if is_random_only:
                    trainer = JEPATrainer(cfg, output_dir=run_dir)
                    num_cls = trainer.splits.num_classes or 0
                    row: dict[str, Any] = {
                        "name": exp_name,
                        "run_name": run_name,
                        "seed": seed,
                        "status": "completed",
                        "best_val_loss": None,
                        "final_train_loss": None,
                        "val_cosine_similarity": None,
                        "val_effective_rank": None,
                        "elapsed_seconds": 0.0,
                    }
                    if num_cls > 0 and trainer.loaders.train_eval is not None:
                        base_eval = evaluate_random_baseline(
                            cfg,
                            trainer.loaders.train_eval,
                            trainer.loaders.val,
                            trainer.loaders.test,
                            num_cls,
                            trainer.device,
                            seed=seed,
                        )
                        row["linear_test_accuracy"] = base_eval.get("linear_probe", {}).get(
                            "test_accuracy"
                        )
                        row["knn_accuracy"] = base_eval.get("knn", {}).get("accuracy")
                    if suite.get("diagnostic_samples"):
                        diag = analyze_model_representations(
                            trainer.model,
                            trainer.loaders.val,
                            trainer.device,
                            max_samples=int(suite["diagnostic_samples"]),
                            encoder_source=cfg.evaluation.encoder_source,
                            pool=cfg.model.pool,
                            include_tokens=False,
                        )
                        row["diagnostic_num_samples"] = diag.get("num_samples")
                        row["image_effective_rank"] = diag["stats"].get("image_effective_rank")
                    run_dir.mkdir(parents=True, exist_ok=True)
                    with summary_path.open("w", encoding="utf-8") as f:
                        json.dump(row, f, indent=2)
                    raw_results.append(row)
                    continue

                trainer = JEPATrainer(cfg, output_dir=run_dir)
                result = trainer.fit()
                val_m = result.summary.get("final_val_metrics", {})
                tr_m = result.summary.get("final_train_metrics", {})
                row = {
                    "name": exp_name,
                    "run_name": run_name,
                    "seed": seed,
                    "status": "completed",
                    "best_val_loss": result.summary.get("best_val_loss"),
                    "final_train_loss": tr_m.get("train_loss"),
                    "val_cosine_similarity": val_m.get("val_cosine_similarity"),
                    "val_effective_rank": val_m.get("val_effective_rank"),
                    "elapsed_seconds": result.summary.get("elapsed_seconds"),
                    "linear_test_accuracy": None,
                    "knn_accuracy": None,
                }
                if suite.get("diagnostic_samples"):
                    diag = analyze_model_representations(
                        trainer.model,
                        trainer.loaders.val,
                        trainer.device,
                        max_samples=int(suite["diagnostic_samples"]),
                        encoder_source=cfg.evaluation.encoder_source,
                        pool=cfg.model.pool,
                        include_tokens=False,
                    )
                    row["diagnostic_num_samples"] = diag.get("num_samples")
                    row["image_effective_rank"] = diag["stats"].get("image_effective_rank")
                if (
                    run_eval
                    and trainer.splits.num_classes
                    and trainer.loaders.train_eval is not None
                ):
                    lin = evaluate_linear_probe(
                        trainer.model,
                        trainer.loaders.train_eval,
                        trainer.loaders.val,
                        trainer.loaders.test,
                        trainer.splits.num_classes,
                        trainer.device,
                        encoder_source=cfg.evaluation.encoder_source,
                        pool=cfg.model.pool,
                        epochs=cfg.evaluation.linear_epochs,
                        batch_size=cfg.evaluation.linear_batch_size,
                        seed=seed,
                    )
                    knn = evaluate_knn(
                        trainer.model,
                        trainer.loaders.train_eval,
                        trainer.loaders.test,
                        trainer.device,
                        k=cfg.evaluation.knn_k,
                        temperature=cfg.evaluation.knn_temperature,
                        encoder_source=cfg.evaluation.encoder_source,
                        pool=cfg.model.pool,
                    )
                    row["linear_test_accuracy"] = lin.test_accuracy
                    row["knn_accuracy"] = knn.accuracy

                with summary_path.open("w", encoding="utf-8") as f:
                    json.dump(row, f, indent=2)
                raw_results.append(row)
            except Exception as exc:
                logger.error("Experiment '%s' failed: %s", run_name, exc)
                raw_results.append(
                    {
                        "name": exp_name,
                        "run_name": run_name,
                        "seed": seed,
                        "status": "failed",
                        "error": str(exc),
                    }
                )

    return aggregate_experiment_results(raw_results, output_root)
