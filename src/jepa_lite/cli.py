"""Installable command-line interface for JEPA-Lite."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from jepa_lite.audit import run_audit
from jepa_lite.config import JEPAConfig, config_from_dict, load_config
from jepa_lite.data.dataloader import build_dataloaders
from jepa_lite.data.datasets import build_datasets
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.evaluation.baselines import evaluate_random_baseline
from jepa_lite.evaluation.feature_extraction import extract_features
from jepa_lite.evaluation.knn import evaluate_knn
from jepa_lite.evaluation.linear_probe import evaluate_linear_probe
from jepa_lite.evaluation.representation import CollapseThresholds, analyze_model_representations
from jepa_lite.experiments.runner import run_experiment_suite
from jepa_lite.inference.extract import extract_path_embeddings
from jepa_lite.inference.predict import predict_image_latents
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.planner import plan as build_plan
from jepa_lite.planner import recommended_overrides
from jepa_lite.training.checkpoint import export_safe_model
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.trainer import JEPATrainer
from jepa_lite.utils.benchmark import benchmark_model
from jepa_lite.utils.device import select_device
from jepa_lite.utils.environment import collect_environment_info
from jepa_lite.utils.memory import summarize_model_stats
from jepa_lite.utils.seed import set_seed
from jepa_lite.visualization.embeddings import plot_confusion_matrix, plot_embeddings_pca
from jepa_lite.visualization.masks import save_mask_visualization
from jepa_lite.visualization.predictions import plot_latent_prediction_comparison


def _default_smoke_config(device: str = "cpu", output_dir: str = "runs") -> JEPAConfig:
    """Return a built-in smoke config so ``jepa-lite smoke`` works outside the repo."""
    return config_from_dict(
        {
            "project": {
                "name": "jepa-lite",
                "experiment_name": "smoke-offline",
                "seed": 42,
                "output_dir": output_dir,
                "deterministic": True,
            },
            "device": {"accelerator": device, "precision": "fp32"},
            "data": {
                "dataset": "synthetic",
                "download": False,
                "image_size": 32,
                "channels": 3,
                "num_workers": 0,
                "synthetic_train_size": 16,
                "synthetic_val_size": 8,
                "synthetic_test_size": 12,
                "synthetic_num_classes": 4,
            },
            "model": {
                "patch_size": 4,
                "embed_dim": 64,
                "depth": 2,
                "num_heads": 4,
            },
            "predictor": {
                "embed_dim": 32,
                "depth": 1,
                "num_heads": 4,
                "sequential_blocks": True,
            },
            "masking": {
                "strategy": "multiblock",
                "num_target_blocks": 2,
                "target_scale": [0.15, 0.20],
                "min_context_tokens": 8,
                "min_target_tokens": 4,
            },
            "training": {
                "epochs": 2,
                "batch_size": 2,
                "gradient_accumulation_steps": 1,
                "max_steps": 5,
                "log_interval": 1,
                "checkpoint_interval": 1,
            },
            "scheduler": {"warmup_epochs": 0.0},
            "evaluation": {
                "knn_k": 3,
                "collapse_num_samples": 8,
                "linear_epochs": 3,
                "linear_batch_size": 8,
                "feature_batch_size": 8,
            },
        }
    )


def _cmd_doctor(args: argparse.Namespace) -> int:
    info = collect_environment_info(args.device)
    device = select_device(args.device)
    cfg = _default_smoke_config(device=str(device))
    model = JEPAModel.from_config(cfg).to(device)
    mask_gen = build_mask_generator(cfg.masking, model.grid_size, seed=42)
    x = torch.randn(2, cfg.data.channels, cfg.data.image_size, cfg.data.image_size, device=device)
    masks = mask_gen.sample(2, device=device)

    fwd_ok = False
    bwd_ok = False
    error_msg: str | None = None
    try:
        out = model(
            x,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )
        fwd_ok = True
        loss = JEPALoss.from_config(cfg.loss)(
            out.predicted_embeddings, out.target_embeddings, masks.target_valid_mask
        ).total
        loss.backward()
        bwd_ok = True
    except Exception as exc:
        error_msg = str(exc)

    report = {
        **info,
        "forward_pass_compatible": fwd_ok,
        "backward_pass_compatible": bwd_ok,
        "error": error_msg,
    }
    print(json.dumps(report, indent=2))
    return 0 if (fwd_ok and bwd_ok) else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, overrides=args.set)
    model = JEPAModel.from_config(cfg)
    mask_gen = build_mask_generator(cfg.masking, model.grid_size, seed=cfg.project.seed)
    sample_mask = mask_gen.sample(1)
    stats = summarize_model_stats(model)
    stats["sample_context_sequence_length"] = int(sample_mask.context_valid_mask.sum().item())
    stats["sample_target_sequence_lengths"] = [
        int(sample_mask.target_valid_mask[0, k].sum().item())
        for k in range(sample_mask.target_valid_mask.shape[1])
    ]
    stats["note"] = (
        "Memory values are static estimates; use 'jepa-lite benchmark' for runtime measurements."
    )
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_smoke(args: argparse.Namespace) -> int:
    cfg = _default_smoke_config(device=args.device, output_dir=args.output_dir)
    if args.config:
        overrides = list(args.set or [])
        overrides.append(f"device.accelerator={args.device}")
        cfg = load_config(args.config, overrides=overrides)
    trainer = JEPATrainer(cfg)
    res = trainer.fit()
    print(
        json.dumps(
            {
                "status": "PASS",
                "output_dir": str(res.output_dir),
                "completed_epochs": res.completed_epochs,
                "global_step": res.global_step,
                "best_val_loss": None if res.best_val_loss == float("inf") else res.best_val_loss,
                "latest_checkpoint": str(res.latest_checkpoint),
                "note": "Offline smoke test uses synthetic data to verify mechanics only.",
            },
            indent=2,
        )
    )
    return 0


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    from jepa_lite.config import DataConfig

    data_cfg = DataConfig(dataset=args.dataset, root=args.root, download=True)
    splits = build_datasets(data_cfg, seed=args.seed)
    print(json.dumps(splits.split_info, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    overrides = list(args.set or [])
    if args.device:
        overrides.append(f"device.accelerator={args.device}")
    cfg = load_config(args.config, overrides=overrides)
    trainer = JEPATrainer(cfg)
    if args.resume:
        trainer.resume_from(args.resume)
    res = trainer.fit()
    print(
        json.dumps(
            {
                "output_dir": str(res.output_dir),
                "completed_epochs": res.completed_epochs,
                "global_step": res.global_step,
                "best_val_loss": None if res.best_val_loss == float("inf") else res.best_val_loss,
                "best_checkpoint": str(res.best_checkpoint),
                "latest_checkpoint": str(res.latest_checkpoint),
            },
            indent=2,
        )
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"]) if isinstance(ckpt["config"], dict) else ckpt["config"]
    if args.set:
        from jepa_lite.config import apply_overrides

        cfg = config_from_dict(apply_overrides(cfg.to_dict(), args.set))

    device = select_device(args.device or cfg.device.accelerator)
    set_seed(cfg.project.seed, deterministic=cfg.project.deterministic)
    model = JEPAModel.from_checkpoint(ckpt_path, device=device)
    model.eval()

    splits = build_datasets(cfg.data, seed=cfg.project.seed)
    loaders = build_dataloaders(
        splits,
        cfg.data,
        batch_size=cfg.evaluation.feature_batch_size,
        device=device,
        seed=cfg.project.seed,
        eval_batch_size=cfg.evaluation.feature_batch_size,
    )
    train_eval_loader = loaders.train_eval or loaders.train
    encoder_src = args.encoder or cfg.evaluation.encoder_source

    run_dir = Path(args.output_dir) if args.output_dir else ckpt_path.parent.parent / "evaluation"
    run_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "dataset": cfg.data.dataset,
        "split_info": splits.split_info,
        "encoder_source": encoder_src,
        "device": str(device),
    }

    method = args.method
    if method in ("all", "diagnostics"):
        diag = analyze_model_representations(
            model,
            loaders.val,
            device=device,
            max_samples=cfg.evaluation.collapse_num_samples,
            encoder_source=encoder_src,
            pool=cfg.model.pool,
            thresholds=CollapseThresholds(
                mean_variance_min=cfg.evaluation.collapse_variance_threshold,
                effective_rank_ratio_min=cfg.evaluation.collapse_effective_rank_ratio_threshold,
                pairwise_cosine_max=cfg.evaluation.collapse_cosine_threshold,
            ),
        )
        results["representation_diagnostics"] = diag

    if splits.num_classes and splits.num_classes > 0:
        if method in ("linear", "all"):
            lin = evaluate_linear_probe(
                model,
                train_loader=train_eval_loader,
                val_loader=loaders.val,
                test_loader=loaders.test,
                num_classes=splits.num_classes,
                device=device,
                encoder_source=encoder_src,
                pool=cfg.model.pool,
                epochs=cfg.evaluation.linear_epochs,
                batch_size=cfg.evaluation.linear_batch_size,
                seed=cfg.project.seed,
            )
            results["linear_probe"] = lin.to_dict()
            plot_confusion_matrix(lin.confusion_matrix, run_dir / "confusion_matrix.png")

        if method in ("knn", "all"):
            knn = evaluate_knn(
                model,
                train_loader=train_eval_loader,
                query_loader=loaders.test,
                device=device,
                k=cfg.evaluation.knn_k,
                temperature=cfg.evaluation.knn_temperature,
                encoder_source=encoder_src,
                pool=cfg.model.pool,
            )
            results["knn"] = knn.to_dict()

        if method == "all" and args.include_baseline:
            results["random_baseline"] = evaluate_random_baseline(
                cfg,
                train_loader=train_eval_loader,
                val_loader=loaders.val,
                test_loader=loaders.test,
                num_classes=splits.num_classes,
                device=device,
                run_linear=True,
                run_knn=True,
            )

    out_json = run_dir / "results.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Also emit compact CSV summary
    csv_rows: list[dict[str, Any]] = []
    if "linear_probe" in results:
        csv_rows.append(
            {
                "method": "linear_probe",
                "encoder": encoder_src,
                "metric": "test_accuracy",
                "value": results["linear_probe"]["test_accuracy"],
            }
        )
    if "knn" in results:
        csv_rows.append(
            {
                "method": "knn",
                "encoder": encoder_src,
                "metric": "accuracy",
                "value": results["knn"]["accuracy"],
            }
        )
    if csv_rows:
        with (run_dir / "results.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["method", "encoder", "metric", "value"])
            writer.writeheader()
            writer.writerows(csv_rows)

    print(json.dumps(results, indent=2))
    return 0


def _cmd_visualize_masks(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, overrides=args.set)
    splits = build_datasets(cfg.data, seed=cfg.project.seed)
    grid_size = (
        cfg.data.image_size // cfg.model.patch_size,
        cfg.data.image_size // cfg.model.patch_size,
    )
    mask_gen = build_mask_generator(cfg.masking, grid_size=grid_size, seed=args.seed)
    val_len = len(splits.val)  # type: ignore[arg-type]
    batch_imgs = torch.stack(
        [splits.val[i][0] for i in range(min(args.num_samples, val_len))], dim=0
    )
    masks = mask_gen.sample(batch_imgs.shape[0])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for i in range(batch_imgs.shape[0]):
        p = save_mask_visualization(
            batch_imgs[i],
            masks,
            sample_idx=i,
            patch_size=cfg.model.patch_size,
            dataset=cfg.data.dataset,
            output_path=out_dir / f"mask_{i:02d}.png",
            custom_mean=cfg.data.normalize_mean,
            custom_std=cfg.data.normalize_std,
        )
        saved.append(str(p))
    print(json.dumps({"saved": saved}, indent=2))
    return 0


def _cmd_visualize_embeddings(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"]) if isinstance(ckpt["config"], dict) else ckpt["config"]
    device = select_device(args.device or cfg.device.accelerator)
    model = JEPAModel.from_checkpoint(ckpt_path, device=device)
    splits = build_datasets(cfg.data, seed=cfg.project.seed)
    loaders = build_dataloaders(
        splits,
        cfg.data,
        batch_size=cfg.evaluation.feature_batch_size,
        device=device,
        seed=cfg.project.seed,
        eval_batch_size=cfg.evaluation.feature_batch_size,
    )
    feats = extract_features(
        model,
        loaders.test,
        device=device,
        encoder_source=args.encoder or cfg.evaluation.encoder_source,
        pool=cfg.model.pool,
        max_samples=args.max_samples,
    )
    out_path = (
        Path(args.output)
        if args.output
        else ckpt_path.parent.parent / "embeddings" / f"embeddings_{args.method}.png"
    )
    plot_embeddings_pca(
        feats.features,
        feats.labels,
        output_path=out_path,
        title=f"JEPA Embeddings ({args.method.upper()}) — {cfg.data.dataset}",
        method=args.method,
    )
    print(
        json.dumps({"output": str(out_path), "num_samples": int(feats.features.shape[0])}, indent=2)
    )
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    device = select_device(args.device)
    arr, paths = extract_path_embeddings(
        checkpoint_path=args.checkpoint,
        input_path=args.input,
        device=device,
        output_path=args.output,
        pool=args.pool,
        encoder_source=args.encoder,
    )
    print(
        json.dumps(
            {"output": args.output, "shape": list(arr.shape), "num_files": len(paths)}, indent=2
        )
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    device = select_device(args.device)
    res = predict_image_latents(
        checkpoint_path=args.checkpoint,
        image_path=args.image,
        device=device,
        seed=args.seed,
        compare_target=not args.no_target_compare,
    )
    out_summary: dict[str, Any] = {
        "image_path": res["image_path"],
        "prediction_shape": res["prediction_shape"],
        "mean_cosine_similarity": res.get("mean_cosine_similarity"),
        "note": "Predicted tensors reside in latent representation space, not pixel space.",
    }
    if args.output_plot and "target_embeddings" in res:
        plot_path = plot_latent_prediction_comparison(
            res["predicted_embeddings"],
            res["target_embeddings"],
            res["masks"],
            output_path=args.output_plot,
        )
        out_summary["plot_path"] = str(plot_path)
    print(json.dumps(out_summary, indent=2))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.json not found in {run_dir}")
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    eval_path = run_dir / "evaluation" / "results.json"
    eval_data = None
    if eval_path.exists():
        with eval_path.open("r", encoding="utf-8") as f:
            eval_data = json.load(f)
    report = {"summary": summary, "evaluation": eval_data}
    print(json.dumps(report, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, overrides=args.set)
    res = benchmark_model(
        cfg,
        device_override=args.device,
        warmup=args.warmup,
        iterations=args.iterations,
    )
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    res = run_experiment_suite(args.suite, force=args.force, device_override=args.device)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, overrides=args.set)
    cert = run_audit(cfg, device=args.device, checkpoint=args.checkpoint)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cert, indent=2))
    return 0 if cert["passed"] else 1


def _cmd_plan(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, overrides=args.set)
    result = build_plan(
        cfg,
        ram_gb=args.ram_gb,
        device=args.device,
        dataset_size=args.dataset_size,
        epochs=args.epochs,
        time_budget_minutes=args.time_budget_minutes,
        effective_batch=args.effective_batch,
        verify=args.verify,
    )
    result["recommended_set_overrides"] = recommended_overrides(result)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    ckpt_path = Path(args.checkpoint)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"]) if isinstance(ckpt["config"], dict) else ckpt["config"]
    model = JEPAModel.from_checkpoint(ckpt_path, device="cpu")
    result = export_safe_model(args.output_dir, model, cfg)
    print(json.dumps(result, indent=2))
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    app_path = Path(__file__).parent / "dashboard" / "app.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), "--", str(args.run)]
    return subprocess.call(cmd)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jepa-lite",
        description="JEPA-Lite: Lightweight Joint Embedding Predictive Architecture framework.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect Python, PyTorch, hardware, and compatibility.")
    p_doc.add_argument("--device", default="auto", help="Device to probe (auto, cpu, mps, cuda).")
    p_doc.set_defaults(func=_cmd_doctor)

    p_ins = sub.add_parser(
        "inspect", help="Inspect instantiated model parameters and static memory."
    )
    p_ins.add_argument("--config", required=True, help="Path to YAML config.")
    p_ins.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_smk = sub.add_parser("smoke", help="Run offline synthetic smoke training.")
    p_smk.add_argument("--device", default="cpu", help="Device (default: cpu).")
    p_smk.add_argument("--config", default=None, help="Optional config override.")
    p_smk.add_argument("--output-dir", default="runs", help="Output root directory.")
    p_smk.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_smk.set_defaults(func=_cmd_smoke)

    p_prep = sub.add_parser("prepare-data", help="Download and verify a supported dataset.")
    p_prep.add_argument("--dataset", required=True, choices=["cifar10", "cifar100", "stl10"])
    p_prep.add_argument("--root", default="./data", help="Dataset root directory.")
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.set_defaults(func=_cmd_prepare_data)

    p_tr = sub.add_parser("train", help="Train a JEPA-Lite model.")
    p_tr.add_argument("--config", required=True, help="Path to YAML config.")
    p_tr.add_argument("--device", default=None, help="Explicit accelerator override.")
    p_tr.add_argument("--resume", default=None, help="Resume from checkpoint path.")
    p_tr.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_tr.set_defaults(func=_cmd_train)

    p_ev = sub.add_parser(
        "evaluate", help="Evaluate a checkpoint (linear probe, k-NN, diagnostics)."
    )
    p_ev.add_argument("--checkpoint", required=True, help="Path to checkpoint.")
    p_ev.add_argument("--method", default="all", choices=["linear", "knn", "diagnostics", "all"])
    p_ev.add_argument("--encoder", default=None, choices=["target", "context"])
    p_ev.add_argument("--device", default=None)
    p_ev.add_argument("--output-dir", default=None)
    p_ev.add_argument(
        "--include-baseline", action="store_true", help="Also run random-init baseline."
    )
    p_ev.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_ev.set_defaults(func=_cmd_evaluate)

    p_vm = sub.add_parser("visualize-masks", help="Save multi-block masking visualizations.")
    p_vm.add_argument("--config", required=True)
    p_vm.add_argument("--output-dir", default="runs/masks")
    p_vm.add_argument("--num-samples", type=int, default=2)
    p_vm.add_argument("--seed", type=int, default=42)
    p_vm.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_vm.set_defaults(func=_cmd_visualize_masks)

    p_ve = sub.add_parser(
        "visualize-embeddings", help="Visualize frozen embeddings (PCA or t-SNE)."
    )
    p_ve.add_argument("--checkpoint", required=True)
    p_ve.add_argument("--method", default="pca", choices=["pca", "tsne"])
    p_ve.add_argument("--encoder", default=None, choices=["target", "context"])
    p_ve.add_argument("--max-samples", type=int, default=512)
    p_ve.add_argument("--device", default=None)
    p_ve.add_argument("--output", default=None)
    p_ve.set_defaults(func=_cmd_visualize_embeddings)

    p_ex = sub.add_parser("extract", help="Extract image embeddings to a .npy file.")
    p_ex.add_argument("--checkpoint", required=True)
    p_ex.add_argument("--input", required=True, help="Image file or directory.")
    p_ex.add_argument("--output", required=True, help="Output .npy path.")
    p_ex.add_argument("--pool", default="mean", choices=["mean", "cls"])
    p_ex.add_argument("--encoder", default="target", choices=["target", "context"])
    p_ex.add_argument("--device", default="cpu")
    p_ex.set_defaults(func=_cmd_extract)

    p_pr = sub.add_parser("predict", help="Predict missing target latent embeddings for an image.")
    p_pr.add_argument("--checkpoint", required=True)
    p_pr.add_argument("--image", required=True)
    p_pr.add_argument("--device", default="cpu")
    p_pr.add_argument("--seed", type=int, default=42)
    p_pr.add_argument("--no-target-compare", action="store_true")
    p_pr.add_argument("--output-plot", default=None)
    p_pr.set_defaults(func=_cmd_predict)

    p_rep = sub.add_parser(
        "report", help="Print JSON summary and evaluation for an experiment run."
    )
    p_rep.add_argument("--run", required=True, help="Run directory path.")
    p_rep.set_defaults(func=_cmd_report)

    p_bm = sub.add_parser(
        "benchmark", help="Benchmark forward/backward/step latency and throughput."
    )
    p_bm.add_argument("--config", required=True)
    p_bm.add_argument("--device", default=None)
    p_bm.add_argument("--warmup", type=int, default=3)
    p_bm.add_argument("--iterations", type=int, default=10)
    p_bm.add_argument("--output", default=None)
    p_bm.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_exp = sub.add_parser("experiment", help="Run a multi-config, multi-seed experiment suite.")
    p_exp.add_argument("--suite", required=True, help="Path to experiment suite YAML.")
    p_exp.add_argument("--force", action="store_true")
    p_exp.add_argument("--device", default=None)
    p_exp.set_defaults(func=_cmd_experiment)

    p_au = sub.add_parser(
        "audit", help="Run invariant audit and emit a JSON certificate (non-zero exit on failure)."
    )
    p_au.add_argument("--config", required=True)
    p_au.add_argument("--checkpoint", default=None)
    p_au.add_argument("--device", default="cpu")
    p_au.add_argument("--output", default=None)
    p_au.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_au.set_defaults(func=_cmd_audit)

    p_pl = sub.add_parser(
        "plan", help="Hardware-budget autoconfiguration with predicted time/memory."
    )
    p_pl.add_argument("--config", required=True)
    p_pl.add_argument("--ram-gb", type=float, required=True)
    p_pl.add_argument("--device", default="cpu")
    p_pl.add_argument("--dataset-size", type=int, default=45000)
    p_pl.add_argument("--epochs", type=int, default=20)
    p_pl.add_argument("--time-budget-minutes", type=float, default=None)
    p_pl.add_argument("--effective-batch", type=int, default=32)
    p_pl.add_argument("--verify", action="store_true", help="Measure throughput/RSS to verify.")
    p_pl.add_argument("--output", default=None)
    p_pl.add_argument("--set", action="append", default=[], help="Override key=value.")
    p_pl.set_defaults(func=_cmd_plan)

    p_xp = sub.add_parser("export", help="Export safe model-only weights with SHA-256 manifest.")
    p_xp.add_argument("--checkpoint", required=True)
    p_xp.add_argument("--output-dir", required=True)
    p_xp.set_defaults(func=_cmd_export)

    p_db = sub.add_parser("dashboard", help="Launch optional local Streamlit research dashboard.")
    p_db.add_argument("--run", default="runs", help="Run directory to inspect.")
    p_db.set_defaults(func=_cmd_dashboard)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
