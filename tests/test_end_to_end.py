"""End-to-end offline pipeline verification test."""

from __future__ import annotations

from pathlib import Path

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.dataloader import build_dataloaders
from jepa_lite.data.datasets import build_datasets
from jepa_lite.evaluation.knn import evaluate_knn
from jepa_lite.evaluation.linear_probe import evaluate_linear_probe
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.trainer import JEPATrainer
from jepa_lite.visualization.embeddings import plot_embeddings_pca


def test_end_to_end_offline_pipeline(smoke_config: JEPAConfig, tmp_path: Path) -> None:
    smoke_config.training.epochs = 1
    smoke_config.training.max_steps = 5
    smoke_config.training.batch_size = 2
    smoke_config.training.save_plots = True
    smoke_config.training.save_mask_visualizations = True

    t_initial = JEPATrainer(smoke_config)
    init_ctx = {n: p.clone() for n, p in t_initial.model.context_encoder.named_parameters()}
    init_tgt = {n: p.clone() for n, p in t_initial.model.target_encoder.named_parameters()}
    res = t_initial.fit()

    assert res.global_step == 5
    assert res.latest_checkpoint.exists()
    assert res.best_checkpoint.exists()
    assert (res.output_dir / "config.yaml").exists()
    assert (res.output_dir / "environment.json").exists()
    assert (res.output_dir / "metrics.csv").exists()
    assert (res.output_dir / "metrics.jsonl").exists()
    assert (res.output_dir / "summary.json").exists()
    assert (res.output_dir / "masks" / "sample_mask.png").exists()
    assert (res.output_dir / "plots" / "training_loss.png").exists()

    # Verify BOTH context and EMA target weights actually updated
    assert any(
        not torch.equal(init_ctx[n], p)
        for n, p in t_initial.model.context_encoder.named_parameters()
    )
    assert any(
        not torch.equal(init_tgt[n], p)
        for n, p in t_initial.model.target_encoder.named_parameters()
    )

    # Reload and evaluate
    loaded = JEPAModel.from_checkpoint(res.latest_checkpoint, device="cpu")
    splits = build_datasets(smoke_config.data, seed=42)
    loaders = build_dataloaders(splits, smoke_config.data, batch_size=8, device=torch.device("cpu"))

    lin = evaluate_linear_probe(
        loaded,
        loaders.train_eval or loaders.train,
        loaders.val,
        loaders.test,
        num_classes=4,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=8,
        lr_candidates=[1e-2],
        weight_decay_candidates=[0.0],
    )
    knn = evaluate_knn(
        loaded, loaders.train_eval or loaders.train, loaders.test, device=torch.device("cpu"), k=3
    )
    assert 0.0 <= lin.test_accuracy <= 1.0
    assert 0.0 <= knn.accuracy <= 1.0

    # Embedding PCA plot
    pca_path = tmp_path / "pca.png"
    feats = torch.cat([loaded.encode(b[0]) for b in loaders.test], dim=0).detach()
    labels = torch.cat([b[1] for b in loaders.test], dim=0)
    plot_embeddings_pca(feats, labels, pca_path)
    assert pca_path.exists() and pca_path.stat().st_size > 0
