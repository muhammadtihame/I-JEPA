"""Evaluation module tests (frozen linear probe and k-NN)."""

from __future__ import annotations

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.dataloader import build_dataloaders
from jepa_lite.data.datasets import build_datasets
from jepa_lite.evaluation.knn import knn_classify
from jepa_lite.evaluation.linear_probe import evaluate_linear_probe
from jepa_lite.models.jepa import JEPAModel


def test_linear_probe_does_not_modify_encoder_weights(smoke_config: JEPAConfig) -> None:
    model = JEPAModel.from_config(smoke_config)
    before = {n: p.clone() for n, p in model.target_encoder.named_parameters()}
    splits = build_datasets(smoke_config.data, seed=42)
    loaders = build_dataloaders(splits, smoke_config.data, batch_size=8, device=torch.device("cpu"))

    res = evaluate_linear_probe(
        model,
        train_loader=loaders.train_eval or loaders.train,
        val_loader=loaders.val,
        test_loader=loaders.test,
        num_classes=4,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=8,
        lr_candidates=[1e-2],
        weight_decay_candidates=[0.0],
    )
    assert 0.0 <= res.test_accuracy <= 1.0
    for n, p in model.target_encoder.named_parameters():
        assert torch.equal(before[n], p)


def test_knn_separates_clusters_and_excludes_self() -> None:
    c0 = torch.tensor([[1.0, 0.0], [0.99, 0.05], [0.98, -0.05]])
    c1 = torch.tensor([[0.0, 1.0], [0.05, 0.99], [-0.05, 0.98]])
    feats = torch.cat([c0, c1], dim=0)
    labels = torch.tensor([0, 0, 0, 1, 1, 1])

    acc = knn_classify(feats, labels, feats, labels, k=2, exclude_self=True)
    assert acc == 1.0
