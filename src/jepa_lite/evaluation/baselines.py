"""Random-initialization baseline evaluation for honest JEPA comparison."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from jepa_lite.config import JEPAConfig
from jepa_lite.evaluation.knn import evaluate_knn
from jepa_lite.evaluation.linear_probe import evaluate_linear_probe
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.utils.seed import set_seed


def evaluate_random_baseline(
    config: JEPAConfig,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    test_loader: DataLoader[Any],
    num_classes: int,
    device: torch.device,
    run_linear: bool = True,
    run_knn: bool = True,
    seed: int = 12345,
) -> dict[str, Any]:
    """Instantiate a randomly initialized JEPA model and run the exact same evaluation."""
    set_seed(seed, deterministic=config.project.deterministic)
    rand_model = JEPAModel.from_config(config).to(device)
    rand_model.eval()

    results: dict[str, Any] = {"baseline_type": "random_initialization", "seed": seed}
    if run_linear:
        lin = evaluate_linear_probe(
            rand_model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            num_classes=num_classes,
            device=device,
            encoder_source=config.evaluation.encoder_source,
            pool=config.model.pool,
            epochs=config.evaluation.linear_epochs,
            batch_size=config.evaluation.linear_batch_size,
            seed=config.project.seed,
        )
        results["linear_probe"] = lin.to_dict()
    if run_knn:
        knn = evaluate_knn(
            rand_model,
            train_loader=train_loader,
            query_loader=test_loader,
            device=device,
            k=config.evaluation.knn_k,
            temperature=config.evaluation.knn_temperature,
            encoder_source=config.evaluation.encoder_source,
            pool=config.model.pool,
        )
        results["knn"] = knn.to_dict()
    return results
