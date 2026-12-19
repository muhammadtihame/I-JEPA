"""Reproducible DataLoader construction."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from jepa_lite.config import DataConfig
from jepa_lite.data.datasets import DatasetSplits


@dataclass
class DataLoaders:
    train: DataLoader[Any]
    val: DataLoader[Any]
    test: DataLoader[Any]
    train_eval: DataLoader[Any] | None
    train_generator: torch.Generator


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)  # noqa: NPY002
    random.seed(worker_seed)


def build_dataloaders(
    splits: DatasetSplits,
    data_config: DataConfig,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
    eval_batch_size: int | None = None,
) -> DataLoaders:
    """Create reproducible train, validation, test, and eval DataLoaders."""
    pin = bool(data_config.pin_memory and device.type == "cuda")
    num_workers = int(data_config.num_workers)
    eb = eval_batch_size or batch_size

    gen = torch.Generator()
    gen.manual_seed(seed)

    train_loader = DataLoader(
        splits.train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        generator=gen,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        drop_last=False,
    )
    val_loader = DataLoader(
        splits.val,
        batch_size=eb,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        splits.test,
        batch_size=eb,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    train_eval_loader = (
        DataLoader(
            splits.train_eval,
            batch_size=eb,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )
        if splits.train_eval is not None
        else None
    )
    return DataLoaders(
        train=train_loader,
        val=val_loader,
        test=test_loader,
        train_eval=train_eval_loader,
        train_generator=gen,
    )
