"""Shared pytest fixtures for JEPA-Lite tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from jepa_lite.config import JEPAConfig, config_from_dict


@pytest.fixture
def smoke_config(tmp_path: Path) -> JEPAConfig:
    return config_from_dict(
        {
            "project": {
                "name": "jepa-lite",
                "experiment_name": "test-smoke",
                "seed": 42,
                "output_dir": str(tmp_path / "runs"),
                "deterministic": True,
            },
            "device": {"accelerator": "cpu", "precision": "fp32"},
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
