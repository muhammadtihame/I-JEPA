"""Configuration loading, inheritance, override, and validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from jepa_lite.config import ConfigError, config_from_dict, load_config


def test_load_all_repo_configs() -> None:
    config_dir = Path(__file__).resolve().parent.parent / "configs"
    yamls = sorted(config_dir.glob("*.yaml"))
    assert len(yamls) >= 8
    for path in yamls:
        cfg = load_config(path)
        cfg.validate()


def test_cli_overrides_and_type_coercion() -> None:
    config_dir = Path(__file__).resolve().parent.parent / "configs"
    cfg = load_config(
        config_dir / "tiny.yaml",
        overrides=[
            "training.epochs=5",
            "training.batch_size=4",
            "data.train_subset=128",
            "data.download=false",
            "loss.name=cosine",
        ],
    )
    assert cfg.training.epochs == 5
    assert cfg.training.batch_size == 4
    assert cfg.data.train_subset == 128
    assert cfg.data.download is False
    assert cfg.loss.name == "cosine"


def test_unknown_key_rejected() -> None:
    with pytest.raises(ConfigError, match="Unknown configuration key"):
        config_from_dict({"unknown_section": {"foo": 1}})


def test_invalid_patch_divisibility_rejected() -> None:
    with pytest.raises(ConfigError, match="divisible by"):
        config_from_dict({"data": {"image_size": 30}, "model": {"patch_size": 4}})


def test_invalid_head_dimension_rejected() -> None:
    with pytest.raises(ConfigError, match="divisible by"):
        config_from_dict({"model": {"embed_dim": 65, "num_heads": 4}})


def test_invalid_sincos_dim_rejected() -> None:
    with pytest.raises(ConfigError, match="divisible by 4"):
        config_from_dict(
            {"model": {"embed_dim": 66, "num_heads": 2, "positional_embedding": "sincos"}}
        )


def test_impossible_masking_config_rejected() -> None:
    with pytest.raises(ConfigError, match="Impossible masking"):
        config_from_dict(
            {
                "data": {"image_size": 16},
                "model": {"patch_size": 8},  # only 4 patches
                "masking": {"min_context_tokens": 3, "min_target_tokens": 3},
            }
        )
