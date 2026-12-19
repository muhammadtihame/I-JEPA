"""Example: training on a directory of unlabeled images."""

from __future__ import annotations

from jepa_lite import load_config
from jepa_lite.training.trainer import JEPATrainer


def main() -> None:
    cfg = load_config(
        "configs/custom.yaml",
        overrides=["data.root=./data/custom_images", "training.epochs=5"],
    )
    JEPATrainer(cfg).fit()


if __name__ == "__main__":
    main()
