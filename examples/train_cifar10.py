"""Example: short reproducible CIFAR-10 pretraining run."""

from __future__ import annotations

from jepa_lite import load_config
from jepa_lite.training.trainer import JEPATrainer


def main() -> None:
    cfg = load_config(
        "configs/tiny.yaml",
        overrides=["training.epochs=1", "data.train_subset=1024", "data.validation_subset=256"],
    )
    result = JEPATrainer(cfg).fit()
    print(f"Finished at step={result.global_step}, checkpoints in {result.output_dir}")


if __name__ == "__main__":
    main()
