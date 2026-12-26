"""Add held-out image ranks to completed isolation runs missing diagnostics."""

import argparse
import json
from pathlib import Path

import torch

from jepa_lite.config import config_from_dict, load_config
from jepa_lite.data.dataloader import build_dataloaders
from jepa_lite.data.datasets import build_datasets
from jepa_lite.evaluation.representation import analyze_model_representations
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.utils.device import select_device
from jepa_lite.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    for path in sorted(args.runs.glob("*/summary.json")):
        row = json.loads(path.read_text())
        if row.get("status") != "completed" or "diagnostic_num_samples" in row:
            continue
        checkpoint = path.parent / "checkpoints" / "model_only.pt"
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            cfg = config_from_dict(state["config"])
        elif row["name"] == "random-init":
            cfg = load_config(
                "configs/tiny.yaml",
                overrides=[
                    f"project.seed={row['seed']}",
                    "data.train_subset=1024",
                    "data.download=true",
                ],
            )
        else:
            raise FileNotFoundError(checkpoint)
        device = select_device(cfg.device.accelerator)
        set_seed(cfg.project.seed, deterministic=cfg.project.deterministic)
        if checkpoint.exists():
            model = JEPAModel.from_checkpoint(checkpoint, device=device)
        else:
            model = JEPAModel.from_config(cfg).to(device)
        splits = build_datasets(cfg.data, seed=cfg.project.seed)
        loaders = build_dataloaders(
            splits,
            cfg.data,
            batch_size=cfg.training.batch_size,
            device=device,
            seed=cfg.project.seed,
            eval_batch_size=cfg.evaluation.feature_batch_size,
        )
        diag = analyze_model_representations(
            model,
            loaders.val,
            device,
            max_samples=4096,
            encoder_source=cfg.evaluation.encoder_source,
            pool=cfg.model.pool,
            include_tokens=False,
        )
        row["diagnostic_num_samples"] = diag["num_samples"]
        row["image_effective_rank"] = diag["stats"]["image_effective_rank"]
        path.write_text(json.dumps(row, indent=2))
        print(path, flush=True)


if __name__ == "__main__":
    main()
