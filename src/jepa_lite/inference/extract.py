"""Inference helper for extracting embeddings from image files or directories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from jepa_lite.config import config_from_dict
from jepa_lite.data.datasets import IMAGE_EXTENSIONS
from jepa_lite.data.transforms import build_eval_transform
from jepa_lite.models.jepa import JEPAModel


def load_image_tensor(
    image_path: str | Path,
    image_size: int,
    dataset: str = "cifar10",
    channels: int = 3,
    custom_mean: list[float] | None = None,
    custom_std: list[float] | None = None,
) -> torch.Tensor:
    """Load and deterministically preprocess a single image file."""
    tf = build_eval_transform(
        image_size=image_size,
        dataset="imagenet" if dataset == "synthetic" else dataset,
        channels=channels,
        custom_mean=custom_mean,
        custom_std=custom_std,
    )
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        tensor: torch.Tensor = tf(rgb)
    return tensor


@torch.no_grad()
def extract_path_embeddings(
    checkpoint_path: str | Path,
    input_path: str | Path,
    device: str | torch.device = "cpu",
    output_path: str | Path | None = None,
    pool: str = "mean",
    encoder_source: str = "target",
    batch_size: int = 32,
) -> tuple[np.ndarray, list[str]]:
    """Extract embeddings for a single image or a directory of images."""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"]) if isinstance(ckpt["config"], dict) else ckpt["config"]
    model = JEPAModel.from_checkpoint(checkpoint_path, device=device)
    model.eval()

    src = Path(input_path)
    if src.is_file():
        paths = [src]
    elif src.is_dir():
        paths = sorted(
            p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path not found: {src}")

    if not paths:
        raise RuntimeError(f"No supported image files found at {src}")

    tensors = [
        load_image_tensor(
            p,
            image_size=cfg.data.image_size,
            dataset=cfg.data.dataset,
            channels=cfg.data.channels,
            custom_mean=cfg.data.normalize_mean,
            custom_std=cfg.data.normalize_std,
        )
        for p in paths
    ]

    all_feats: list[torch.Tensor] = []
    dev = torch.device(device)
    for start in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[start : start + batch_size], dim=0).to(dev)
        feats = model.encode(batch, pool=pool, source=encoder_source)
        all_feats.append(feats.cpu())

    arr = torch.cat(all_feats, dim=0).numpy()
    str_paths = [str(p) for p in paths]
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, arr)
    return arr, str_paths
