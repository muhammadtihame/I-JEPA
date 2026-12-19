"""Latent-space prediction inference for a single image or batch."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from jepa_lite.config import config_from_dict
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.inference.extract import load_image_tensor
from jepa_lite.models.jepa import JEPAModel


@torch.no_grad()
def predict_image_latents(
    checkpoint_path: str | Path,
    image_path: str | Path,
    device: str | torch.device = "cpu",
    seed: int = 42,
    compare_target: bool = True,
) -> dict[str, Any]:
    """Predict missing target-region latent embeddings for a single image.

    Note: Returned tensors live in the learned embedding space, NOT pixel space.
    """
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    cfg = config_from_dict(ckpt["config"]) if isinstance(ckpt["config"], dict) else ckpt["config"]
    model = JEPAModel.from_checkpoint(checkpoint_path, device=device)
    model.eval()

    dev = torch.device(device)
    img = (
        load_image_tensor(
            image_path,
            image_size=cfg.data.image_size,
            dataset=cfg.data.dataset,
            channels=cfg.data.channels,
            custom_mean=cfg.data.normalize_mean,
            custom_std=cfg.data.normalize_std,
        )
        .unsqueeze(0)
        .to(dev)
    )

    mask_gen = build_mask_generator(cfg.masking, grid_size=model.grid_size, seed=seed)
    masks = mask_gen.sample(1, device=dev)

    # Prediction path does NOT run the target encoder.
    pred = model.predict(
        img,
        context_indices=masks.context_indices,
        target_indices=masks.target_indices,
        context_valid_mask=masks.context_valid_mask,
        target_valid_mask=masks.target_valid_mask,
    )
    result: dict[str, Any] = {
        "image_path": str(image_path),
        "image_tensor": img[0].cpu(),
        "masks": masks,
        "predicted_embeddings": pred.cpu(),
        "prediction_shape": list(pred.shape),
        "dataset": cfg.data.dataset,
        "patch_size": cfg.model.patch_size,
    }
    if compare_target:
        tgt = model.encode_targets(
            img,
            target_indices=masks.target_indices,
            target_valid_mask=masks.target_valid_mask,
            normalize=True,
        )
        valid = masks.target_valid_mask.cpu()
        cos_sim = F.cosine_similarity(pred.cpu(), tgt.cpu(), dim=-1, eps=1e-8)
        mean_cos = float(cos_sim[valid].mean().item()) if valid.any() else 0.0
        result["target_embeddings"] = tgt.cpu()
        result["mean_cosine_similarity"] = mean_cos
    return result
