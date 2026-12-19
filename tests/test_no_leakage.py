"""Mandatory information-leakage prevention test."""

from __future__ import annotations

import torch

from jepa_lite.config import JEPAConfig
from jepa_lite.data.masking import MultiBlockMaskGenerator
from jepa_lite.models.jepa import JEPAModel


def test_hidden_target_pixels_cannot_leak_into_context_or_prediction(
    smoke_config: JEPAConfig,
) -> None:
    torch.manual_seed(42)
    model = JEPAModel.from_config(smoke_config)
    model.eval()

    img_a = torch.randn(1, 3, 32, 32)
    img_b = img_a.clone()

    mask_gen = MultiBlockMaskGenerator(
        grid_size=model.grid_size,
        num_target_blocks=2,
        target_scale=(0.15, 0.25),
        min_context_tokens=8,
        min_target_tokens=4,
        seed=99,
    )
    masks = mask_gen.sample(1)
    p = model.patch_size

    # Perturb ONLY hidden target patches in img_b
    for blk in masks.target_coordinates[0]:
        for r, c in blk:
            img_b[:, :, r * p : (r + 1) * p, c * p : (c + 1) * p] = 50.0

    with torch.no_grad():
        out_a = model(
            img_a,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )
        out_b = model(
            img_b,
            masks.context_indices,
            masks.target_indices,
            masks.context_valid_mask,
            masks.target_valid_mask,
        )

    assert torch.allclose(out_a.context_embeddings, out_b.context_embeddings, atol=1e-6), (
        "LEAKAGE DETECTED: modifying target pixels changed context embeddings!"
    )
    assert torch.allclose(out_a.predicted_embeddings, out_b.predicted_embeddings, atol=1e-6), (
        "LEAKAGE DETECTED: modifying target pixels changed predicted embeddings!"
    )
    # Target encoder observes the full image, so target latents MUST change
    assert not torch.allclose(out_a.target_embeddings, out_b.target_embeddings, atol=1e-3)
