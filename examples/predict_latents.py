"""Example: predict latent embeddings of masked target blocks."""

from __future__ import annotations

import torch

from jepa_lite import JEPAModel
from jepa_lite.data.masking import MultiBlockMaskGenerator


def main() -> None:
    model = JEPAModel.from_checkpoint("runs/smoke-offline/checkpoints/latest.pt", device="cpu")
    model.eval()
    images = torch.randn(2, 3, model.image_size, model.image_size)
    mask_gen = MultiBlockMaskGenerator(
        model.grid_size, num_target_blocks=2, min_context_tokens=8, min_target_tokens=4
    )
    masks = mask_gen.sample(2, seed=42)
    with torch.no_grad():
        pred = model.predict(
            images,
            context_indices=masks.context_indices,
            target_indices=masks.target_indices,
            context_valid_mask=masks.context_valid_mask,
            target_valid_mask=masks.target_valid_mask,
        )
    print("Predicted target latent shape:", tuple(pred.shape))


if __name__ == "__main__":
    main()
