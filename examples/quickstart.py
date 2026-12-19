"""Quickstart example demonstrating the public JEPA-Lite Python API."""

from __future__ import annotations

import torch

from jepa_lite import JEPAModel, load_config
from jepa_lite.data.masking import build_mask_generator


def main() -> None:
    config = load_config("configs/tiny.yaml")
    model = JEPAModel.from_config(config)
    model.eval()
    print(model)

    images = torch.randn(2, 3, config.data.image_size, config.data.image_size)
    with torch.no_grad():
        features = model.encode(images, pool="mean")
    print("Full-image pooled features:", tuple(features.shape))

    mask_gen = build_mask_generator(config.masking, model.grid_size, seed=42)
    masks = mask_gen.sample(2)
    with torch.no_grad():
        prediction = model.predict(
            images,
            context_indices=masks.context_indices,
            target_indices=masks.target_indices,
            context_valid_mask=masks.context_valid_mask,
            target_valid_mask=masks.target_valid_mask,
        )
    print("Predicted target latents:", tuple(prediction.shape))


if __name__ == "__main__":
    main()
