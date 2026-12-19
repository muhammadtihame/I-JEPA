"""Example: extract embeddings from a saved checkpoint."""

from __future__ import annotations

import torch

from jepa_lite import JEPAModel


def main() -> None:
    model = JEPAModel.from_checkpoint("runs/smoke-offline/checkpoints/latest.pt", device="cpu")
    model.eval()
    images = torch.randn(4, 3, model.image_size, model.image_size)
    with torch.no_grad():
        features = model.encode(images, pool="mean")
    print("Extracted embeddings:", tuple(features.shape))


if __name__ == "__main__":
    main()
