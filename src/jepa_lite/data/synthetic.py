"""Deterministic synthetic image dataset for offline testing and smoke runs.

WARNING: Synthetic patterns are strictly for unit tests, debugging, and offline
smoke tests. They must never be cited as evidence of real-world representation quality.
"""

from __future__ import annotations

import math

import torch
from torch.utils.data import Dataset


def _make_pattern(
    idx: int,
    label: int,
    channels: int,
    image_size: int,
    seed: int,
) -> torch.Tensor:
    """Generate a deterministic structured image tensor in [0, 1]."""
    g = torch.Generator()
    g.manual_seed(seed + idx * 1009 + label * 37)

    coords = torch.linspace(-1.0, 1.0, image_size)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    phase = float(torch.rand(1, generator=g).item()) * 2.0 * math.pi
    shift_x = float(torch.rand(1, generator=g).item()) * 0.4 - 0.2
    shift_y = float(torch.rand(1, generator=g).item()) * 0.4 - 0.2

    kind = label % 4
    if kind == 0:
        # Concentric rings
        r = torch.sqrt((xx - shift_x) ** 2 + (yy - shift_y) ** 2)
        base = 0.5 + 0.45 * torch.sin(r * 10.0 + phase)
    elif kind == 1:
        # Diagonal stripes
        base = 0.5 + 0.45 * torch.sin((xx + yy) * 7.0 + phase)
    elif kind == 2:
        # Checkerboard grid
        sx = torch.sin((xx - shift_x) * 8.0 + phase)
        sy = torch.sin((yy - shift_y) * 8.0 - phase)
        base = 0.5 + 0.45 * (sx * sy)
    else:
        # Gaussian blob
        d2 = (xx - shift_x) ** 2 + (yy - shift_y) ** 2
        base = torch.exp(-d2 * 4.5)

    img = torch.stack(
        [
            (
                base * (0.6 + 0.35 * ((label + c) % 3) / 2.0)
                + 0.05 * torch.randn((image_size, image_size), generator=g)
            ).clamp(0.0, 1.0)
            for c in range(channels)
        ],
        dim=0,
    )
    return img


class SyntheticPatternDataset(Dataset[tuple[torch.Tensor, int]]):
    """Offline dataset of deterministic geometric patterns with class labels."""

    def __init__(
        self,
        num_samples: int = 64,
        image_size: int = 32,
        channels: int = 3,
        num_classes: int = 4,
        seed: int = 42,
        transform: object | None = None,
    ) -> None:
        super().__init__()
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.num_samples = num_samples
        self.image_size = image_size
        self.channels = channels
        self.num_classes = num_classes
        self.seed = seed
        self.transform = transform

        self.images: list[torch.Tensor] = []
        self.labels: list[int] = []
        for i in range(num_samples):
            label = i % num_classes
            self.images.append(_make_pattern(i, label, channels, image_size, seed))
            self.labels.append(label)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img = self.images[index].clone()
        label = self.labels[index]
        if self.transform is not None and callable(self.transform):
            img = self.transform(img)
        return img, label
