"""Non-overlapping patch embedding layer using Conv2d."""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Split an image [B, C, H, W] into non-overlapping patch tokens [B, N, D].

    Because kernel_size == stride == patch_size and padding == 0, every patch
    token depends strictly on its own disjoint pixel region, preventing target
    pixel leakage into visible context patches.
    """

    def __init__(
        self,
        image_size: int | tuple[int, int] = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        if isinstance(image_size, int):
            img_h, img_w = image_size, image_size
        else:
            img_h, img_w = image_size

        if img_h <= 0 or img_w <= 0:
            raise ValueError(f"image_size must be positive, got {(img_h, img_w)}")
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}")
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}")
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be positive, got {embed_dim}")
        if img_h % patch_size != 0 or img_w % patch_size != 0:
            raise ValueError(
                f"image_size {(img_h, img_w)} must be divisible by patch_size {patch_size}"
            )

        self.image_size = (img_h, img_w)
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.grid_size = (img_h // patch_size, img_w // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
            padding=0,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Match ViT practice: treat Conv2d patch projection like a linear layer.
        w = self.proj.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor [B, C, H, W], got shape {tuple(x.shape)}")
        _, c, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {c}")
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"Input spatial dimensions {(h, w)} must be divisible by "
                f"patch_size {self.patch_size}"
            )
        # [B, D, H/P, W/P] -> [B, N, D]
        out: torch.Tensor = self.proj(x)
        return out.flatten(2).transpose(1, 2)
