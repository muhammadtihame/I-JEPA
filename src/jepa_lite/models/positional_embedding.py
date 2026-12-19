"""2D sine-cosine and learned positional embeddings with interpolation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_1d_sincos_pos_embed(embed_dim: int, positions: torch.Tensor) -> torch.Tensor:
    """Compute 1D sine-cosine positional embedding [len(positions), embed_dim]."""
    if embed_dim % 2 != 0:
        raise ValueError(f"1D sincos embedding dimension must be even, got {embed_dim}")
    half = embed_dim // 2
    omega = torch.arange(half, dtype=torch.float32) / float(half)
    omega = 1.0 / (10000.0**omega)
    pos = positions.reshape(-1).to(torch.float32)
    out = torch.outer(pos, omega)  # [M, half]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def build_2d_sincos_pos_embed(
    embed_dim: int,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Build fixed 2D sine-cosine positional embeddings [1, grid_h * grid_w, embed_dim]."""
    if embed_dim % 4 != 0:
        raise ValueError(
            f"2D sincos positional embedding requires embed_dim divisible by 4, got {embed_dim}"
        )
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"Grid dimensions must be positive, got {(grid_h, grid_w)}")

    grid_y, grid_x = torch.meshgrid(
        torch.arange(grid_h, dtype=torch.float32),
        torch.arange(grid_w, dtype=torch.float32),
        indexing="ij",
    )
    emb_y = _get_1d_sincos_pos_embed(embed_dim // 2, grid_y)
    emb_x = _get_1d_sincos_pos_embed(embed_dim // 2, grid_x)
    pos = torch.cat([emb_y, emb_x], dim=1).unsqueeze(0)  # [1, H*W, D]
    return pos


def interpolate_pos_embed(
    pos_embed: torch.Tensor,
    old_grid_size: tuple[int, int],
    new_grid_size: tuple[int, int],
) -> torch.Tensor:
    """Bicubically interpolate 2D patch positional embeddings to a new grid size."""
    if old_grid_size == new_grid_size:
        return pos_embed
    b, n, d = pos_embed.shape
    old_h, old_w = old_grid_size
    if n != old_h * old_w:
        raise ValueError(f"pos_embed length ({n}) does not match old_grid_size {old_grid_size}")
    new_h, new_w = new_grid_size
    pos_2d = pos_embed.reshape(b, old_h, old_w, d).permute(0, 3, 1, 2)
    interp = F.interpolate(
        pos_2d.float(),
        size=(new_h, new_w),
        mode="bicubic",
        align_corners=False,
    )
    return interp.permute(0, 2, 3, 1).reshape(b, new_h * new_w, d).to(pos_embed.dtype)


class PositionalEmbedding2D(nn.Module):
    """Provides 2D patch positional embeddings (fixed sincos or learned)."""

    def __init__(
        self,
        grid_size: tuple[int, int],
        embed_dim: int,
        mode: str = "sincos",
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.embed_dim = embed_dim
        self.mode = mode
        grid_h, grid_w = grid_size

        if mode == "sincos":
            emb = build_2d_sincos_pos_embed(embed_dim, grid_h, grid_w)
            self.register_buffer("pos_embed", emb, persistent=True)
        elif mode == "learned":
            emb = torch.zeros(1, grid_h * grid_w, embed_dim)
            nn.init.trunc_normal_(emb, std=0.02)
            self.pos_embed = nn.Parameter(emb)
        else:
            raise ValueError(
                f"Unsupported positional embedding mode '{mode}'. Use 'sincos' or 'learned'."
            )

    def forward(self, target_grid_size: tuple[int, int] | None = None) -> torch.Tensor:
        """Return positional embeddings [1, N, D], interpolating if resolution changed."""
        if target_grid_size is None or target_grid_size == self.grid_size:
            return self.pos_embed
        if self.mode == "sincos":
            return build_2d_sincos_pos_embed(
                self.embed_dim, target_grid_size[0], target_grid_size[1]
            ).to(device=self.pos_embed.device, dtype=self.pos_embed.dtype)
        return interpolate_pos_embed(self.pos_embed, self.grid_size, target_grid_size)


def gather_positional_embeddings(
    pos_embed: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Gather patch positional embeddings at specified spatial indices.

    Args:
        pos_embed: [1, N, D] or [B, N, D].
        indices: [B, M] or [B, K, M] integer patch indices in [0, N).

    Returns:
        Gathered positional embeddings with shape [B, M, D] or [B, K, M, D].
    """
    if pos_embed.ndim != 3:
        raise ValueError(f"Expected 3D pos_embed [1|B, N, D], got {tuple(pos_embed.shape)}")
    _, n, d = pos_embed.shape
    b = indices.shape[0]
    if pos_embed.shape[0] == 1:
        pos_expanded = pos_embed.expand(b, n, d)
    elif pos_embed.shape[0] == b:
        pos_expanded = pos_embed
    else:
        raise ValueError(
            f"pos_embed batch ({pos_embed.shape[0]}) incompatible with indices batch ({b})"
        )

    if indices.ndim == 2:
        idx = indices.clamp(0, n - 1).unsqueeze(-1).expand(-1, -1, d)
        return torch.gather(pos_expanded, dim=1, index=idx)
    if indices.ndim == 3:
        _, k, m = indices.shape
        flat_idx = indices.reshape(b, k * m).clamp(0, n - 1).unsqueeze(-1).expand(-1, -1, d)
        gathered = torch.gather(pos_expanded, dim=1, index=flat_idx)
        return gathered.reshape(b, k, m, d)
    raise ValueError(f"Expected 2D or 3D indices, got shape {tuple(indices.shape)}")


def check_sincos_dim(embed_dim: int) -> bool:
    """Return True if embed_dim supports 2D sincos positional embeddings."""
    return embed_dim > 0 and embed_dim % 4 == 0 and math.isfinite(embed_dim)
