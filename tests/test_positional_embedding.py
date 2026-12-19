"""Positional embedding construction, gathering, and interpolation tests."""

from __future__ import annotations

import pytest
import torch

from jepa_lite.models.positional_embedding import (
    PositionalEmbedding2D,
    build_2d_sincos_pos_embed,
    gather_positional_embeddings,
    interpolate_pos_embed,
)


def test_sincos_pos_embed_shape_and_uniqueness() -> None:
    pos = build_2d_sincos_pos_embed(embed_dim=64, grid_h=8, grid_w=8)
    assert pos.shape == (1, 64, 64)
    assert not torch.allclose(pos[0, 0], pos[0, 1])
    assert not torch.allclose(pos[0, 0], pos[0, 8])


def test_sincos_invalid_dim() -> None:
    with pytest.raises(ValueError, match="divisible by 4"):
        build_2d_sincos_pos_embed(embed_dim=30, grid_h=4, grid_w=4)


def test_gather_preserves_original_spatial_positions() -> None:
    pos = PositionalEmbedding2D((4, 4), embed_dim=32, mode="sincos")()
    idx = torch.tensor([[0, 5, 15]])
    gathered = gather_positional_embeddings(pos, idx)
    assert gathered.shape == (1, 3, 32)
    assert torch.allclose(gathered[0, 0], pos[0, 0])
    assert torch.allclose(gathered[0, 1], pos[0, 5])
    assert torch.allclose(gathered[0, 2], pos[0, 15])


def test_learned_pos_embed_interpolation() -> None:
    pe = PositionalEmbedding2D((4, 4), embed_dim=32, mode="learned")
    out = pe(target_grid_size=(8, 8))
    assert out.shape == (1, 64, 32)
    manual = interpolate_pos_embed(pe.pos_embed, (4, 4), (8, 8))
    assert torch.allclose(out, manual)
