"""ViT encoder shape and behavior tests."""

from __future__ import annotations

import pytest
import torch

from jepa_lite.models.encoder import ViTEncoder


def test_encoder_full_and_masked_shapes() -> None:
    enc = ViTEncoder(image_size=32, patch_size=4, embed_dim=64, depth=2, num_heads=4)
    x = torch.randn(3, 3, 32, 32)
    full = enc(x)
    assert full.shape == (3, 64, 64)

    idx = torch.arange(12).unsqueeze(0).expand(3, -1)
    masked = enc(x, indices=idx)
    assert masked.shape == (3, 12, 64)

    pooled = enc.encode_pooled(x, pool="mean")
    assert pooled.shape == (3, 64)


def test_encoder_cls_token_and_resolution_change() -> None:
    enc = ViTEncoder(
        image_size=32, patch_size=4, embed_dim=64, depth=2, num_heads=4, use_cls_token=True
    )
    x = torch.randn(2, 3, 32, 32)
    cls_vec = enc.encode_pooled(x, pool="cls")
    assert cls_vec.shape == (2, 64)

    # Higher resolution supported via pos embedding interpolation
    x_big = torch.randn(1, 3, 48, 48)
    tokens_big = enc(x_big)
    assert tokens_big.shape == (1, 144, 64)


def test_encoder_out_of_bounds_index_raises() -> None:
    enc = ViTEncoder(image_size=32, patch_size=4, embed_dim=64, depth=1, num_heads=4)
    x = torch.randn(1, 3, 32, 32)
    with pytest.raises(ValueError, match="out of bounds"):
        enc(x, indices=torch.tensor([[0, 64]]))
