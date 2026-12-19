"""Patch embedding shape and validation tests."""

from __future__ import annotations

import pytest
import torch

from jepa_lite.models.patch_embedding import PatchEmbedding


def test_patch_embedding_shapes() -> None:
    pe = PatchEmbedding(image_size=32, patch_size=4, in_channels=3, embed_dim=64)
    x = torch.randn(2, 3, 32, 32)
    out = pe(x)
    assert out.shape == (2, 64, 64)

    # Batch size 1
    out1 = pe(torch.randn(1, 3, 32, 32))
    assert out1.shape == (1, 64, 64)


def test_patch_embedding_invalid_size() -> None:
    with pytest.raises(ValueError, match="divisible"):
        PatchEmbedding(image_size=30, patch_size=4)

    pe = PatchEmbedding(image_size=32, patch_size=4)
    with pytest.raises(ValueError, match="divisible"):
        pe(torch.randn(1, 3, 31, 32))

    with pytest.raises(ValueError, match="channels"):
        pe(torch.randn(1, 1, 32, 32))
