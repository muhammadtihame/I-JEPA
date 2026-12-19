"""Multi-block and random masking correctness tests."""

from __future__ import annotations

import pytest
import torch

from jepa_lite.data.masking import MultiBlockMaskGenerator, RandomMaskGenerator


def test_multiblock_disjoint_and_in_bounds() -> None:
    gen = MultiBlockMaskGenerator(
        grid_size=(8, 8),
        num_target_blocks=4,
        target_scale=(0.15, 0.20),
        context_scale=(0.85, 1.0),
        min_context_tokens=8,
        min_target_tokens=4,
        seed=42,
    )
    batch = gen.sample(batch_size=8)
    assert batch.context_indices.shape[0] == 8
    assert batch.target_indices.shape[:2] == (8, 4)

    for i in range(8):
        ctx = set(batch.context_indices[i][batch.context_valid_mask[i]].tolist())
        assert len(ctx) >= 8
        assert all(0 <= idx < 64 for idx in ctx)
        for k in range(4):
            tgt = set(batch.target_indices[i, k][batch.target_valid_mask[i, k]].tolist())
            assert len(tgt) >= 4
            assert all(0 <= idx < 64 for idx in tgt)
            assert ctx.isdisjoint(tgt), "Context and target must NEVER overlap"


def test_multiblock_reproducible_and_non_square_grid() -> None:
    gen = MultiBlockMaskGenerator(
        grid_size=(6, 10),
        num_target_blocks=2,
        target_scale=(0.15, 0.25),
        min_context_tokens=8,
        min_target_tokens=4,
        seed=7,
    )
    a = gen.sample(4, seed=123)
    b = gen.sample(4, seed=123)
    c = gen.sample(4, seed=456)
    assert torch.equal(a.context_indices, b.context_indices)
    assert torch.equal(a.target_indices, b.target_indices)
    assert not (
        torch.equal(a.context_indices, c.context_indices)
        and torch.equal(a.target_indices, c.target_indices)
    )


def test_multiblock_impossible_config_raises() -> None:
    with pytest.raises(ValueError, match="Impossible"):
        MultiBlockMaskGenerator(
            grid_size=(4, 4),
            num_target_blocks=4,
            allow_target_overlap=False,
            min_context_tokens=8,
            min_target_tokens=4,
        )


def test_random_mask_generator_disjoint() -> None:
    gen = RandomMaskGenerator(grid_size=(8, 8), num_target_blocks=2, mask_ratio=0.5, seed=99)
    batch = gen.sample(4)
    for i in range(4):
        ctx = set(batch.context_indices[i][batch.context_valid_mask[i]].tolist())
        for k in range(2):
            tgt = set(batch.target_indices[i, k][batch.target_valid_mask[i, k]].tolist())
            assert ctx.isdisjoint(tgt)
