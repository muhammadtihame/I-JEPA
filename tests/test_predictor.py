"""Predictor shape and sequential-vs-vectorized equivalence tests."""

from __future__ import annotations

import torch

from jepa_lite.models.predictor import JEPAPredictor


def test_predictor_sequential_equals_vectorized() -> None:
    torch.manual_seed(0)
    pred = JEPAPredictor(
        grid_size=(8, 8),
        encoder_embed_dim=64,
        predictor_embed_dim=32,
        depth=2,
        num_heads=4,
    )
    pred.eval()

    ctx_emb = torch.randn(2, 16, 64)
    ctx_idx = torch.arange(16).unsqueeze(0).expand(2, -1)
    tgt_idx = torch.tensor(
        [
            [[20, 21, 28, 29], [40, 41, 48, 49], [50, 51, 58, 59]],
            [[22, 23, 30, 31], [42, 43, 50, 51], [52, 53, 60, 61]],
        ]
    )
    with torch.no_grad():
        out_seq = pred(ctx_emb, ctx_idx, tgt_idx, sequential=True)
        out_vec = pred(ctx_emb, ctx_idx, tgt_idx, sequential=False)

    assert out_seq.shape == (2, 3, 4, 64)
    assert out_vec.shape == (2, 3, 4, 64)
    assert torch.allclose(out_seq, out_vec, atol=1e-5)


def test_predictor_padding_does_not_affect_valid_outputs() -> None:
    torch.manual_seed(1)
    pred = JEPAPredictor(
        grid_size=(8, 8), encoder_embed_dim=32, predictor_embed_dim=16, depth=1, num_heads=4
    )
    pred.eval()

    ctx_emb = torch.randn(1, 5, 32)
    ctx_idx = torch.tensor([[0, 1, 2, 3, 0]])
    ctx_valid = torch.tensor([[True, True, True, True, False]])
    tgt_idx = torch.tensor([[[10, 11, 18, 0]]])
    tgt_valid = torch.tensor([[[True, True, True, False]]])

    with torch.no_grad():
        out_padded = pred(ctx_emb, ctx_idx, tgt_idx, ctx_valid, tgt_valid)
        out_clean = pred(ctx_emb[:, :4], ctx_idx[:, :4], tgt_idx[:, :, :3])

    assert torch.allclose(out_padded[:, :, :3], out_clean, atol=1e-5)
    assert torch.allclose(out_padded[:, :, 3], torch.zeros_like(out_padded[:, :, 3]))
