"""Predicted vs. target latent representation heatmaps and per-patch cosine error maps."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from jepa_lite.data.masking import MaskBatch


def plot_latent_prediction_comparison(
    predicted: torch.Tensor,
    target: torch.Tensor,
    masks: MaskBatch,
    output_path: str | Path,
    sample_idx: int = 0,
    block_idx: int = 0,
) -> Path:
    """Plot predicted vs. actual target latent vectors (NOT reconstructed images) and error."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    valid = masks.target_valid_mask[sample_idx, block_idx].detach().cpu()
    pred_blk = predicted[sample_idx, block_idx].detach().cpu()[valid]  # [Nt_valid, D]
    tgt_blk = target[sample_idx, block_idx].detach().cpu()[valid]  # [Nt_valid, D]

    cos_tok = F.cosine_similarity(pred_blk, tgt_blk, dim=-1, eps=1e-8).numpy()
    pred_np = pred_blk.numpy()
    tgt_np = tgt_blk.numpy()
    diff_np = np.abs(pred_np - tgt_np)

    vmin = float(min(pred_np.min(), tgt_np.min()))
    vmax = float(max(pred_np.max(), tgt_np.max()))

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    im0 = axes[0].imshow(pred_np, aspect="auto", cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[0].set_title("Predicted Latents")
    axes[0].set_xlabel("Embedding Dim")
    axes[0].set_ylabel("Target Patch Token")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(tgt_np, aspect="auto", cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[1].set_title("Target Latents (Stop-Grad)")
    axes[1].set_xlabel("Embedding Dim")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(diff_np, aspect="auto", cmap="magma")
    axes[2].set_title("|Predicted - Target|")
    axes[2].set_xlabel("Embedding Dim")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].bar(np.arange(len(cos_tok)), cos_tok, color="#2ca02c")
    axes[3].set_ylim(-1.0, 1.0)
    axes[3].axhline(float(cos_tok.mean()), color="black", linestyle="--", linewidth=1.0)
    axes[3].set_title(f"Token Cosine Sim\n(mean={cos_tok.mean():.3f})")
    axes[3].set_xlabel("Target Patch Token")
    axes[3].set_ylabel("Cosine Similarity")

    fig.suptitle(
        f"Latent-Space Prediction Comparison (Block {block_idx}) — Not Pixel Reconstruction",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
