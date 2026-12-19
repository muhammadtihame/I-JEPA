"""Embedding PCA projection, confusion matrix, and retrieval grid visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _pca_2d(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D PCA via SVD using NumPy only (no extra dependencies)."""
    centered = features - features.mean(axis=0, keepdims=True)
    if centered.shape[0] < 2:
        return np.zeros((centered.shape[0], 2)), np.zeros(2)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    comps = vt[:2] if vt.shape[0] >= 2 else np.vstack([vt, np.zeros((1, vt.shape[1]))])
    proj = centered @ comps.T
    var = s**2
    total_var = float(var.sum())
    ratio = (var[:2] / total_var) if total_var > 0 else np.zeros(2)
    return proj, ratio


def plot_embeddings_pca(
    features: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray | None,
    output_path: str | Path,
    title: str = "JEPA Embedding PCA Projection",
    method: str = "pca",
) -> Path:
    """Plot 2D embedding projection (PCA default; optional t-SNE if scikit-learn installed)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    x = (
        features.detach().cpu().numpy()
        if isinstance(features, torch.Tensor)
        else np.asarray(features)
    )
    y = None
    if labels is not None:
        y = (
            labels.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor)
            else np.asarray(labels)
        )

    if method == "tsne":
        from sklearn.manifold import TSNE

        perplexity = min(30.0, max(2.0, float(x.shape[0] - 1) / 3.0))
        proj = TSNE(n_components=2, perplexity=perplexity, random_state=42).fit_transform(x)
        xlabel, ylabel = "t-SNE 1", "t-SNE 2"
    elif method == "pca":
        proj, ratio = _pca_2d(x)
        xlabel = f"PC1 ({ratio[0] * 100:.1f}% var)"
        ylabel = f"PC2 ({ratio[1] * 100:.1f}% var)"
    else:
        raise ValueError(
            f"Unsupported embedding projection method '{method}'. Use 'pca' or 'tsne'."
        )

    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    if y is not None and (y >= 0).any():
        classes = sorted(set(int(c) for c in y if c >= 0))
        cmap = plt.get_cmap("tab10")
        for idx, cls_id in enumerate(classes):
            mask = y == cls_id
            ax.scatter(
                proj[mask, 0],
                proj[mask, 1],
                s=18,
                alpha=0.75,
                color=cmap(idx % 10),
                label=f"Class {cls_id}",
            )
        if len(classes) <= 12:
            ax.legend(fontsize=8, markerscale=1.2, loc="best")
    else:
        ax.scatter(proj[:, 0], proj[:, 1], s=18, alpha=0.75, color="#1f77b4")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrix(
    confusion_matrix: list[list[int]] | np.ndarray,
    output_path: str | Path,
    title: str = "Linear Probe Confusion Matrix",
) -> Path:
    """Render confusion matrix heatmap from evaluation results."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(confusion_matrix, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    n = cm.shape[0]
    if n <= 12:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        for i in range(n):
            for j in range(n):
                val = int(cm[i, j])
                color = "white" if norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_retrieval_grid(
    query_images: list[np.ndarray],
    neighbor_images: list[list[np.ndarray]],
    similarities: list[list[float]],
    output_path: str | Path,
    title: str = "Nearest-Neighbor Embedding Retrieval",
) -> Path:
    """Save a grid with query images in column 0 and top-k retrieved neighbors."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = len(query_images)
    cols = 1 + (len(neighbor_images[0]) if neighbor_images else 0)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.0, rows * 2.1), squeeze=False)
    for r in range(rows):
        axes[r, 0].imshow(query_images[r])
        axes[r, 0].set_title("Query", fontsize=8)
        axes[r, 0].axis("off")
        for c in range(cols - 1):
            axes[r, c + 1].imshow(neighbor_images[r][c])
            axes[r, c + 1].set_title(f"NN{c + 1} ({similarities[r][c]:.2f})", fontsize=8)
            axes[r, c + 1].axis("off")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
