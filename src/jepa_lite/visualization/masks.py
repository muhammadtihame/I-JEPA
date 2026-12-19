"""Masking visualizations showing original image, visible context, target blocks, and overlay."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch

from jepa_lite.data.masking import MaskBatch
from jepa_lite.data.transforms import denormalize_image


def save_mask_visualization(
    image: torch.Tensor,
    masks: MaskBatch,
    sample_idx: int,
    patch_size: int,
    dataset: str = "cifar10",
    output_path: str | Path = "mask_viz.png",
    custom_mean: list[float] | None = None,
    custom_std: list[float] | None = None,
) -> Path:
    """Render a 5-panel visualization of JEPA spatial multi-block masking."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    img = denormalize_image(
        image.detach().cpu(),
        dataset=dataset,
        channels=image.shape[0],
        custom_mean=custom_mean,
        custom_std=custom_std,
    )
    img_np = img.permute(1, 2, 0).numpy()
    if img_np.shape[2] == 1:
        img_np = np.repeat(img_np, 3, axis=2)

    gh, gw = masks.grid_height, masks.grid_width
    ctx_coords = set(masks.context_coordinates[sample_idx])
    tgt_blocks = masks.target_coordinates[sample_idx]
    all_tgt_coords: set[tuple[int, int]] = set()
    for blk in tgt_blocks:
        all_tgt_coords.update(blk)

    ctx_img = np.full_like(img_np, 0.15)
    for r, c in ctx_coords:
        r0, r1 = r * patch_size, (r + 1) * patch_size
        c0, c1 = c * patch_size, (c + 1) * patch_size
        ctx_img[r0:r1, c0:c1] = img_np[r0:r1, c0:c1]

    tgt_img = np.full_like(img_np, 0.15)
    for r, c in all_tgt_coords:
        r0, r1 = r * patch_size, (r + 1) * patch_size
        c0, c1 = c * patch_size, (c + 1) * patch_size
        tgt_img[r0:r1, c0:c1] = img_np[r0:r1, c0:c1]

    removed_img = np.full_like(img_np, 0.15)
    for r in range(gh):
        for c in range(gw):
            if (r, c) not in ctx_coords:
                r0, r1 = r * patch_size, (r + 1) * patch_size
                c0, c1 = c * patch_size, (c + 1) * patch_size
                removed_img[r0:r1, c0:c1] = img_np[r0:r1, c0:c1]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    titles = [
        "Original + Grid",
        "Visible Context",
        "Target Blocks",
        "Removed Regions",
        "Combined Overlay",
    ]
    panels = [img_np, ctx_img, tgt_img, removed_img, img_np]

    cmap = plt.get_cmap("tab10")
    for ax, panel, title in zip(axes, panels, titles, strict=True):
        ax.imshow(panel, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    # Draw patch grid on original image
    for r in range(1, gh):
        axes[0].axhline(r * patch_size - 0.5, color="white", linewidth=0.5, alpha=0.5)
    for c in range(1, gw):
        axes[0].axvline(c * patch_size - 0.5, color="white", linewidth=0.5, alpha=0.5)

    # Overlay colored rectangles for context and each target block
    for r, c in ctx_coords:
        rect = mpatches.Rectangle(
            (c * patch_size - 0.5, r * patch_size - 0.5),
            patch_size,
            patch_size,
            linewidth=0,
            facecolor="#2ca02c",
            alpha=0.25,
        )
        axes[4].add_patch(rect)

    for k, blk in enumerate(tgt_blocks):
        color = cmap((k + 1) % 10)
        for r, c in blk:
            rect = mpatches.Rectangle(
                (c * patch_size - 0.5, r * patch_size - 0.5),
                patch_size,
                patch_size,
                linewidth=0.8,
                edgecolor=color,
                facecolor=color,
                alpha=0.45,
            )
            axes[4].add_patch(rect)
            axes[2].add_patch(
                mpatches.Rectangle(
                    (c * patch_size - 0.5, r * patch_size - 0.5),
                    patch_size,
                    patch_size,
                    linewidth=0.8,
                    edgecolor=color,
                    facecolor="none",
                )
            )

    fig.suptitle(
        f"JEPA Masking | Grid {gh}x{gw} | Context={len(ctx_coords)} | "
        f"Target blocks={len(tgt_blocks)} ({len(all_tgt_coords)} unique patches)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
