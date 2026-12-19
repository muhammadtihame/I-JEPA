"""No-gradient validation loop with reproducible masks and collapse diagnostics."""

from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader

from jepa_lite.config import JEPAConfig
from jepa_lite.data.masking import build_mask_generator
from jepa_lite.evaluation.representation import (
    CollapseThresholds,
    compute_embedding_stats,
    detect_collapse_warnings,
)
from jepa_lite.models.jepa import JEPAModel
from jepa_lite.training.losses import JEPALoss
from jepa_lite.training.metrics import AverageMeterGroup
from jepa_lite.utils.device import autocast_context


@torch.no_grad()
def run_validation(
    model: JEPAModel,
    val_loader: DataLoader[Any],
    loss_fn: JEPALoss,
    config: JEPAConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate prediction loss, cosine similarity, and representation health on val set."""
    was_training = model.training
    model.eval()

    # Deterministic mask generator so validation metrics are directly comparable across epochs.
    mask_gen = build_mask_generator(
        config.masking,
        grid_size=model.grid_size,
        seed=config.project.seed + 9999,
    )

    meters = AverageMeterGroup()
    pred_chunks: list[torch.Tensor] = []
    tgt_chunks: list[torch.Tensor] = []
    ctx_chunks: list[torch.Tensor] = []
    img_chunks: list[torch.Tensor] = []
    seen = 0
    max_diag = config.evaluation.collapse_num_samples

    for batch_idx, batch in enumerate(val_loader):
        if (
            config.training.max_val_batches is not None
            and batch_idx >= config.training.max_val_batches
        ):
            break
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device)
        b = images.shape[0]
        masks = mask_gen.sample(b, device=device)

        with autocast_context(device, config.device.precision):
            out = model(
                images,
                context_indices=masks.context_indices,
                target_indices=masks.target_indices,
                context_valid_mask=masks.context_valid_mask,
                target_valid_mask=masks.target_valid_mask,
            )
            loss_out = loss_fn(
                out.predicted_embeddings,
                out.target_embeddings,
                valid_mask=masks.target_valid_mask,
                context_embeddings=out.context_embeddings,
            )

        meters.update(
            {
                "val_loss": float(loss_out.total.item()),
                "val_prediction_loss": float(loss_out.prediction.item()),
                "val_cosine_similarity": float(loss_out.cosine_similarity.item()),
                "val_context_tokens": float(
                    masks.context_valid_mask.sum(dim=1).float().mean().item()
                ),
                "val_target_tokens": float(
                    masks.target_valid_mask.sum(dim=(1, 2)).float().mean().item()
                ),
            },
            n=float(b),
        )

        if config.evaluation.collapse_diagnostics and seen < max_diag:
            valid_t = masks.target_valid_mask
            pred_chunks.append(out.predicted_embeddings[valid_t].detach().cpu())
            tgt_chunks.append(out.target_embeddings[valid_t].detach().cpu())
            valid_c = masks.context_valid_mask
            ctx_chunks.append(out.context_embeddings[valid_c].detach().cpu())
            full_img = model.encode(
                images, pool=config.model.pool, source=config.evaluation.encoder_source
            )
            img_chunks.append(full_img.detach().cpu())
            seen += b

    metrics: dict[str, Any] = meters.averages()
    warnings: list[str] = []

    if config.evaluation.collapse_diagnostics and img_chunks:
        img_mat = torch.cat(img_chunks, dim=0)[:max_diag]
        pred_mat = torch.cat(pred_chunks, dim=0)[: max_diag * 16]
        tgt_mat = torch.cat(tgt_chunks, dim=0)[: max_diag * 16]
        ctx_mat = torch.cat(ctx_chunks, dim=0)[: max_diag * 16]

        img_stats = compute_embedding_stats(img_mat, prefix="val_image_")
        pred_stats = compute_embedding_stats(pred_mat, prefix="val_pred_")
        tgt_stats = compute_embedding_stats(tgt_mat, prefix="val_target_")
        ctx_stats = compute_embedding_stats(ctx_mat, prefix="val_context_")
        metrics.update(img_stats)
        metrics.update(pred_stats)
        metrics.update(tgt_stats)
        metrics.update(ctx_stats)

        # Convenient top-level aliases for plotting / summaries
        metrics["val_feature_variance"] = img_stats.get("val_image_mean_variance", 0.0)
        metrics["val_effective_rank"] = img_stats.get("val_image_effective_rank", 0.0)

        thresholds = CollapseThresholds(
            mean_variance_min=config.evaluation.collapse_variance_threshold,
            effective_rank_ratio_min=config.evaluation.collapse_effective_rank_ratio_threshold,
            pairwise_cosine_max=config.evaluation.collapse_cosine_threshold,
        )
        warnings = detect_collapse_warnings(img_stats, thresholds=thresholds, prefix="val_image_")

    if was_training:
        model.train()

    return {"metrics": metrics, "warnings": warnings}
