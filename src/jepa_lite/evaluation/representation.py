"""Representation quality and collapse-detection diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class CollapseThresholds:
    mean_variance_min: float = 1e-3
    effective_rank_ratio_min: float = 0.05
    pairwise_cosine_max: float = 0.95


def compute_effective_rank(embeddings: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute effective rank exp(H(p)) from normalized singular values of centered features."""
    if embeddings.ndim != 2:
        embeddings = embeddings.reshape(-1, embeddings.shape[-1])
    n, d = embeddings.shape
    if n < 2 or d < 1:
        return 0.0
    x = embeddings.detach().float()
    x = x - x.mean(dim=0, keepdim=True)
    if torch.allclose(x, torch.zeros_like(x), atol=1e-10):
        return 1.0
    try:
        s = torch.linalg.svdvals(x)
    except RuntimeError:
        return 0.0
    s_sum = s.sum()
    if not torch.isfinite(s_sum) or s_sum.item() <= eps:
        return 1.0
    p = (s / s_sum).clamp(min=eps)
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


def compute_embedding_stats(
    embeddings: torch.Tensor,
    prefix: str = "",
    near_constant_std: float = 1e-4,
    max_cosine_samples: int = 256,
) -> dict[str, float]:
    """Compute variance, norm, covariance, pairwise cosine similarity, and effective rank."""
    x = embeddings.detach().float().reshape(-1, embeddings.shape[-1])
    n, d = x.shape
    if n == 0 or d == 0:
        return {}

    norms = torch.linalg.vector_norm(x, dim=-1)
    mean_norm = float(norms.mean().item())

    if n < 2:
        stats = {
            "mean_norm": mean_norm,
            "mean_std": 0.0,
            "min_std": 0.0,
            "mean_variance": 0.0,
            "near_constant_frac": 1.0,
            "mean_pairwise_cosine": 0.0,
            "off_diag_cov_norm": 0.0,
            "effective_rank": 0.0,
            "effective_rank_ratio": 0.0,
        }
        return {f"{prefix}{k}": v for k, v in stats.items()}

    per_dim_var = x.var(dim=0, unbiased=False)
    per_dim_std = torch.sqrt(per_dim_var.clamp(min=0.0))
    mean_std = float(per_dim_std.mean().item())
    min_std = float(per_dim_std.min().item())
    mean_var = float(per_dim_var.mean().item())
    near_const = float((per_dim_std < near_constant_std).float().mean().item())

    # Subsample for pairwise cosine similarity to avoid O(N^2) blow-ups
    x_cos = x[:max_cosine_samples] if n > max_cosine_samples else x
    m = x_cos.shape[0]
    if m >= 2:
        normed = F.normalize(x_cos, p=2, dim=-1, eps=1e-8)
        sim = normed @ normed.T
        eye = torch.eye(m, device=sim.device, dtype=torch.bool)
        mean_cos = float(sim.masked_select(~eye).mean().item())
    else:
        mean_cos = 0.0

    centered = x - x.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(max(n - 1, 1))
    off_diag = cov - torch.diag(torch.diag(cov))
    off_diag_norm = float(torch.linalg.norm(off_diag, ord="fro").item() / max(d, 1))

    eff_rank = compute_effective_rank(x)
    max_possible_rank = float(max(1, min(n - 1, d)))
    eff_rank_ratio = eff_rank / max_possible_rank

    stats = {
        "mean_norm": mean_norm,
        "mean_std": mean_std,
        "min_std": min_std,
        "mean_variance": mean_var,
        "near_constant_frac": near_const,
        "mean_pairwise_cosine": mean_cos,
        "off_diag_cov_norm": off_diag_norm,
        "effective_rank": eff_rank,
        "effective_rank_ratio": eff_rank_ratio,
    }
    return {f"{prefix}{k}": v for k, v in stats.items()}


def detect_collapse_warnings(
    stats: dict[str, float],
    thresholds: CollapseThresholds | None = None,
    prefix: str = "",
) -> list[str]:
    """Check representation metrics against collapse thresholds and return warnings."""
    th = thresholds or CollapseThresholds()
    warnings: list[str] = []
    var_key = f"{prefix}mean_variance"
    rank_key = f"{prefix}effective_rank_ratio"
    cos_key = f"{prefix}mean_pairwise_cosine"

    if var_key in stats and stats[var_key] < th.mean_variance_min:
        warnings.append(
            f"Low representation variance ({stats[var_key]:.6e} < {th.mean_variance_min:.6e})"
        )
    if rank_key in stats and stats[rank_key] < th.effective_rank_ratio_min:
        warnings.append(
            f"Low effective rank ratio ({stats[rank_key]:.4f} < {th.effective_rank_ratio_min:.4f})"
        )
    if cos_key in stats and stats[cos_key] > th.pairwise_cosine_max:
        warnings.append(
            f"High pairwise cosine similarity ({stats[cos_key]:.4f} > {th.pairwise_cosine_max:.4f})"
        )
    return warnings


@torch.no_grad()
def analyze_model_representations(
    model: Any,
    dataloader: Any,
    device: torch.device,
    max_samples: int = 4096,
    encoder_source: str = "target",
    pool: str = "mean",
    thresholds: CollapseThresholds | None = None,
    include_tokens: bool = True,
) -> dict[str, Any]:
    """Compute image-level and token-level diagnostics on a held-out sample of images."""
    was_training = model.training
    model.eval()

    encoder = model.get_encoder(encoder_source)
    img_embs: list[torch.Tensor] = []
    tok_embs: list[torch.Tensor] = []
    seen = 0

    for batch in dataloader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        images = images.to(device)
        tokens = encoder(images)  # [B, N, D]
        pooled = (
            tokens[:, 0, :] if (pool == "cls" and encoder.use_cls_token) else tokens.mean(dim=1)
        )
        img_embs.append(pooled.cpu())
        if include_tokens:
            tok_embs.append(tokens.reshape(-1, tokens.shape[-1]).cpu())
        seen += images.shape[0]
        if seen >= max_samples:
            break

    if was_training:
        model.train()

    if not img_embs:
        return {"stats": {}, "warnings": ["No samples available for representation diagnostics."]}

    image_matrix = torch.cat(img_embs, dim=0)[:max_samples]

    stats: dict[str, float] = {}
    stats.update(compute_embedding_stats(image_matrix, prefix="image_"))
    if include_tokens:
        token_matrix = torch.cat(tok_embs, dim=0)[: max_samples * 16]
        stats.update(compute_embedding_stats(token_matrix, prefix="token_"))
    warnings = detect_collapse_warnings(stats, thresholds=thresholds, prefix="image_")
    return {
        "num_samples": int(image_matrix.shape[0]),
        "encoder_source": encoder_source,
        "stats": stats,
        "warnings": warnings,
    }
