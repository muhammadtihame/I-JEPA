"""Latent-space prediction losses and optional VICReg-inspired regularizers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_lite.config import LossConfig, RegularizationConfig


@dataclass
class LossOutput:
    """Breakdown of loss components returned by JEPALoss."""

    total: torch.Tensor
    prediction: torch.Tensor
    variance: torch.Tensor
    covariance: torch.Tensor
    cosine_similarity: torch.Tensor


def variance_regularization(
    z: torch.Tensor, target_std: float = 1.0, eps: float = 1e-4
) -> torch.Tensor:
    """VICReg-inspired hinge loss encouraging per-dimension std >= target_std."""
    flat = z.reshape(-1, z.shape[-1])
    if flat.shape[0] < 2:
        return z.new_zeros(())
    std = torch.sqrt(flat.var(dim=0, unbiased=False) + eps)
    return F.relu(target_std - std).mean()


def covariance_regularization(z: torch.Tensor) -> torch.Tensor:
    """VICReg-inspired off-diagonal covariance penalty discouraging feature correlation."""
    flat = z.reshape(-1, z.shape[-1])
    n, d = flat.shape
    if n < 2 or d < 2:
        return z.new_zeros(())
    centered = flat - flat.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / float(n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    return (off_diag**2).sum() / float(d)


class JEPALoss(nn.Module):
    """Representation-space prediction loss with masking and optional regularization.

    Target embeddings are always detached before computing loss so gradients
    cannot propagate into the target encoder even if called directly.
    """

    def __init__(
        self,
        name: str = "smooth_l1",
        beta: float = 1.0,
        reduction_mode: str = "block_mean",
        variance_weight: float = 0.0,
        covariance_weight: float = 0.0,
        variance_target: float = 1.0,
    ) -> None:
        super().__init__()
        if name not in {"smooth_l1", "cosine", "mse"}:
            raise ValueError(f"Unsupported loss '{name}'. Use 'smooth_l1', 'cosine', or 'mse'.")
        if beta <= 0:
            raise ValueError("beta must be positive")
        if reduction_mode not in {"block_mean", "token_mean"}:
            raise ValueError("reduction_mode must be 'block_mean' or 'token_mean'")
        self.name = name
        self.beta = float(beta)
        self.reduction_mode = reduction_mode
        self.variance_weight = float(variance_weight)
        self.covariance_weight = float(covariance_weight)
        self.variance_target = float(variance_target)

    @classmethod
    def from_config(
        cls,
        loss_cfg: LossConfig,
        reg_cfg: RegularizationConfig | None = None,
    ) -> JEPALoss:
        return cls(
            name=loss_cfg.name,
            beta=loss_cfg.beta,
            reduction_mode=loss_cfg.reduction_mode,
            variance_weight=reg_cfg.variance_weight if reg_cfg else 0.0,
            covariance_weight=reg_cfg.covariance_weight if reg_cfg else 0.0,
            variance_target=reg_cfg.variance_target if reg_cfg else 1.0,
        )

    def _per_token_distance(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute distance per token returning shape [B, K, Nt]."""
        if self.name == "smooth_l1":
            dist = F.smooth_l1_loss(pred, target, beta=self.beta, reduction="none")
            return dist.mean(dim=-1)
        if self.name == "mse":
            dist = (pred - target) ** 2
            return dist.mean(dim=-1)
        if self.name == "cosine":
            cos = F.cosine_similarity(pred, target, dim=-1, eps=1e-8)
            return 1.0 - cos
        raise ValueError(f"Unsupported loss '{self.name}'")

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        context_embeddings: torch.Tensor | None = None,
    ) -> LossOutput:
        """Compute masked representation loss.

        Args:
            predicted: [B, K, Nt, D] predicted target latents.
            target: [B, K, Nt, D] target encoder latents (detached internally).
            valid_mask: Optional [B, K, Nt] bool mask (True=valid, False=padding).
            context_embeddings: Optional [B, Nc, D] for optional variance/covariance reg.
        """
        if predicted.shape != target.shape:
            raise ValueError(
                f"predicted shape {tuple(predicted.shape)} != target shape {tuple(target.shape)}"
            )
        tgt = target.detach()
        per_token = self._per_token_distance(predicted, tgt)  # [B, K, Nt]

        with torch.no_grad():
            cos_tok = F.cosine_similarity(predicted.detach(), tgt, dim=-1, eps=1e-8)

        if valid_mask is not None:
            mask_f = valid_mask.to(per_token.dtype)
            if mask_f.shape != per_token.shape:
                raise ValueError(
                    f"valid_mask shape {tuple(mask_f.shape)} != {tuple(per_token.shape)}"
                )
            total_valid = mask_f.sum()
            if total_valid.item() == 0:
                raise ValueError("Cannot compute loss: valid_mask contains zero valid tokens")

            if self.reduction_mode == "token_mean":
                pred_loss = (per_token * mask_f).sum() / total_valid
            else:
                # Equal weighting across target blocks
                block_counts = mask_f.sum(dim=(0, 2))  # [K]
                block_sums = (per_token * mask_f).sum(dim=(0, 2))  # [K]
                active = block_counts > 0
                block_means = block_sums[active] / block_counts[active]
                pred_loss = block_means.mean()

            cos_sim = (cos_tok * mask_f).sum() / total_valid
        else:
            if self.reduction_mode == "token_mean":
                pred_loss = per_token.mean()
            else:
                pred_loss = per_token.mean(dim=(0, 2)).mean()
            cos_sim = cos_tok.mean()

        var_loss = predicted.new_zeros(())
        cov_loss = predicted.new_zeros(())
        if self.variance_weight > 0.0 or self.covariance_weight > 0.0:
            reg_src = context_embeddings if context_embeddings is not None else predicted
            if self.variance_weight > 0.0:
                var_loss = variance_regularization(reg_src, target_std=self.variance_target)
            if self.covariance_weight > 0.0:
                cov_loss = covariance_regularization(reg_src)

        total = pred_loss + self.variance_weight * var_loss + self.covariance_weight * cov_loss
        return LossOutput(
            total=total,
            prediction=pred_loss,
            variance=var_loss,
            covariance=cov_loss,
            cosine_similarity=cos_sim.detach(),
        )
