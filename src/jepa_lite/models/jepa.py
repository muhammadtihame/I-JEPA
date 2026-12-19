"""Main JEPA model combining context encoder, frozen EMA target encoder, and predictor."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_lite.config import JEPAConfig, config_from_dict
from jepa_lite.models.ema import copy_parameters_and_buffers
from jepa_lite.models.encoder import ViTEncoder
from jepa_lite.models.predictor import JEPAPredictor


@dataclass
class JEPAForwardOutput:
    """Structured output from a JEPA training/validation forward pass."""

    predicted_embeddings: torch.Tensor  # [B, K, Nt, D]
    target_embeddings: torch.Tensor  # [B, K, Nt, D] (detached, normalized if configured)
    context_embeddings: torch.Tensor  # [B, Nc, D]
    raw_target_embeddings: torch.Tensor  # [B, K, Nt, D] (detached, pre-normalization)


def normalize_target_embeddings(tokens: torch.Tensor, mode: str) -> torch.Tensor:
    """Apply configured per-token feature normalization to target representations."""
    if mode == "layer_norm":
        return F.layer_norm(tokens, (tokens.shape[-1],))
    if mode == "l2":
        return F.normalize(tokens, p=2, dim=-1)
    if mode == "none":
        return tokens
    raise ValueError(
        f"Unsupported target normalization '{mode}'. Expected 'layer_norm', 'l2', or 'none'."
    )


class JEPAModel(nn.Module):
    """Joint Embedding Predictive Architecture (image-based, I-JEPA inspired).

    Key invariants:
    - ``target_encoder`` is initialized as an exact deep copy of ``context_encoder``.
    - All ``target_encoder`` parameters have ``requires_grad = False``.
    - Calling ``model.train()`` keeps ``target_encoder`` in ``eval()`` mode.
    - ``target_encoder`` always runs under ``torch.no_grad()``.
    - The predictor never receives target pixels or target encoder embeddings.
    """

    def __init__(
        self,
        context_encoder: ViTEncoder,
        predictor: JEPAPredictor,
        target_normalization: str = "layer_norm",
        default_pool: str = "mean",
    ) -> None:
        super().__init__()
        self.context_encoder = context_encoder
        self.target_encoder = copy.deepcopy(context_encoder)
        self.predictor = predictor
        self.target_normalization = target_normalization
        self.default_pool = default_pool

        self.image_size = context_encoder.image_size
        self.patch_size = context_encoder.patch_size
        self.grid_size = context_encoder.grid_size
        self.num_patches = context_encoder.num_patches

        # Ensure exact copy and permanently freeze target encoder from autograd.
        copy_parameters_and_buffers(self.context_encoder, self.target_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()

    def train(self, mode: bool = True) -> JEPAModel:
        """Override train() so target_encoder always stays in eval() mode."""
        super().train(mode)
        self.target_encoder.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return strictly context encoder and predictor parameters."""
        params: list[nn.Parameter] = []
        params.extend(self.context_encoder.parameters())
        params.extend(self.predictor.parameters())
        return params

    @classmethod
    def from_config(cls, config: JEPAConfig) -> JEPAModel:
        """Instantiate a JEPAModel from a validated JEPAConfig."""
        config.validate()
        encoder = ViTEncoder(
            image_size=config.data.image_size,
            patch_size=config.model.patch_size,
            in_channels=config.data.channels,
            embed_dim=config.model.embed_dim,
            depth=config.model.depth,
            num_heads=config.model.num_heads,
            mlp_ratio=config.model.mlp_ratio,
            qkv_bias=config.model.qkv_bias,
            dropout=config.model.dropout,
            attention_dropout=config.model.attention_dropout,
            drop_path=config.model.drop_path,
            positional_embedding=config.model.positional_embedding,
            use_cls_token=config.model.use_cls_token,
            layer_norm_eps=config.model.layer_norm_eps,
            activation_checkpointing=config.model.activation_checkpointing,
        )
        predictor = JEPAPredictor(
            grid_size=encoder.grid_size,
            encoder_embed_dim=config.model.embed_dim,
            predictor_embed_dim=config.predictor.embed_dim,
            depth=config.predictor.depth,
            num_heads=config.predictor.num_heads,
            mlp_ratio=config.predictor.mlp_ratio,
            qkv_bias=config.predictor.qkv_bias,
            dropout=config.predictor.dropout,
            attention_dropout=config.predictor.attention_dropout,
            drop_path=config.predictor.drop_path,
            positional_embedding=config.model.positional_embedding,
            layer_norm_eps=config.predictor.layer_norm_eps,
            sequential_blocks=config.predictor.sequential_blocks,
        )
        return cls(
            context_encoder=encoder,
            predictor=predictor,
            target_normalization=config.loss.target_normalization,
            default_pool=config.model.pool,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> JEPAModel:
        """Load a JEPAModel from a training checkpoint or model-only export."""
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        if "config" not in ckpt:
            raise ValueError(f"Checkpoint {checkpoint_path} is missing 'config' metadata.")
        cfg = (
            config_from_dict(ckpt["config"]) if isinstance(ckpt["config"], dict) else ckpt["config"]
        )
        model = cls.from_config(cfg)
        if "context_encoder_state" in ckpt:
            model.context_encoder.load_state_dict(ckpt["context_encoder_state"])
            model.target_encoder.load_state_dict(ckpt["target_encoder_state"])
            model.predictor.load_state_dict(ckpt["predictor_state"])
        elif "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        else:
            raise ValueError(f"Checkpoint {checkpoint_path} has no recognized model weights.")
        for p in model.target_encoder.parameters():
            p.requires_grad_(False)
        model.target_encoder.eval()
        model.to(device)
        return model

    def get_encoder(self, source: str = "target") -> ViTEncoder:
        """Return either the EMA target encoder or the online context encoder."""
        if source == "target":
            return self.target_encoder
        if source == "context":
            return self.context_encoder
        raise ValueError(f"Unknown encoder source '{source}'. Use 'target' or 'context'.")

    def encode(
        self,
        images: torch.Tensor,
        pool: str | None = "mean",
        source: str = "target",
    ) -> torch.Tensor:
        """Encode full images into patch tokens [B, N, D] or pooled vectors [B, D]."""
        encoder = self.get_encoder(source)
        if pool is None:
            out: torch.Tensor = encoder(images)
            return out
        return encoder.encode_pooled(images, pool=pool)

    def encode_context(
        self,
        images: torch.Tensor,
        context_indices: torch.Tensor,
        context_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode only visible context patches [B, Nc, D]."""
        out: torch.Tensor = self.context_encoder(
            images, indices=context_indices, valid_mask=context_valid_mask
        )
        return out

    @torch.no_grad()
    def encode_targets(
        self,
        images: torch.Tensor,
        target_indices: torch.Tensor,
        target_valid_mask: torch.Tensor | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Encode full image with target encoder and gather target blocks [B, K, Nt, D]."""
        self.target_encoder.eval()
        full_tokens = self.target_encoder(images)  # [B, N, D]
        b, n, d = full_tokens.shape
        _, k, nt = target_indices.shape
        if (target_indices < 0).any() or (target_indices >= n).any():
            raise ValueError(f"target_indices out of bounds for N={n}")

        flat_idx = target_indices.reshape(b, k * nt).unsqueeze(-1).expand(-1, -1, d)
        gathered = torch.gather(full_tokens, dim=1, index=flat_idx).reshape(b, k, nt, d)
        if normalize:
            gathered = normalize_target_embeddings(gathered, self.target_normalization)
        if target_valid_mask is not None:
            gathered = gathered * target_valid_mask.unsqueeze(-1).to(gathered.dtype)
        return gathered.detach()

    def predict(
        self,
        images: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        context_valid_mask: torch.Tensor | None = None,
        target_valid_mask: torch.Tensor | None = None,
        sequential: bool | None = None,
    ) -> torch.Tensor:
        """Predict target latent embeddings without invoking the target encoder."""
        _, _, h, w = images.shape
        grid_size = (h // self.patch_size, w // self.patch_size)
        ctx_emb = self.encode_context(images, context_indices, context_valid_mask)
        pred: torch.Tensor = self.predictor(
            context_embeddings=ctx_emb,
            context_indices=context_indices,
            target_indices=target_indices,
            context_valid_mask=context_valid_mask,
            target_valid_mask=target_valid_mask,
            grid_size=grid_size,
            sequential=sequential,
        )
        return pred

    def forward(
        self,
        images: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        context_valid_mask: torch.Tensor | None = None,
        target_valid_mask: torch.Tensor | None = None,
        sequential: bool | None = None,
    ) -> JEPAForwardOutput:
        """Run full JEPA forward pass returning predicted and stop-grad target latents."""
        _, _, h, w = images.shape
        grid_size = (h // self.patch_size, w // self.patch_size)

        # 1. Context branch (visible patches only; gradients flow here)
        ctx_emb = self.encode_context(images, context_indices, context_valid_mask)

        # 2. Predictor branch (context latents + pos embeds + mask tokens + target pos embeds)
        pred_emb = self.predictor(
            context_embeddings=ctx_emb,
            context_indices=context_indices,
            target_indices=target_indices,
            context_valid_mask=context_valid_mask,
            target_valid_mask=target_valid_mask,
            grid_size=grid_size,
            sequential=sequential,
        )

        # 3. Target branch (full image, no gradients, eval mode)
        with torch.no_grad():
            self.target_encoder.eval()
            full_tgt = self.target_encoder(images)
            b, n, d = full_tgt.shape
            _, k, nt = target_indices.shape
            if (target_indices < 0).any() or (target_indices >= n).any():
                raise ValueError(f"target_indices out of bounds for N={n}")
            flat_idx = target_indices.reshape(b, k * nt).unsqueeze(-1).expand(-1, -1, d)
            raw_tgt = torch.gather(full_tgt, dim=1, index=flat_idx).reshape(b, k, nt, d)
            norm_tgt = normalize_target_embeddings(raw_tgt, self.target_normalization)
            if target_valid_mask is not None:
                m = target_valid_mask.unsqueeze(-1).to(norm_tgt.dtype)
                norm_tgt = norm_tgt * m
                raw_tgt = raw_tgt * m
            raw_tgt = raw_tgt.detach()
            norm_tgt = norm_tgt.detach()

        return JEPAForwardOutput(
            predicted_embeddings=pred_emb,
            target_embeddings=norm_tgt,
            context_embeddings=ctx_emb,
            raw_target_embeddings=raw_tgt,
        )

    def __repr__(self) -> str:
        ctx_p = sum(p.numel() for p in self.context_encoder.parameters())
        pred_p = sum(p.numel() for p in self.predictor.parameters())
        tgt_p = sum(p.numel() for p in self.target_encoder.parameters())
        return (
            f"JEPAModel(image_size={self.image_size}, patch_size={self.patch_size}, "
            f"grid={self.grid_size}, context_params={ctx_p:,}, "
            f"predictor_params={pred_p:,}, target_params={tgt_p:,} [frozen], "
            f"target_norm={self.target_normalization!r})"
        )
