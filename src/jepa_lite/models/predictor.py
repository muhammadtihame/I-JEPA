"""Lightweight Transformer latent predictor for JEPA."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_lite.models.positional_embedding import (
    PositionalEmbedding2D,
    gather_positional_embeddings,
)
from jepa_lite.models.transformer import TransformerBlock, init_transformer_weights


class JEPAPredictor(nn.Module):
    """Predict target-region latent embeddings from visible context embeddings.

    Inputs strictly exclude target image pixels and target encoder features.
    Only encoded visible context tokens, their spatial positions, learned mask
    tokens, and target spatial positions enter the predictor.
    """

    def __init__(
        self,
        grid_size: tuple[int, int],
        encoder_embed_dim: int = 128,
        predictor_embed_dim: int = 64,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        drop_path: float = 0.0,
        positional_embedding: str = "sincos",
        layer_norm_eps: float = 1e-6,
        sequential_blocks: bool = True,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_patches = grid_size[0] * grid_size[1]
        self.encoder_embed_dim = encoder_embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.sequential_blocks = sequential_blocks

        self.input_proj = nn.Linear(encoder_embed_dim, predictor_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        self.pos_embed = PositionalEmbedding2D(
            grid_size=grid_size,
            embed_dim=predictor_embed_dim,
            mode=positional_embedding,
        )

        dpr = torch.linspace(0, drop_path, depth).tolist() if depth > 1 else [drop_path]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=predictor_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=dropout,
                    attn_drop=attention_dropout,
                    drop_path=dpr[i],
                    layer_norm_eps=layer_norm_eps,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(predictor_embed_dim, eps=layer_norm_eps)
        self.output_proj = nn.Linear(predictor_embed_dim, encoder_embed_dim)

        self.apply(init_transformer_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def _predict_single_block(
        self,
        ctx_tokens: torch.Tensor,
        target_indices_k: torch.Tensor,
        pos_embed: torch.Tensor,
        ctx_valid_mask: torch.Tensor | None = None,
        tgt_valid_mask_k: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict one target block [B, Nt, D] given projected context tokens [B, Nc, Dp]."""
        b, nc, dp = ctx_tokens.shape
        nt = target_indices_k.shape[1]

        mask_tokens = self.mask_token.expand(b, nt, dp)
        tgt_pos = gather_positional_embeddings(pos_embed, target_indices_k)
        tgt_tokens = mask_tokens + tgt_pos

        seq = torch.cat([ctx_tokens, tgt_tokens], dim=1)  # [B, Nc + Nt, Dp]

        key_mask: torch.Tensor | None = None
        if ctx_valid_mask is not None or tgt_valid_mask_k is not None:
            cm = (
                ctx_valid_mask.bool()
                if ctx_valid_mask is not None
                else torch.ones((b, nc), dtype=torch.bool, device=ctx_tokens.device)
            )
            tm = (
                tgt_valid_mask_k.bool()
                if tgt_valid_mask_k is not None
                else torch.ones((b, nt), dtype=torch.bool, device=ctx_tokens.device)
            )
            key_mask = torch.cat([cm, tm], dim=1)

        for block in self.blocks:
            seq = block(seq, key_valid_mask=key_mask)
        seq = self.norm(seq)
        pred_tgt = seq[:, nc:, :]  # [B, Nt, Dp]
        out: torch.Tensor = self.output_proj(pred_tgt)  # [B, Nt, D]
        if tgt_valid_mask_k is not None:
            out = out * tgt_valid_mask_k.unsqueeze(-1).to(out.dtype)
        return out

    def forward(
        self,
        context_embeddings: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
        context_valid_mask: torch.Tensor | None = None,
        target_valid_mask: torch.Tensor | None = None,
        grid_size: tuple[int, int] | None = None,
        sequential: bool | None = None,
    ) -> torch.Tensor:
        """Predict target latent representations for K target blocks.

        Args:
            context_embeddings: [B, Nc, D] from context encoder.
            context_indices: [B, Nc] spatial patch indices of visible context.
            target_indices: [B, K, Nt] spatial patch indices of target blocks.
            context_valid_mask: Optional [B, Nc] bool mask (True=valid).
            target_valid_mask: Optional [B, K, Nt] bool mask (True=valid).
            grid_size: Optional override (H_p, W_p) for resolution changes.
            sequential: Override ``self.sequential_blocks`` if provided.

        Returns:
            Predicted target embeddings [B, K, Nt, D].
        """
        if context_embeddings.ndim != 3:
            raise ValueError(
                f"Expected context_embeddings [B, Nc, D], got {tuple(context_embeddings.shape)}"
            )
        if context_indices.ndim != 2:
            raise ValueError(
                f"Expected context_indices [B, Nc], got {tuple(context_indices.shape)}"
            )
        if target_indices.ndim != 3:
            raise ValueError(
                f"Expected target_indices [B, K, Nt], got {tuple(target_indices.shape)}"
            )

        b, nc, d = context_embeddings.shape
        if d != self.encoder_embed_dim:
            raise ValueError(f"Expected context dim {self.encoder_embed_dim}, got {d}")
        if context_indices.shape != (b, nc):
            raise ValueError(f"context_indices shape {tuple(context_indices.shape)} != {(b, nc)}")
        if target_indices.shape[0] != b:
            raise ValueError(f"target_indices batch {target_indices.shape[0]} != context batch {b}")

        k_blocks = target_indices.shape[1]
        nt = target_indices.shape[2]
        use_seq = self.sequential_blocks if sequential is None else sequential

        pos_embed = self.pos_embed(grid_size)  # [1, N, Dp]
        n_patches = pos_embed.shape[1]
        if (context_indices < 0).any() or (context_indices >= n_patches).any():
            raise ValueError(f"context_indices out of range [0, {n_patches})")
        if (target_indices < 0).any() or (target_indices >= n_patches).any():
            raise ValueError(f"target_indices out of range [0, {n_patches})")

        ctx_proj = self.input_proj(context_embeddings)  # [B, Nc, Dp]
        ctx_pos = gather_positional_embeddings(pos_embed, context_indices)
        ctx_tokens = ctx_proj + ctx_pos
        if context_valid_mask is not None:
            ctx_tokens = ctx_tokens * context_valid_mask.unsqueeze(-1).to(ctx_tokens.dtype)

        if use_seq or k_blocks == 1:
            preds = []
            for k in range(k_blocks):
                tm_k = target_valid_mask[:, k, :] if target_valid_mask is not None else None
                preds.append(
                    self._predict_single_block(
                        ctx_tokens=ctx_tokens,
                        target_indices_k=target_indices[:, k, :],
                        pos_embed=pos_embed,
                        ctx_valid_mask=context_valid_mask,
                        tgt_valid_mask_k=tm_k,
                    )
                )
            return torch.stack(preds, dim=1)  # [B, K, Nt, D]

        # Vectorized across all K target blocks by folding K into batch dimension.
        ctx_rep = (
            ctx_tokens.unsqueeze(1)
            .expand(b, k_blocks, nc, self.predictor_embed_dim)
            .reshape(b * k_blocks, nc, self.predictor_embed_dim)
        )
        tgt_idx_flat = target_indices.reshape(b * k_blocks, nt)
        cm_flat = (
            context_valid_mask.unsqueeze(1).expand(b, k_blocks, nc).reshape(b * k_blocks, nc)
            if context_valid_mask is not None
            else None
        )
        tm_flat = (
            target_valid_mask.reshape(b * k_blocks, nt) if target_valid_mask is not None else None
        )
        out_flat = self._predict_single_block(
            ctx_tokens=ctx_rep,
            target_indices_k=tgt_idx_flat,
            pos_embed=pos_embed,
            ctx_valid_mask=cm_flat,
            tgt_valid_mask_k=tm_flat,
        )
        return out_flat.reshape(b, k_blocks, nt, self.encoder_embed_dim)
