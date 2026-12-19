"""Vision Transformer encoder supporting masked visible-only encoding."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from jepa_lite.models.patch_embedding import PatchEmbedding
from jepa_lite.models.positional_embedding import (
    PositionalEmbedding2D,
    gather_positional_embeddings,
)
from jepa_lite.models.transformer import TransformerBlock, init_transformer_weights


class ViTEncoder(nn.Module):
    """Lightweight Vision Transformer encoder for JEPA context and target branches.

    When ``indices`` are supplied, patch tokens are gathered *before* any
    transformer block executes, guaranteeing that hidden target patch pixels
    cannot influence visible context representations via self-attention.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 128,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        drop_path: float = 0.0,
        positional_embedding: str = "sincos",
        use_cls_token: bool = False,
        layer_norm_eps: float = 1e-6,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.use_cls_token = use_cls_token
        self.activation_checkpointing = activation_checkpointing

        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        self.grid_size = self.patch_embed.grid_size
        self.num_patches = self.patch_embed.num_patches

        self.pos_embed = PositionalEmbedding2D(
            grid_size=self.grid_size,
            embed_dim=embed_dim,
            mode=positional_embedding,
        )

        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            self.cls_token = None  # type: ignore[assignment]

        self.pos_drop = nn.Dropout(dropout)
        dpr = torch.linspace(0, drop_path, depth).tolist() if depth > 1 else [drop_path]
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim=embed_dim,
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
        self.norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)

        self.apply(init_transformer_weights)
        # Re-apply patch embedding init after global apply()
        self.patch_embed.reset_parameters()

    def _run_blocks(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                # Avoid checkpointing with None mask keyword issues by wrapping cleanly
                if key_valid_mask is None:
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = checkpoint(block, x, key_valid_mask, use_reentrant=False)
            else:
                x = block(x, key_valid_mask=key_valid_mask)
        return x

    def forward(
        self,
        images: torch.Tensor,
        indices: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        return_cls: bool = False,
    ) -> torch.Tensor:
        """Encode either full images or only the specified visible patch indices.

        Args:
            images: Input tensor [B, C, H, W].
            indices: Optional visible patch indices [B, Nc] in [0, N).
            valid_mask: Optional boolean mask [B, Nc] (True=valid, False=padding).
            return_cls: If True and use_cls_token is enabled, prepend CLS token.

        Returns:
            Patch token representations [B, N, D] or [B, Nc, D] (or +1 if return_cls).
        """
        if images.ndim != 4:
            raise ValueError(f"Expected 4D images [B, C, H, W], got {tuple(images.shape)}")
        b, _, h, w = images.shape
        grid_size = (h // self.patch_size, w // self.patch_size)
        n_patches = grid_size[0] * grid_size[1]

        tokens = self.patch_embed(images)  # [B, N, D]
        pos = self.pos_embed(grid_size)  # [1, N, D]

        if indices is not None:
            if indices.ndim != 2 or indices.shape[0] != b:
                raise ValueError(f"indices must have shape [B={b}, Nc], got {tuple(indices.shape)}")
            if (indices < 0).any() or (indices >= n_patches).any():
                raise ValueError(
                    f"Patch indices out of bounds for grid {grid_size} (N={n_patches})"
                )
            gather_idx = indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            tokens = torch.gather(tokens, dim=1, index=gather_idx)
            gathered_pos = gather_positional_embeddings(pos, indices)
            tokens = tokens + gathered_pos
            if valid_mask is not None:
                tokens = tokens * valid_mask.unsqueeze(-1).to(tokens.dtype)
        else:
            tokens = tokens + pos

        key_mask = valid_mask
        if self.cls_token is not None:
            cls = self.cls_token.expand(b, -1, -1)
            tokens = torch.cat([cls, tokens], dim=1)
            if key_mask is not None:
                cls_valid = torch.ones((b, 1), dtype=torch.bool, device=key_mask.device)
                key_mask = torch.cat([cls_valid, key_mask], dim=1)

        tokens = self.pos_drop(tokens)
        tokens = self._run_blocks(tokens, key_valid_mask=key_mask)
        out: torch.Tensor = self.norm(tokens)

        if self.cls_token is not None and not return_cls:
            out = out[:, 1:, :]
        if valid_mask is not None:
            if return_cls and self.cls_token is not None:
                cls_valid = torch.ones((b, 1), dtype=torch.bool, device=valid_mask.device)
                out_mask = torch.cat([cls_valid, valid_mask], dim=1)
            else:
                out_mask = valid_mask
            out = out * out_mask.unsqueeze(-1).to(out.dtype)
        return out

    def encode_pooled(
        self,
        images: torch.Tensor,
        pool: str = "mean",
    ) -> torch.Tensor:
        """Encode full images and return pooled representations [B, D]."""
        if pool == "cls":
            if not self.use_cls_token:
                raise ValueError(
                    "pool='cls' requested but encoder was created with use_cls_token=False"
                )
            tokens = self.forward(images, return_cls=True)
            return tokens[:, 0, :]
        if pool == "mean":
            tokens = self.forward(images, return_cls=False)
            return tokens.mean(dim=1)
        raise ValueError(f"Unsupported pooling mode '{pool}'. Expected 'mean' or 'cls'.")
