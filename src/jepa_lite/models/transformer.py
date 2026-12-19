"""Pre-LN Vision Transformer blocks with optional stochastic depth."""

from __future__ import annotations

import torch
import torch.nn as nn

from jepa_lite.models.attention import MultiHeadSelfAttention


class DropPath(nn.Module):
    """Stochastic depth per sample (residual branch drop during training)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class MLP(nn.Module):
    """Standard two-layer Transformer feed-forward network with GELU."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        hidden = hidden_features or in_features * 4
        self.fc1 = nn.Linear(in_features, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h: torch.Tensor = self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))
        return h


class TransformerBlock(nn.Module):
    """Pre-layer-normalization Transformer block."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        layer_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.attn = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            drop=drop,
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h1: torch.Tensor = x + self.drop_path1(
            self.attn(self.norm1(x), key_valid_mask=key_valid_mask)
        )
        h2: torch.Tensor = h1 + self.drop_path2(self.mlp(self.norm2(h1)))
        return h2


def init_transformer_weights(module: nn.Module) -> None:
    """Apply ViT-style initialization to Linear and LayerNorm modules."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
