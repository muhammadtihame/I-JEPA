"""Multi-head self-attention with optional key-padding mask and portable fallback."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention supporting SDPA and an explicit fallback."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0:
            raise ValueError("embed_dim and num_heads must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop_p = attn_drop
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _build_attn_mask(
        self,
        key_valid_mask: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """Convert boolean valid mask [B, L] (True=valid) to additive mask [B, 1, 1, L]."""
        if key_valid_mask is None:
            return None
        if key_valid_mask.all():
            return None
        # Masked positions receive a large negative bias so softmax assigns ~0 weight.
        neg_val = torch.finfo(dtype).min / 2.0
        invalid = ~key_valid_mask.bool()
        mask = torch.zeros_like(invalid, dtype=dtype)
        mask = mask.masked_fill(invalid, neg_val)
        return mask[:, None, None, :]

    def _manual_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        result: torch.Tensor = attn @ v
        return result

    def forward(
        self,
        x: torch.Tensor,
        key_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, seq_len, d = x.shape
        qkv = self.qkv(x).reshape(b, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, head_dim]
        q, k, v = qkv.unbind(0)

        attn_mask = self._build_attn_mask(key_valid_mask, q.dtype)

        if hasattr(F, "scaled_dot_product_attention"):
            try:
                drop_p = self.attn_drop_p if self.training else 0.0
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
            except RuntimeError:
                out = self._manual_attention(q, k, v, attn_mask)
        else:
            out = self._manual_attention(q, k, v, attn_mask)

        reshaped = out.transpose(1, 2).reshape(b, seq_len, d)
        projected: torch.Tensor = self.proj_drop(self.proj(reshaped))
        if not math.isfinite(self.scale):
            raise RuntimeError("Invalid attention scale")
        return projected
