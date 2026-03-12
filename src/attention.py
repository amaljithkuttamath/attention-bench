"""
Attention mechanism implementations from scratch.

All variants share the same interface:
    forward(x, mask=None) -> (output, attn_weights)

Where:
    x: (batch, seq_len, d_model)
    mask: optional (seq_len, seq_len) boolean mask, True = masked (ignored)
    output: (batch, seq_len, d_model)
    attn_weights: (batch, n_heads, seq_len, seq_len)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Standard multi-head attention with separate Q, K, V projections per head."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape

        # Project and reshape to (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product: (B, n_heads, T, T)
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Weighted sum: (B, n_heads, T, head_dim) -> (B, T, d_model)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), attn_weights


class GroupedQueryAttention(nn.Module):
    """Grouped-query attention: Q has n_heads, K/V have n_kv_heads.

    Each KV head is shared across (n_heads // n_kv_heads) query heads.
    This reduces KV cache size while keeping query capacity high.
    """

    def __init__(
        self, d_model: int, n_heads: int, n_kv_heads: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_heads  # how many Q heads share one KV head
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Repeat KV heads to match the number of query heads.

        (B, n_kv_heads, T, head_dim) -> (B, n_heads, T, head_dim)
        """
        if self.n_rep == 1:
            return x
        B, n_kv, T, D = x.shape
        # Insert a repeat dimension and expand
        return (
            x[:, :, None, :, :]
            .expand(B, n_kv, self.n_rep, T, D)
            .reshape(B, self.n_heads, T, D)
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # Expand KV heads to match Q heads
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), attn_weights


class MultiQueryAttention(GroupedQueryAttention):
    """Multi-query attention: single KV head shared across all query heads.

    This is GQA with n_kv_heads=1. Maximally reduces KV cache at the cost
    of some quality compared to full MHA.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__(d_model, n_heads, n_kv_heads=1, dropout=dropout)


class SlidingWindowAttention(nn.Module):
    """MHA with a sliding window mask: each position only attends to
    the W nearest preceding positions (including itself).

    This limits the receptive field per layer but stacking layers gives
    a larger effective context. Used in Mistral and others.
    """

    def __init__(
        self, d_model: int, n_heads: int, window_size: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_size = window_size
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)

    def _make_window_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create a boolean mask where True = masked (cannot attend).

        Position i can attend to positions [max(0, i-W+1), i] where W is
        the window size. Everything else is masked.
        """
        # Row i, col j: masked if j > i (causal) or j < i - window_size + 1
        rows = torch.arange(seq_len, device=device).unsqueeze(1)
        cols = torch.arange(seq_len, device=device).unsqueeze(0)
        causal = cols > rows
        too_far = cols < (rows - self.window_size + 1)
        return causal | too_far

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape

        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        # Apply sliding window mask
        window_mask = self._make_window_mask(T, x.device)
        if mask is not None:
            window_mask = window_mask | mask
        attn = attn.masked_fill(window_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(attn, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), attn_weights


def build_attention(
    attention_type: str,
    d_model: int,
    n_heads: int,
    n_kv_heads: int = 4,
    window_size: int = 128,
    dropout: float = 0.0,
) -> nn.Module:
    """Factory function to build an attention module by name."""
    if attention_type == "mha":
        return MultiHeadAttention(d_model, n_heads, dropout)
    elif attention_type == "gqa":
        return GroupedQueryAttention(d_model, n_heads, n_kv_heads, dropout)
    elif attention_type == "mqa":
        return MultiQueryAttention(d_model, n_heads, dropout)
    elif attention_type == "swa":
        return SlidingWindowAttention(d_model, n_heads, window_size, dropout)
    else:
        raise ValueError(f"Unknown attention type: {attention_type}")
