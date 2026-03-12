"""
Small decoder-only transformer language model.

Uses pre-norm (LayerNorm before attention/FFN) and SwiGLU feed-forward,
matching modern architectures like LLaMA. The attention mechanism is
pluggable via the attention_type parameter.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import build_attention


class SwiGLU(nn.Module):
    """SwiGLU feed-forward: gate and value projections with SiLU activation.

    FFN(x) = (SiLU(W_gate * x) * (W_up * x)) @ W_down
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    """Single transformer block: LayerNorm -> Attention -> LayerNorm -> FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        attention_type: str = "mha",
        n_kv_heads: int = 4,
        window_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = build_attention(
            attention_type, d_model, n_heads, n_kv_heads, window_size, dropout
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, attn_weights = self.attn(self.ln1(x), mask=mask)
        x = x + h
        x = x + self.ffn(self.ln2(x))
        return x, attn_weights


class TransformerLM(nn.Module):
    """Decoder-only transformer language model.

    Architecture: token embed + pos embed -> N blocks -> LayerNorm -> LM head
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        max_seq_len: int,
        attention_type: str = "mha",
        n_kv_heads: int = 4,
        window_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model, n_heads, d_ff, attention_type,
                    n_kv_heads, window_size, dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying: share token embedding and LM head weights
        self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights with small normal distribution."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, input_ids: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Forward pass returning logits.

        Args:
            input_ids: (batch, seq_len) token indices
            mask: optional (seq_len, seq_len) bool mask, True = masked

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        B, T = input_ids.shape
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max {self.max_seq_len}"

        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(positions))

        for block in self.blocks:
            x, _ = block(x, mask=mask)

        x = self.ln_f(x)
        return self.lm_head(x)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_model(config: dict, attention_type: str) -> TransformerLM:
    """Build a TransformerLM from a config dict."""
    return TransformerLM(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        d_ff=config["d_ff"],
        max_seq_len=config["max_seq_len"],
        attention_type=attention_type,
        n_kv_heads=config.get("n_kv_heads", 4),
        window_size=config.get("window_size", 128),
        dropout=config.get("dropout", 0.1),
    )
