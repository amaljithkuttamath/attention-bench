"""Unit tests for attention implementations."""

import torch
import pytest

from src.attention import (
    MultiHeadAttention,
    GroupedQueryAttention,
    MultiQueryAttention,
    SlidingWindowAttention,
    build_attention,
)


BATCH, SEQ_LEN, D_MODEL, N_HEADS = 2, 16, 64, 4


@pytest.fixture
def sample_input() -> torch.Tensor:
    return torch.randn(BATCH, SEQ_LEN, D_MODEL)


@pytest.fixture
def causal_mask() -> torch.Tensor:
    return torch.triu(torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool), diagonal=1)


class TestMultiHeadAttention:
    def test_output_shape(self, sample_input: torch.Tensor) -> None:
        attn = MultiHeadAttention(D_MODEL, N_HEADS)
        out, weights = attn(sample_input)
        assert out.shape == (BATCH, SEQ_LEN, D_MODEL)
        assert weights.shape == (BATCH, N_HEADS, SEQ_LEN, SEQ_LEN)

    def test_with_causal_mask(
        self, sample_input: torch.Tensor, causal_mask: torch.Tensor
    ) -> None:
        attn = MultiHeadAttention(D_MODEL, N_HEADS)
        out, weights = attn(sample_input, mask=causal_mask)
        assert out.shape == (BATCH, SEQ_LEN, D_MODEL)
        # Verify causal: attention weights above diagonal should be ~0
        upper = weights[:, :, 0, 1:]  # first row, all cols after first
        assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-6)

    def test_attention_weights_sum_to_one(self, sample_input: torch.Tensor) -> None:
        attn = MultiHeadAttention(D_MODEL, N_HEADS, dropout=0.0)
        _, weights = attn(sample_input)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


class TestGroupedQueryAttention:
    def test_output_shape(self, sample_input: torch.Tensor) -> None:
        attn = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=2)
        out, weights = attn(sample_input)
        assert out.shape == (BATCH, SEQ_LEN, D_MODEL)
        assert weights.shape == (BATCH, N_HEADS, SEQ_LEN, SEQ_LEN)

    def test_different_kv_heads(self, sample_input: torch.Tensor) -> None:
        """GQA should work with various n_kv_heads values."""
        for n_kv in [1, 2, 4]:
            attn = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=n_kv)
            out, weights = attn(sample_input)
            assert out.shape == (BATCH, SEQ_LEN, D_MODEL)

    def test_kv_heads_must_divide_n_heads(self) -> None:
        with pytest.raises(AssertionError):
            GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=3)

    def test_with_causal_mask(
        self, sample_input: torch.Tensor, causal_mask: torch.Tensor
    ) -> None:
        attn = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=2)
        out, weights = attn(sample_input, mask=causal_mask)
        assert out.shape == (BATCH, SEQ_LEN, D_MODEL)


class TestMultiQueryAttention:
    def test_output_shape(self, sample_input: torch.Tensor) -> None:
        attn = MultiQueryAttention(D_MODEL, N_HEADS)
        out, weights = attn(sample_input)
        assert out.shape == (BATCH, SEQ_LEN, D_MODEL)
        assert weights.shape == (BATCH, N_HEADS, SEQ_LEN, SEQ_LEN)

    def test_is_gqa_with_one_kv_head(self) -> None:
        """MQA should be equivalent to GQA with n_kv_heads=1."""
        mqa = MultiQueryAttention(D_MODEL, N_HEADS)
        assert mqa.n_kv_heads == 1
        assert mqa.n_rep == N_HEADS

        gqa = GroupedQueryAttention(D_MODEL, N_HEADS, n_kv_heads=1)
        assert gqa.n_kv_heads == 1

        # Same architecture: both should have matching projection sizes
        assert mqa.k_proj.weight.shape == gqa.k_proj.weight.shape
        assert mqa.v_proj.weight.shape == gqa.v_proj.weight.shape

    def test_fewer_kv_params_than_mha(self) -> None:
        """MQA should have fewer K/V parameters than MHA."""
        mha = MultiHeadAttention(D_MODEL, N_HEADS)
        mqa = MultiQueryAttention(D_MODEL, N_HEADS)
        mha_kv = mha.k_proj.weight.numel() + mha.v_proj.weight.numel()
        mqa_kv = mqa.k_proj.weight.numel() + mqa.v_proj.weight.numel()
        assert mqa_kv < mha_kv


class TestSlidingWindowAttention:
    def test_output_shape(self, sample_input: torch.Tensor) -> None:
        attn = SlidingWindowAttention(D_MODEL, N_HEADS, window_size=8)
        out, weights = attn(sample_input)
        assert out.shape == (BATCH, SEQ_LEN, D_MODEL)
        assert weights.shape == (BATCH, N_HEADS, SEQ_LEN, SEQ_LEN)

    def test_window_masking(self) -> None:
        """Positions outside the window should get zero attention weight."""
        window_size = 4
        attn = SlidingWindowAttention(D_MODEL, N_HEADS, window_size=window_size, dropout=0.0)
        x = torch.randn(1, 16, D_MODEL)
        _, weights = attn(x)

        # For position i, only positions [max(0, i-W+1), i] should have nonzero weight
        for i in range(16):
            for j in range(16):
                if j > i or j < i - window_size + 1:
                    assert torch.allclose(
                        weights[0, :, i, j],
                        torch.zeros(N_HEADS),
                        atol=1e-6,
                    ), f"Position ({i},{j}) should be masked but has weight {weights[0,:,i,j]}"

    def test_window_size_one(self) -> None:
        """Window size 1: each position only attends to itself."""
        attn = SlidingWindowAttention(D_MODEL, N_HEADS, window_size=1, dropout=0.0)
        x = torch.randn(1, 8, D_MODEL)
        _, weights = attn(x)
        # Diagonal should be 1.0, everything else 0.0
        for i in range(8):
            assert torch.allclose(
                weights[0, :, i, i], torch.ones(N_HEADS), atol=1e-5
            )

    def test_large_window_is_causal(self) -> None:
        """Window >= seq_len should behave like standard causal attention."""
        attn_swa = SlidingWindowAttention(D_MODEL, N_HEADS, window_size=SEQ_LEN, dropout=0.0)
        x = torch.randn(1, SEQ_LEN, D_MODEL)
        _, weights = attn_swa(x)
        # Upper triangle should be zero (causal)
        for i in range(SEQ_LEN):
            for j in range(i + 1, SEQ_LEN):
                assert torch.allclose(
                    weights[0, :, i, j], torch.zeros(N_HEADS), atol=1e-6
                )


class TestBuildAttention:
    def test_build_all_types(self) -> None:
        for atype in ["mha", "gqa", "mqa", "swa"]:
            attn = build_attention(atype, D_MODEL, N_HEADS, n_kv_heads=2, window_size=8)
            assert attn is not None

    def test_invalid_type(self) -> None:
        with pytest.raises(ValueError):
            build_attention("invalid", D_MODEL, N_HEADS)
