"""Unit tests for the transformer language model."""

import torch
import pytest

from src.model import TransformerLM, build_model, SwiGLU


VOCAB_SIZE = 1000
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
D_FF = 128
MAX_SEQ_LEN = 32


@pytest.fixture
def base_config() -> dict:
    return {
        "vocab_size": VOCAB_SIZE,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
        "d_ff": D_FF,
        "max_seq_len": MAX_SEQ_LEN,
        "n_kv_heads": 2,
        "window_size": 16,
        "dropout": 0.0,
    }


class TestSwiGLU:
    def test_output_shape(self) -> None:
        ffn = SwiGLU(D_MODEL, D_FF)
        x = torch.randn(2, 16, D_MODEL)
        out = ffn(x)
        assert out.shape == (2, 16, D_MODEL)


class TestTransformerLM:
    def test_forward_shape(self, base_config: dict) -> None:
        model = TransformerLM(**base_config, attention_type="mha")
        input_ids = torch.randint(0, VOCAB_SIZE, (2, MAX_SEQ_LEN))
        logits = model(input_ids)
        assert logits.shape == (2, MAX_SEQ_LEN, VOCAB_SIZE)

    def test_with_each_attention_type(self, base_config: dict) -> None:
        for atype in ["mha", "gqa", "mqa", "swa"]:
            model = TransformerLM(**base_config, attention_type=atype)
            input_ids = torch.randint(0, VOCAB_SIZE, (2, 16))
            logits = model(input_ids)
            assert logits.shape == (2, 16, VOCAB_SIZE)

    def test_parameter_count_reasonable(self, base_config: dict) -> None:
        model = TransformerLM(**base_config, attention_type="mha")
        n_params = model.count_parameters()
        # For a tiny model, should be between 100K and 5M
        assert 50_000 < n_params < 5_000_000, f"Param count {n_params} seems off"

    def test_mqa_fewer_params(self, base_config: dict) -> None:
        """MQA should have fewer parameters than MHA (fewer KV projections)."""
        mha = TransformerLM(**base_config, attention_type="mha")
        mqa = TransformerLM(**base_config, attention_type="mqa")
        assert mqa.count_parameters() < mha.count_parameters()

    def test_gqa_params_between_mha_and_mqa(self, base_config: dict) -> None:
        """GQA param count should be between MHA and MQA."""
        mha = TransformerLM(**base_config, attention_type="mha")
        gqa = TransformerLM(**base_config, attention_type="gqa")
        mqa = TransformerLM(**base_config, attention_type="mqa")
        assert mqa.count_parameters() < gqa.count_parameters() < mha.count_parameters()

    def test_weight_tying(self, base_config: dict) -> None:
        """Token embedding and LM head should share weights."""
        model = TransformerLM(**base_config, attention_type="mha")
        assert model.tok_emb.weight is model.lm_head.weight

    def test_seq_len_exceeds_max_raises(self, base_config: dict) -> None:
        model = TransformerLM(**base_config, attention_type="mha")
        too_long = torch.randint(0, VOCAB_SIZE, (1, MAX_SEQ_LEN + 10))
        with pytest.raises(AssertionError):
            model(too_long)


class TestBuildModel:
    def test_build_model(self, base_config: dict) -> None:
        model = build_model(base_config, attention_type="mha")
        assert isinstance(model, TransformerLM)
        input_ids = torch.randint(0, VOCAB_SIZE, (1, 16))
        logits = model(input_ids)
        assert logits.shape == (1, 16, VOCAB_SIZE)
