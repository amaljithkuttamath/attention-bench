[![CI](https://github.com/amaljithkuttamath/attention-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/amaljithkuttamath/attention-bench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

# attention-bench

Benchmark different attention mechanisms head-to-head by training small transformer language models and comparing performance.

Attention is the core computation in transformer models. Different variants trade off quality vs. efficiency in different ways. This project implements four attention mechanisms from scratch and trains identical models with each one, measuring quality, speed, and memory to see how they compare in practice.

## Attention Variants

- **MHA (Multi-Head Attention)**: Standard scaled dot-product attention with separate Q/K/V projections per head. The baseline.
- **GQA (Grouped Query Attention)**: Q has n_heads, K/V have fewer heads (n_kv_heads). Each KV head is shared across a group of query heads. Used in LLaMA 2 70B, Mistral.
- **MQA (Multi-Query Attention)**: Extreme case of GQA where all query heads share a single K/V head. Used in PaLM, Falcon. Maximally reduces KV cache size.
- **SWA (Sliding Window Attention)**: Standard MHA but each position only attends to the W nearest preceding positions. Limits per-layer receptive field but stacking layers gives larger effective context. Used in Mistral.

## Quick Start

```bash
pip install -r requirements.txt
python run_bench.py
```

This trains a small (~3M parameter) transformer LM with each attention variant on TinyStories and produces comparison results in `results/`.

## Architecture

- **Model**: Decoder-only transformer with pre-norm, SwiGLU FFN, and weight-tied embeddings
- **Data**: TinyStories dataset with tiktoken cl100k_base tokenizer
- **Training**: AdamW with cosine LR schedule and warmup, autoregressive next-token prediction

## Project Structure

```
src/
  attention.py    - All 4 attention implementations (from scratch, no nn.MultiheadAttention)
  model.py        - Transformer LM with pluggable attention
  trainer.py      - Training loop with metrics collection
  data.py         - Dataset loading and tokenization
  metrics.py      - Perplexity, throughput, memory tracking
config.py         - Hyperparameters
run_bench.py      - Main entry point
plot_results.py   - Chart generation
tests/            - Unit tests for attention and model
results/          - Output directory for metrics and charts
```

## What Gets Measured

- **Validation perplexity**: How well the model learned the language (lower is better)
- **Training throughput**: Tokens processed per second
- **Peak memory**: Maximum memory used during training
- **Convergence speed**: How quickly each variant reaches a target loss

## Results

Results from running on Apple M3 Max coming soon. Run `python run_bench.py` to generate your own.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Apple Silicon (MPS) or CUDA GPU recommended, CPU fallback available
