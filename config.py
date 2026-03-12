"""
Hyperparameters and model configuration for attention benchmarks.
"""

import torch

MODEL_CONFIG = {
    "d_model": 256,
    "n_heads": 8,
    "n_kv_heads": 4,       # for GQA
    "n_layers": 6,
    "d_ff": 512,            # SwiGLU intermediate size
    "window_size": 128,     # for SWA
    "max_seq_len": 256,
    "vocab_size": 100277,   # cl100k_base
    "dropout": 0.1,
}

TRAIN_CONFIG = {
    "batch_size": 32,
    "learning_rate": 3e-4,
    "warmup_steps": 100,
    "max_steps": 2000,      # enough to see convergence differences
    "eval_interval": 200,
    "device": "mps" if torch.backends.mps.is_available() else "cpu",
}

# Attention variants to benchmark
ATTENTION_VARIANTS = ["mha", "gqa", "mqa", "swa"]
