"""
Dataset loading and tokenization for language model training.

Uses TinyStories from HuggingFace with tiktoken cl100k_base tokenizer.
"""

from typing import Tuple

import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader


class TokenizedDataset(Dataset):
    """Pre-tokenized dataset that serves fixed-length chunks for LM training.

    Each sample is a (input, target) pair where target is input shifted by 1.
    """

    def __init__(self, tokens: torch.Tensor, seq_len: int) -> None:
        self.tokens = tokens
        self.seq_len = seq_len
        # Number of complete (input + 1 target token) chunks we can extract
        self.n_samples = (len(tokens) - 1) // seq_len

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = self.tokens[start : start + self.seq_len + 1]
        return chunk[:-1], chunk[1:]


def load_data(
    seq_len: int = 256,
    batch_size: int = 32,
    max_train_tokens: int = 2_000_000,
    max_val_tokens: int = 200_000,
) -> Tuple[DataLoader, DataLoader, int]:
    """Load TinyStories, tokenize, and return train/val dataloaders.

    Args:
        seq_len: sequence length for each sample
        batch_size: batch size for dataloaders
        max_train_tokens: cap on training tokens (keeps benchmarks fast)
        max_val_tokens: cap on validation tokens

    Returns:
        (train_loader, val_loader, vocab_size)
    """
    from datasets import load_dataset

    print("Loading TinyStories dataset...")
    ds = load_dataset("roneneldan/TinyStories", split="train")

    enc = tiktoken.get_encoding("cl100k_base")
    vocab_size = enc.n_vocab

    # Tokenize and concatenate all text into a single stream
    print("Tokenizing...")
    all_tokens: list[int] = []
    total_needed = max_train_tokens + max_val_tokens
    for example in ds:
        all_tokens.extend(enc.encode(example["text"]))
        if len(all_tokens) >= total_needed:
            break

    all_tokens = all_tokens[:total_needed]
    train_tokens = torch.tensor(all_tokens[:max_train_tokens], dtype=torch.long)
    val_tokens = torch.tensor(all_tokens[max_train_tokens:], dtype=torch.long)

    train_ds = TokenizedDataset(train_tokens, seq_len)
    val_ds = TokenizedDataset(val_tokens, seq_len)

    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")
    print(f"Vocab size: {vocab_size}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=True
    )

    return train_loader, val_loader, vocab_size
