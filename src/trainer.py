"""
Training loop with metrics collection for benchmarking attention variants.
"""

import math
import time
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import (
    BenchmarkResult,
    EvalMetrics,
    MemoryTracker,
    StepMetrics,
    ThroughputTracker,
    compute_perplexity,
)
from .model import TransformerLM


def get_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Create a causal (upper-triangular) mask. True = masked."""
    return torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine learning rate schedule with linear warmup."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
        return max(0.1, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(
    model: TransformerLM,
    val_loader: DataLoader,
    device: torch.device,
    max_batches: int = 50,
) -> float:
    """Evaluate model on validation set, return average loss."""
    model.eval()
    total_loss = 0.0
    n_batches = 0

    for i, (inputs, targets) in enumerate(val_loader):
        if i >= max_batches:
            break
        inputs, targets = inputs.to(device), targets.to(device)
        mask = get_causal_mask(inputs.shape[1], device)
        logits = model(inputs, mask=mask)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1)
        )
        total_loss += loss.item()
        n_batches += 1

    model.train()
    return total_loss / max(n_batches, 1)


def train(
    model: TransformerLM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    attention_type: str,
    device_name: str = "mps",
    max_steps: int = 2000,
    learning_rate: float = 3e-4,
    warmup_steps: int = 100,
    eval_interval: int = 200,
    target_loss: Optional[float] = None,
) -> BenchmarkResult:
    """Train the model and collect benchmark metrics.

    Returns a BenchmarkResult with all metrics.
    """
    device = torch.device(device_name)
    model = model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max_steps)

    throughput = ThroughputTracker()
    memory = MemoryTracker(device_name)
    result = BenchmarkResult(
        attention_type=attention_type,
        param_count=model.count_parameters(),
    )

    memory.reset()
    train_start = time.perf_counter()
    step = 0
    data_iter = iter(train_loader)

    pbar = tqdm(total=max_steps, desc=f"Training {attention_type.upper()}")

    while step < max_steps:
        # Get next batch, cycling through the dataset
        try:
            inputs, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inputs, targets = next(data_iter)

        inputs, targets = inputs.to(device), targets.to(device)
        batch_tokens = inputs.numel()

        mask = get_causal_mask(inputs.shape[1], device)

        throughput.start_step()
        logits = model(inputs, mask=mask)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        tps = throughput.end_step(batch_tokens)
        memory.update()

        result.training_steps.append(
            StepMetrics(step=step, loss=loss.item(), tokens_per_sec=tps)
        )

        # Check convergence to target loss
        if target_loss and result.steps_to_target_loss is None:
            if loss.item() <= target_loss:
                result.steps_to_target_loss = step

        # Evaluate periodically
        if step > 0 and step % eval_interval == 0:
            val_loss = evaluate(model, val_loader, device)
            val_ppl = compute_perplexity(val_loss)
            result.eval_results.append(
                EvalMetrics(step=step, val_loss=val_loss, val_perplexity=val_ppl)
            )
            pbar.set_postfix(loss=f"{loss.item():.3f}", val_ppl=f"{val_ppl:.1f}")

        step += 1
        pbar.update(1)

    pbar.close()

    # Final evaluation
    val_loss = evaluate(model, val_loader, device)
    result.final_val_perplexity = compute_perplexity(val_loss)
    result.eval_results.append(
        EvalMetrics(step=step, val_loss=val_loss, val_perplexity=result.final_val_perplexity)
    )

    result.avg_tokens_per_sec = throughput.average()
    result.peak_memory_mb = memory.get_peak_mb()
    result.total_train_time_sec = time.perf_counter() - train_start

    print(f"\n{attention_type.upper()} results:")
    print(f"  Parameters: {result.param_count:,}")
    print(f"  Final val perplexity: {result.final_val_perplexity:.2f}")
    print(f"  Avg throughput: {result.avg_tokens_per_sec:,.0f} tokens/sec")
    print(f"  Peak memory: {result.peak_memory_mb:.1f} MB")
    print(f"  Train time: {result.total_train_time_sec:.1f}s")

    return result
