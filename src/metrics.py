"""
Metrics collection for benchmarking: perplexity, throughput, memory.
"""

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional

import torch


@dataclass
class StepMetrics:
    """Metrics for a single training step."""
    step: int
    loss: float
    tokens_per_sec: float


@dataclass
class EvalMetrics:
    """Metrics from an evaluation run."""
    step: int
    val_loss: float
    val_perplexity: float


@dataclass
class BenchmarkResult:
    """Complete benchmark result for one attention variant."""
    attention_type: str
    param_count: int
    training_steps: List[StepMetrics] = field(default_factory=list)
    eval_results: List[EvalMetrics] = field(default_factory=list)
    final_val_perplexity: float = 0.0
    avg_tokens_per_sec: float = 0.0
    peak_memory_mb: float = 0.0
    total_train_time_sec: float = 0.0
    steps_to_target_loss: Optional[int] = None

    def save(self, path: Path) -> None:
        """Save results to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "BenchmarkResult":
        """Load results from JSON."""
        with open(path) as f:
            data = json.load(f)
        result = cls(
            attention_type=data["attention_type"],
            param_count=data["param_count"],
        )
        result.training_steps = [StepMetrics(**s) for s in data["training_steps"]]
        result.eval_results = [EvalMetrics(**e) for e in data["eval_results"]]
        result.final_val_perplexity = data["final_val_perplexity"]
        result.avg_tokens_per_sec = data["avg_tokens_per_sec"]
        result.peak_memory_mb = data["peak_memory_mb"]
        result.total_train_time_sec = data["total_train_time_sec"]
        result.steps_to_target_loss = data.get("steps_to_target_loss")
        return result


class ThroughputTracker:
    """Tracks tokens processed per second."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self._total_tokens: int = 0
        self._measurements: List[float] = []

    def start_step(self) -> None:
        self._start = time.perf_counter()

    def end_step(self, n_tokens: int) -> float:
        elapsed = time.perf_counter() - self._start
        tps = n_tokens / max(elapsed, 1e-9)
        self._measurements.append(tps)
        self._total_tokens += n_tokens
        return tps

    def average(self) -> float:
        if not self._measurements:
            return 0.0
        return sum(self._measurements) / len(self._measurements)


class MemoryTracker:
    """Tracks peak memory usage on MPS or CUDA."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.peak_mb: float = 0.0

    def reset(self) -> None:
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        elif self.device == "mps":
            # MPS doesn't have reset_peak_memory_stats,
            # so we track via driver allocator
            pass

    def update(self) -> None:
        if self.device == "cuda":
            self.peak_mb = max(
                self.peak_mb,
                torch.cuda.max_memory_allocated() / (1024 * 1024),
            )
        elif self.device == "mps":
            self.peak_mb = max(
                self.peak_mb,
                torch.mps.driver_allocated_memory() / (1024 * 1024),
            )

    def get_peak_mb(self) -> float:
        self.update()
        return self.peak_mb


def compute_perplexity(avg_loss: float) -> float:
    """Compute perplexity from average cross-entropy loss."""
    return math.exp(min(avg_loss, 20.0))  # cap to avoid overflow
