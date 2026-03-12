"""
Generate comparison charts from benchmark results.

Produces:
  - loss_curves.png: training loss over steps for all variants
  - perplexity_comparison.png: bar chart of final validation perplexity
  - throughput_comparison.png: bar chart of tokens/sec
  - memory_comparison.png: bar chart of peak memory
"""

from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

from src.metrics import BenchmarkResult

RESULTS_DIR = Path("results")
COLORS = {"mha": "#2196F3", "gqa": "#4CAF50", "mqa": "#FF9800", "swa": "#9C27B0"}


def plot_loss_curves(results: Dict[str, BenchmarkResult]) -> None:
    """Plot training loss over steps for all variants."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for name, result in results.items():
        steps = [s.step for s in result.training_steps]
        losses = [s.loss for s in result.training_steps]
        # Smooth with a rolling average for readability
        window = 20
        if len(losses) > window:
            smoothed = []
            for i in range(len(losses)):
                start = max(0, i - window)
                smoothed.append(sum(losses[start : i + 1]) / (i - start + 1))
            losses = smoothed
        ax.plot(steps, losses, label=name.upper(), color=COLORS.get(name), alpha=0.9)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "loss_curves.png", dpi=150)
    plt.close(fig)
    print("Saved loss_curves.png")


def plot_bar_comparison(
    results: Dict[str, BenchmarkResult],
    metric_fn,
    ylabel: str,
    title: str,
    filename: str,
) -> None:
    """Generic bar chart comparison."""
    fig, ax = plt.subplots(figsize=(8, 5))

    names = list(results.keys())
    values = [metric_fn(results[n]) for n in names]
    colors = [COLORS.get(n, "#666") for n in names]

    bars = ax.bar([n.upper() for n in names], values, color=colors, width=0.6)

    # Add value labels on bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close(fig)
    print(f"Saved {filename}")


def generate_all_plots(results: Dict[str, BenchmarkResult]) -> None:
    """Generate all comparison charts."""
    RESULTS_DIR.mkdir(exist_ok=True)

    plot_loss_curves(results)

    plot_bar_comparison(
        results,
        lambda r: r.final_val_perplexity,
        "Validation Perplexity",
        "Final Validation Perplexity (lower is better)",
        "perplexity_comparison.png",
    )

    plot_bar_comparison(
        results,
        lambda r: r.avg_tokens_per_sec,
        "Tokens/sec",
        "Training Throughput (higher is better)",
        "throughput_comparison.png",
    )

    plot_bar_comparison(
        results,
        lambda r: r.peak_memory_mb,
        "Peak Memory (MB)",
        "Peak Memory Usage (lower is better)",
        "memory_comparison.png",
    )


def generate_markdown_table(results: Dict[str, BenchmarkResult]) -> str:
    """Generate a markdown comparison table."""
    lines = [
        "| Variant | Params | Val PPL | Tokens/sec | Peak Mem (MB) | Train Time (s) |",
        "|---------|--------|---------|------------|---------------|----------------|",
    ]
    for name, r in results.items():
        lines.append(
            f"| {name.upper()} | {r.param_count:,} | {r.final_val_perplexity:.2f} "
            f"| {r.avg_tokens_per_sec:,.0f} | {r.peak_memory_mb:.1f} "
            f"| {r.total_train_time_sec:.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    # Load saved results and regenerate plots
    result_files = list(RESULTS_DIR.glob("*_results.json"))
    if not result_files:
        print("No result files found in results/. Run run_bench.py first.")
        raise SystemExit(1)

    loaded: Dict[str, BenchmarkResult] = {}
    for f in sorted(result_files):
        r = BenchmarkResult.load(f)
        loaded[r.attention_type] = r

    generate_all_plots(loaded)
    print("\n" + generate_markdown_table(loaded))
