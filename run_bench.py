"""
Main entry point: benchmark all attention variants head-to-head.

Usage:
    python run_bench.py
"""

from pathlib import Path

from config import ATTENTION_VARIANTS, MODEL_CONFIG, TRAIN_CONFIG
from plot_results import generate_all_plots, generate_markdown_table
from src.data import load_data
from src.metrics import BenchmarkResult
from src.model import build_model
from src.trainer import train


def main() -> None:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Load data once (shared across all variants)
    train_loader, val_loader, vocab_size = load_data(
        seq_len=MODEL_CONFIG["max_seq_len"],
        batch_size=TRAIN_CONFIG["batch_size"],
    )

    # Update vocab size from tokenizer
    config = {**MODEL_CONFIG, "vocab_size": vocab_size}

    all_results: dict[str, BenchmarkResult] = {}

    for variant in ATTENTION_VARIANTS:
        print(f"\n{'='*60}")
        print(f"Benchmarking: {variant.upper()}")
        print(f"{'='*60}")

        model = build_model(config, attention_type=variant)
        print(f"Model parameters: {model.count_parameters():,}")

        result = train(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            attention_type=variant,
            device_name=TRAIN_CONFIG["device"],
            max_steps=TRAIN_CONFIG["max_steps"],
            learning_rate=TRAIN_CONFIG["learning_rate"],
            warmup_steps=TRAIN_CONFIG["warmup_steps"],
            eval_interval=TRAIN_CONFIG["eval_interval"],
        )

        result.save(results_dir / f"{variant}_results.json")
        all_results[variant] = result

    # Generate comparison outputs
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}\n")

    table = generate_markdown_table(all_results)
    print(table)

    # Save markdown table
    with open(results_dir / "summary.md", "w") as f:
        f.write("# Attention Benchmark Results\n\n")
        f.write(table)
        f.write("\n")

    # Generate plots
    print("\nGenerating comparison charts...")
    generate_all_plots(all_results)

    print(f"\nAll results saved to {results_dir}/")


if __name__ == "__main__":
    main()
