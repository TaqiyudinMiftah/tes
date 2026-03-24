"""
Visualisasi hasil perbandingan kuantisasi.
Menghasilkan chart dan tabel dari hasil evaluasi.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from evaluate import load_all_results


# ============================================================
# Color palette
# ============================================================
COLORS = {
    "baseline_fp16": "#4CAF50",
    "w8a8_int8": "#2196F3",
    "w4a16_gptq": "#FF9800",
    "w4a16_awq": "#E91E63",
    "w4a16_autoround": "#9C27B0",
    "w3a16_gptq": "#00BCD4",
    "w2a16_gptq": "#F44336",
}

DEFAULT_COLOR = "#607D8B"


def get_color(method):
    return COLORS.get(method, DEFAULT_COLOR)


def prepare_data(results):
    """Sortir hasil berdasarkan bit (descending)."""
    order = {
        "baseline_fp16": 0,
        "w8a8_int8": 1,
        "w4a16_gptq": 2,
        "w4a16_awq": 3,
        "w4a16_autoround": 4,
        "w3a16_gptq": 5,
        "w2a16_gptq": 6,
    }
    return sorted(results, key=lambda r: order.get(r["method"], 99))


def create_bar_chart(data, metric_key, title, ylabel, filename, lower_is_better=True):
    """Buat bar chart untuk satu metrik."""
    methods = [d["method"] for d in data if d.get(metric_key) is not None]
    values = [d[metric_key] for d in data if d.get(metric_key) is not None]
    colors = [get_color(m) for m in methods]

    if not methods:
        print(f"  [SKIP] No data for {metric_key}")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.bar(range(len(methods)), values, color=colors, edgecolor="white", linewidth=0.5)

    # Label di atas bar
    for bar, val in zip(bars, values):
        if isinstance(val, float):
            label = f"{val:.2f}"
        else:
            label = str(val)
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(),
            label, ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    # Highlight terbaik
    if lower_is_better:
        best_idx = np.argmin(values)
    else:
        best_idx = np.argmax(values)
    bars[best_idx].set_edgecolor("gold")
    bars[best_idx].set_linewidth(3)

    plt.tight_layout()
    filepath = os.path.join(config.RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {filepath}")


def create_radar_chart(data, filename="radar_comparison.png"):
    """Buat radar chart multi-dimensi."""
    metrics = [
        ("perplexity", "Perplexity", True),
        ("throughput_tokens_per_sec", "Throughput", False),
        ("avg_e2e_latency_ms", "E2E Latency", True),
        ("peak_gpu_memory_mb", "GPU Memory", True),
        ("model_size_mb", "Model Size", True),
    ]

    # Filter metode yang punya semua data
    valid_data = []
    for d in data:
        if all(d.get(m[0]) is not None for m in metrics):
            valid_data.append(d)

    if len(valid_data) < 2:
        print("  [SKIP] Not enough data for radar chart")
        return

    # Normalize semua metrik ke 0-1 range
    num_metrics = len(metrics)
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    for d in valid_data:
        values = []
        for key, _, lower_is_better in metrics:
            all_vals = [dd[key] for dd in valid_data]
            min_val, max_val = min(all_vals), max(all_vals)

            if max_val == min_val:
                normalized = 0.5
            elif lower_is_better:
                normalized = 1 - (d[key] - min_val) / (max_val - min_val)
            else:
                normalized = (d[key] - min_val) / (max_val - min_val)

            values.append(normalized)

        values += values[:1]  # Close the polygon
        color = get_color(d["method"])

        ax.plot(angles, values, "o-", linewidth=2, label=d["method"], color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([m[1] for m in metrics], fontsize=11)
    ax.set_yticklabels([])
    ax.set_title("Multi-Dimensional Comparison\n(higher = better)", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)

    plt.tight_layout()
    filepath = os.path.join(config.RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {filepath}")


def create_combined_latency_chart(data, filename="latency_comparison.png"):
    """Buat grouped bar chart untuk semua jenis latency."""
    methods = []
    ttft_vals = []
    pertok_vals = []
    e2e_vals = []

    for d in data:
        if (d.get("avg_ttft_ms") is not None and
            d.get("avg_per_token_latency_ms") is not None and
            d.get("avg_e2e_latency_ms") is not None):
            methods.append(d["method"])
            ttft_vals.append(d["avg_ttft_ms"])
            pertok_vals.append(d["avg_per_token_latency_ms"])
            e2e_vals.append(d["avg_e2e_latency_ms"])

    if not methods:
        print("  [SKIP] No latency data available")
        return

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 6))

    bars1 = ax.bar(x - width, ttft_vals, width, label="TTFT", color="#42A5F5")
    bars2 = ax.bar(x, pertok_vals, width, label="Per-token", color="#FFA726")
    bars3 = ax.bar(x + width, e2e_vals, width, label="E2E", color="#EF5350")

    ax.set_ylabel("Latency (ms)", fontsize=12)
    ax.set_title("Latency Comparison (TTFT / Per-Token / E2E)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=10)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    filepath = os.path.join(config.RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {filepath}")


def create_quality_chart(data, filename="quality_comparison.png"):
    """Buat chart untuk ROUGE-L dan output similarity."""
    methods = []
    rouge_vals = []
    sim_vals = []

    for d in data:
        if (d.get("rouge_l_vs_baseline") is not None and
            d.get("output_similarity_vs_baseline") is not None):
            methods.append(d["method"])
            rouge_vals.append(d["rouge_l_vs_baseline"])
            sim_vals.append(d["output_similarity_vs_baseline"])

    if not methods:
        print("  [SKIP] No quality data available")
        return

    x = np.arange(len(methods))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars1 = ax.bar(x - width/2, rouge_vals, width, label="ROUGE-L", color="#66BB6A")
    bars2 = ax.bar(x + width/2, sim_vals, width, label="Output Similarity", color="#AB47BC")

    ax.set_ylabel("Score (0-1)", fontsize=12)
    ax.set_title("Generation Quality vs Baseline", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    filepath = os.path.join(config.RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {filepath}")


def create_size_compression_chart(data, filename="size_compression.png"):
    """Buat dual-axis chart: model size + compression ratio."""
    methods = []
    sizes = []
    ratios = []

    for d in data:
        if d.get("model_size_mb") is not None:
            methods.append(d["method"])
            sizes.append(d["model_size_mb"])
            ratios.append(d.get("compression_ratio", 1.0))

    if not methods:
        print("  [SKIP] No size data available")
        return

    fig, ax1 = plt.subplots(figsize=(12, 6))

    colors = [get_color(m) for m in methods]
    bars = ax1.bar(range(len(methods)), sizes, color=colors, alpha=0.8, edgecolor="white")
    ax1.set_ylabel("Model Size (MB)", fontsize=12, color="#333")
    ax1.set_xticks(range(len(methods)))
    ax1.set_xticklabels(methods, rotation=30, ha="right", fontsize=10)

    # Label values
    for bar, val in zip(bars, sizes):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    # Compression ratio on secondary axis
    if any(r != 1.0 for r in ratios):
        ax2 = ax1.twinx()
        ax2.plot(range(len(methods)), ratios, "D-", color="#FF5722",
                 markersize=8, linewidth=2, label="Compression Ratio")
        ax2.set_ylabel("Compression Ratio (x)", fontsize=12, color="#FF5722")
        ax2.legend(loc="upper left")

    ax1.set_title("Model Size & Compression Ratio", fontsize=14, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_axisbelow(True)

    plt.tight_layout()
    filepath = os.path.join(config.RESULTS_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {filepath}")


def generate_all_charts():
    """Generate semua visualisasi."""
    print("\n[VIS] Generating comparison charts...")

    results = load_all_results()
    if not results:
        print("[WARN] No results found. Run evaluations first.")
        return

    data = prepare_data(results)

    print(f"[VIS] Found {len(data)} results:")
    for d in data:
        print(f"  - {d['method']}")

    # 1. Perplexity
    create_bar_chart(
        data, "perplexity",
        "Perplexity Comparison (lower = better)",
        "Perplexity",
        "chart_perplexity.png",
        lower_is_better=True,
    )

    # 2. Throughput
    create_bar_chart(
        data, "throughput_tokens_per_sec",
        "Throughput Comparison (higher = better)",
        "Tokens/sec",
        "chart_throughput.png",
        lower_is_better=False,
    )

    # 3. Combined Latency
    create_combined_latency_chart(data)

    # 4. GPU Memory
    create_bar_chart(
        data, "peak_gpu_memory_mb",
        "Peak GPU Memory Usage (lower = better)",
        "Memory (MB)",
        "chart_gpu_memory.png",
        lower_is_better=True,
    )

    # 5. Model Size & Compression
    create_size_compression_chart(data)

    # 6. Quality
    create_quality_chart(data)

    # 7. Radar Chart
    create_radar_chart(data)

    print("\n[VIS] All charts generated!")


if __name__ == "__main__":
    generate_all_charts()
