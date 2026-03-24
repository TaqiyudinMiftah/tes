"""
Orchestrator: Jalankan quantization + evaluation untuk semua metode.
"""

import os
import sys
import json
import argparse
import time
import importlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from evaluate import ModelEvaluator, save_results, load_all_results


def get_method_module(method_name):
    """Import modul kuantisasi berdasarkan nama metode."""
    method_info = config.QUANTIZATION_METHODS.get(method_name)
    if not method_info:
        raise ValueError(f"Unknown method: {method_name}. "
                         f"Available: {list(config.QUANTIZATION_METHODS.keys())}")
    module = importlib.import_module(method_info["script"])
    return module


def get_model_path(method_name):
    """Dapatkan path model terkuantisasi."""
    model_name = config.MODEL_ID.rstrip("/").split("/")[-1]
    suffixes = {
        "baseline_fp16": "-baseline-FP16",
        "w8a8_int8": "-W8A8-INT8",
        "w4a16_gptq": "-W4A16-GPTQ",
        "w4a16_awq": "-W4A16-AWQ",
        "w4a16_autoround": "-W4A16-AutoRound",
        "w3a16_gptq": "-W3A16-GPTQ",
        "w2a16_gptq": "-W2A16-GPTQ",
    }
    suffix = suffixes.get(method_name, f"-{method_name}")
    return os.path.join(config.OUTPUT_DIR, model_name + suffix)


def run_quantization(method_name, skip_if_exists=True):
    """Jalankan kuantisasi untuk satu metode."""
    model_path = get_model_path(method_name)

    if skip_if_exists and os.path.isdir(model_path):
        print(f"\n[SKIP] Model already exists: {model_path}")
        return model_path

    print(f"\n{'='*60}")
    print(f"[QUANT] Starting: {method_name}")
    print(f"{'='*60}")

    start = time.time()
    module = get_method_module(method_name)
    model_path, _ = module.quantize()
    elapsed = time.time() - start

    print(f"[QUANT] {method_name} completed in {elapsed:.1f}s")
    return model_path


def run_evaluation(method_name, model_path, baseline_outputs=None):
    """Jalankan evaluasi untuk satu metode."""
    results_file = os.path.join(config.RESULTS_DIR, f"eval_{method_name}.json")

    print(f"\n{'='*60}")
    print(f"[EVAL] Evaluating: {method_name}")
    print(f"{'='*60}")

    start = time.time()
    evaluator = ModelEvaluator(model_path, method_name, baseline_outputs)
    results = evaluator.evaluate_all()
    elapsed = time.time() - start

    results["quantization_time_sec"] = None  # Diisi oleh caller
    results["evaluation_time_sec"] = round(elapsed, 2)

    # Simpan
    save_results(results, f"eval_{method_name}.json")

    return results, evaluator.get_generated_outputs()


def print_comparison_table(all_results):
    """Cetak tabel perbandingan di console."""
    try:
        from tabulate import tabulate
    except ImportError:
        print("[WARN] tabulate not installed. Install with: pip install tabulate")
        return

    headers = [
        "Method", "Bits", "PPL", "Tok/s", "TTFT(ms)",
        "PerTok(ms)", "E2E(ms)", "GPU Mem(MB)",
        "Size(MB)", "ROUGE-L", "Similarity"
    ]

    rows = []
    for r in all_results:
        method = r.get("method", "?")
        bits = config.QUANTIZATION_METHODS.get(method, {}).get("bits", "?")
        rows.append([
            method,
            bits,
            r.get("perplexity", "N/A"),
            r.get("throughput_tokens_per_sec", "N/A"),
            r.get("avg_ttft_ms", "N/A"),
            r.get("avg_per_token_latency_ms", "N/A"),
            r.get("avg_e2e_latency_ms", "N/A"),
            r.get("peak_gpu_memory_mb", "N/A"),
            r.get("model_size_mb", "N/A"),
            r.get("rouge_l_vs_baseline", "N/A"),
            r.get("output_similarity_vs_baseline", "N/A"),
        ])

    # Sort by bits (descending)
    rows.sort(key=lambda x: x[1] if isinstance(x[1], (int, float)) else 99, reverse=True)

    print(f"\n{'='*100}")
    print("QUANTIZATION COMPARISON RESULTS")
    print(f"{'='*100}")
    print(tabulate(rows, headers=headers, tablefmt="grid", floatfmt=".2f"))
    print()


def main():
    parser = argparse.ArgumentParser(
        description="LLM Quantization Comparative Study Pipeline"
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help=f"Methods to run. Available: {list(config.QUANTIZATION_METHODS.keys())}",
    )
    parser.add_argument(
        "--skip-quantize",
        action="store_true",
        help="Skip quantization, only evaluate existing models",
    )
    parser.add_argument(
        "--skip-evaluate",
        action="store_true",
        help="Skip evaluation, only quantize",
    )
    parser.add_argument(
        "--skip-if-exists",
        action="store_true",
        default=True,
        help="Skip quantization if model already exists (default: True)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-quantization even if model exists",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Only print comparison table from existing results",
    )
    args = parser.parse_args()

    methods = args.methods or list(config.QUANTIZATION_METHODS.keys())

    # Mode perbandingan saja
    if args.compare_only:
        all_results = load_all_results()
        if all_results:
            print_comparison_table(all_results)
        else:
            print("[WARN] No results found in results directory")
        return

    print(f"\n{'#'*60}")
    print(f"  LLM QUANTIZATION COMPARATIVE STUDY")
    print(f"  Model: {config.MODEL_ID}")
    print(f"  Methods: {methods}")
    print(f"{'#'*60}\n")

    all_results = []
    baseline_outputs = None
    skip_if_exists = args.skip_if_exists and not args.force

    # Pastikan baseline dijalankan pertama
    if "baseline_fp16" in methods:
        methods.remove("baseline_fp16")
        methods.insert(0, "baseline_fp16")

    for method in methods:
        print(f"\n{'*'*60}")
        print(f"  Processing: {method}")
        print(f"{'*'*60}")

        try:
            # Step 1: Quantize
            if not args.skip_quantize:
                quant_start = time.time()
                model_path = run_quantization(method, skip_if_exists)
                quant_time = time.time() - quant_start
            else:
                model_path = get_model_path(method)
                quant_time = 0

            if not os.path.isdir(model_path):
                print(f"[ERROR] Model not found: {model_path}. Skipping.")
                continue

            # Step 2: Evaluate
            if not args.skip_evaluate:
                results, generated_outputs = run_evaluation(
                    method, model_path, baseline_outputs
                )
                results["quantization_time_sec"] = round(quant_time, 2)

                # Simpan baseline outputs untuk perbandingan
                if method == "baseline_fp16":
                    baseline_outputs = generated_outputs

                all_results.append(results)

        except Exception as e:
            print(f"[ERROR] {method} failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Tampilkan tabel perbandingan
    if all_results:
        # Hitung compression ratio
        baseline_size = None
        for r in all_results:
            if r["method"] == "baseline_fp16":
                baseline_size = r.get("model_size_mb")
                break

        if baseline_size:
            for r in all_results:
                model_size = r.get("model_size_mb")
                if model_size and model_size > 0:
                    r["compression_ratio"] = round(baseline_size / model_size, 2)
                else:
                    r["compression_ratio"] = None

        # Simpan semua hasil gabungan
        combined_path = os.path.join(config.RESULTS_DIR, "comparison_all.json")
        save_data = [{k: v for k, v in r.items() if not k.startswith("_")}
                     for r in all_results]
        with open(combined_path, "w", encoding="utf-8") as f:
            json.dump(save_data, f, indent=2, ensure_ascii=False)
        print(f"\n[INFO] Combined results saved to: {combined_path}")

        print_comparison_table(save_data)

    print("\n[DONE] Pipeline complete!")


if __name__ == "__main__":
    main()
