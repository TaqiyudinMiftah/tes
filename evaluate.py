"""
Modul evaluasi komprehensif untuk model terkuantisasi.
Metrik: Perplexity, Throughput, Latency (TTFT/per-token/E2E),
        Peak GPU Memory, Model Size, Compression Ratio, ROUGE-L, Output Similarity.
"""

import os
import sys
import time
import json
import gc
import torch
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


class ModelEvaluator:
    """Evaluator komprehensif untuk model LLM (baseline atau terkuantisasi)."""

    def __init__(self, model_path, method_name, baseline_outputs=None):
        """
        Args:
            model_path: Path ke model di disk atau ID HuggingFace.
            method_name: Nama metode kuantisasi.
            baseline_outputs: List output generasi dari baseline (untuk ROUGE/similarity).
        """
        self.model_path = model_path
        self.method_name = method_name
        self.baseline_outputs = baseline_outputs
        self.results = {"method": method_name, "model_path": model_path}

    def load_model(self):
        """Load model dan tokenizer."""
        print(f"\n{'='*60}")
        print(f"[EVAL] Loading model: {self.method_name}")
        print(f"[EVAL] Path: {self.model_path}")
        print(f"{'='*60}")

        # Bersihkan GPU memory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype="auto",
            device_map="auto",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.device = self.model.device
        print(f"[EVAL] Model loaded on: {self.device}")

    def evaluate_all(self):
        """Jalankan semua evaluasi."""
        self.load_model()

        print(f"\n[EVAL] Running all evaluations for: {self.method_name}")

        # 1. Model size
        self.evaluate_model_size()

        # 2. Perplexity
        self.evaluate_perplexity()

        # 3. Throughput & Latency
        self.evaluate_throughput_latency()

        # 4. Peak GPU memory
        self.evaluate_memory()

        # 5. Generation Quality (ROUGE-L & Output Similarity)
        self.evaluate_generation_quality()

        # Cleanup
        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return self.results

    def evaluate_model_size(self):
        """Ukur ukuran model di disk."""
        print("[EVAL] Measuring model size...")

        total_bytes = 0
        if os.path.isdir(self.model_path):
            for dirpath, _, filenames in os.walk(self.model_path):
                for f in filenames:
                    fp = os.path.join(dirpath, f)
                    total_bytes += os.path.getsize(fp)

        size_mb = total_bytes / (1024 * 1024)
        self.results["model_size_mb"] = round(size_mb, 2)
        print(f"  → Model size: {size_mb:.2f} MB")

    def evaluate_perplexity(self):
        """Hitung perplexity pada wikitext-2 test set."""
        print("[EVAL] Evaluating perplexity...")

        try:
            ds = load_dataset(
                config.DATASET_ID,
                config.DATASET_CONFIG,
                split=config.DATASET_SPLIT_EVAL,
            )

            # Gabungkan semua teks dan tokenize
            text = "\n\n".join([
                item["text"] for item in ds
                if item["text"].strip()
            ])

            encodings = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=config.MAX_SEQUENCE_LENGTH * config.EVAL_NUM_SAMPLES,
            )

            max_length = config.MAX_SEQUENCE_LENGTH
            seq_len = encodings.input_ids.size(1)
            stride = max_length // 2  # Sliding window with overlap

            nlls = []
            total_tokens = 0

            num_windows = min(
                config.EVAL_NUM_SAMPLES,
                max(1, (seq_len - max_length) // stride + 1)
            )

            for i in tqdm(range(num_windows), desc="  Perplexity"):
                begin_loc = i * stride
                end_loc = min(begin_loc + max_length, seq_len)

                input_ids = encodings.input_ids[:, begin_loc:end_loc].to(self.device)
                target_ids = input_ids.clone()

                # Mask overlap region
                if begin_loc > 0:
                    target_ids[:, : max_length - stride] = -100

                with torch.no_grad():
                    outputs = self.model(input_ids, labels=target_ids)
                    nll = outputs.loss

                # Hitung jumlah token yang dievaluasi
                valid_tokens = (target_ids != -100).sum().item()
                nlls.append(nll.item() * valid_tokens)
                total_tokens += valid_tokens

                if end_loc >= seq_len:
                    break

            avg_nll = sum(nlls) / total_tokens if total_tokens > 0 else float("inf")
            ppl = np.exp(avg_nll)

            self.results["perplexity"] = round(float(ppl), 4)
            self.results["avg_nll"] = round(float(avg_nll), 6)
            print(f"  → Perplexity: {ppl:.4f}")

        except Exception as e:
            print(f"  → Perplexity evaluation failed: {e}")
            self.results["perplexity"] = None
            self.results["perplexity_error"] = str(e)

    def evaluate_throughput_latency(self):
        """Ukur throughput (tok/s), TTFT, per-token latency, dan E2E latency."""
        print("[EVAL] Evaluating throughput & latency...")

        prompts = config.EVAL_PROMPTS[:config.GENERATION_NUM_PROMPTS]
        max_new_tokens = config.GENERATION_MAX_NEW_TOKENS

        # Warmup
        print(f"  Warming up ({config.WARMUP_RUNS} runs)...")
        warmup_ids = self.tokenizer(
            "Hello", return_tensors="pt"
        ).input_ids.to(self.device)

        for _ in range(config.WARMUP_RUNS):
            with torch.no_grad():
                self.model.generate(warmup_ids, max_new_tokens=10)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # Measure throughput & latency
        ttft_list = []
        per_token_latencies = []
        e2e_latencies = []
        total_generated_tokens = 0
        generated_outputs = []

        for prompt in tqdm(prompts, desc="  Generation"):
            input_ids = self.tokenizer(
                prompt, return_tensors="pt"
            ).input_ids.to(self.device)

            input_len = input_ids.shape[1]

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            # --- E2E Latency ---
            start_time = time.perf_counter()

            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            end_time = time.perf_counter()
            e2e = end_time - start_time

            num_generated = output_ids.shape[1] - input_len
            if num_generated <= 0:
                continue

            e2e_latencies.append(e2e)
            total_generated_tokens += num_generated

            # --- TTFT estimation (single forward pass) ---
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            ttft_start = time.perf_counter()
            with torch.no_grad():
                _ = self.model(input_ids)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            ttft = time.perf_counter() - ttft_start
            ttft_list.append(ttft)

            # --- Per-token latency ---
            if num_generated > 0:
                per_token = e2e / num_generated
                per_token_latencies.append(per_token)

            # Decode output
            decoded = self.tokenizer.decode(
                output_ids[0], skip_special_tokens=True
            )
            generated_outputs.append(decoded)

        # Aggregate results
        total_time = sum(e2e_latencies)
        throughput = total_generated_tokens / total_time if total_time > 0 else 0

        self.results["throughput_tokens_per_sec"] = round(throughput, 2)
        self.results["avg_ttft_ms"] = round(np.mean(ttft_list) * 1000, 2) if ttft_list else None
        self.results["avg_per_token_latency_ms"] = round(np.mean(per_token_latencies) * 1000, 2) if per_token_latencies else None
        self.results["avg_e2e_latency_ms"] = round(np.mean(e2e_latencies) * 1000, 2) if e2e_latencies else None
        self.results["total_generated_tokens"] = total_generated_tokens

        # Simpan outputs untuk perbandingan kualitas
        self._generated_outputs = generated_outputs

        print(f"  → Throughput: {throughput:.2f} tok/s")
        print(f"  → Avg TTFT: {self.results['avg_ttft_ms']} ms")
        print(f"  → Avg Per-token: {self.results['avg_per_token_latency_ms']} ms")
        print(f"  → Avg E2E: {self.results['avg_e2e_latency_ms']} ms")

    def evaluate_memory(self):
        """Ukur peak GPU memory usage."""
        print("[EVAL] Measuring GPU memory...")

        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
            current_mem = torch.cuda.memory_allocated() / (1024 ** 2)
            self.results["peak_gpu_memory_mb"] = round(peak_mem, 2)
            self.results["current_gpu_memory_mb"] = round(current_mem, 2)
            print(f"  → Peak GPU memory: {peak_mem:.2f} MB")
            print(f"  → Current GPU memory: {current_mem:.2f} MB")
        else:
            self.results["peak_gpu_memory_mb"] = None
            self.results["current_gpu_memory_mb"] = None
            print("  → GPU not available")

    def evaluate_generation_quality(self):
        """Evaluasi kualitas generasi: ROUGE-L & output similarity vs baseline."""
        print("[EVAL] Evaluating generation quality...")

        if not hasattr(self, '_generated_outputs') or not self._generated_outputs:
            print("  → No generated outputs available")
            return

        # --- ROUGE-L ---
        if self.baseline_outputs and len(self.baseline_outputs) > 0:
            try:
                from rouge_score import rouge_scorer

                scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
                rouge_scores = []

                min_len = min(len(self._generated_outputs), len(self.baseline_outputs))
                for i in range(min_len):
                    score = scorer.score(
                        self.baseline_outputs[i],
                        self._generated_outputs[i],
                    )
                    rouge_scores.append(score["rougeL"].fmeasure)

                avg_rouge = np.mean(rouge_scores)
                self.results["rouge_l_vs_baseline"] = round(float(avg_rouge), 4)
                print(f"  → ROUGE-L vs baseline: {avg_rouge:.4f}")

            except ImportError:
                print("  → rouge-score not installed, skipping ROUGE-L")
                self.results["rouge_l_vs_baseline"] = None
            except Exception as e:
                print(f"  → ROUGE-L failed: {e}")
                self.results["rouge_l_vs_baseline"] = None

            # --- Output Similarity (simple token overlap) ---
            try:
                similarities = []
                for i in range(min_len):
                    tokens_base = set(self.baseline_outputs[i].lower().split())
                    tokens_quant = set(self._generated_outputs[i].lower().split())

                    if len(tokens_base) == 0 and len(tokens_quant) == 0:
                        similarities.append(1.0)
                    elif len(tokens_base) == 0 or len(tokens_quant) == 0:
                        similarities.append(0.0)
                    else:
                        intersection = tokens_base & tokens_quant
                        union = tokens_base | tokens_quant
                        jaccard = len(intersection) / len(union)
                        similarities.append(jaccard)

                avg_sim = np.mean(similarities)
                self.results["output_similarity_vs_baseline"] = round(float(avg_sim), 4)
                print(f"  → Output similarity vs baseline: {avg_sim:.4f}")

            except Exception as e:
                print(f"  → Output similarity failed: {e}")
                self.results["output_similarity_vs_baseline"] = None
        else:
            self.results["rouge_l_vs_baseline"] = None
            self.results["output_similarity_vs_baseline"] = None
            if self.method_name == "baseline_fp16":
                print("  → Baseline method — no comparison needed")
                self.results["rouge_l_vs_baseline"] = 1.0
                self.results["output_similarity_vs_baseline"] = 1.0
            else:
                print("  → No baseline outputs provided for comparison")

        # Simpan generated outputs untuk penggunaan selanjutnya
        self.results["_generated_outputs"] = self._generated_outputs

    def get_generated_outputs(self):
        """Return generated outputs (untuk digunakan sebagai baseline)."""
        return getattr(self, '_generated_outputs', [])


def evaluate_model(model_path, method_name, baseline_outputs=None):
    """
    Fungsi helper untuk evaluasi satu model.

    Returns:
        dict: Hasil evaluasi.
    """
    evaluator = ModelEvaluator(model_path, method_name, baseline_outputs)
    results = evaluator.evaluate_all()
    return results


def save_results(results, filename=None):
    """Simpan hasil evaluasi ke JSON."""
    if filename is None:
        method = results.get("method", "unknown")
        filename = f"eval_{method}.json"

    filepath = os.path.join(config.RESULTS_DIR, filename)

    # Hapus _generated_outputs (terlalu besar untuk JSON)
    save_data = {k: v for k, v in results.items() if not k.startswith("_")}

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    print(f"[EVAL] Results saved to: {filepath}")
    return filepath


def load_all_results():
    """Load semua hasil evaluasi dari results directory."""
    results = []
    for fname in sorted(os.listdir(config.RESULTS_DIR)):
        if fname.startswith("eval_") and fname.endswith(".json"):
            fpath = os.path.join(config.RESULTS_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
                results.append(data)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate a quantized model")
    parser.add_argument("--model-path", required=True, help="Path to model directory")
    parser.add_argument("--method", required=True, help="Quantization method name")
    args = parser.parse_args()

    results = evaluate_model(args.model_path, args.method)
    save_results(results)
    print("\n[EVAL] Evaluation complete!")
    print(json.dumps(
        {k: v for k, v in results.items() if not k.startswith("_")},
        indent=2,
    ))
