"""
Baseline FP16 — Tidak ada kuantisasi.
Simpan model asli sebagai referensi perbandingan.
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from quantize.base import load_model, save_quantized_model, sample_generation


def quantize(model_id=None):
    """Load model FP16 asli dan simpan sebagai baseline."""
    model_id = model_id or config.MODEL_ID
    model, tokenizer = load_model(model_id)

    # Sanity check
    sample_generation(model, tokenizer)

    # Simpan baseline
    save_dir = model_id.rstrip("/").split("/")[-1] + "-baseline-FP16"
    model_path = save_quantized_model(model, tokenizer, save_dir, compressed=False)

    return model_path, save_dir


if __name__ == "__main__":
    quantize()
