"""
W8A8 INT8 — SmoothQuant + GPTQ.
Kuantisasi weight ke INT8 (static per-channel) dan aktivasi ke INT8 (dynamic per-token).
Memerlukan dataset kalibrasi.
T4 Compatible: ✅ (compute capability 7.5+)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from quantize.base import (
    load_model,
    load_calibration_dataset,
    save_quantized_model,
    sample_generation,
)

from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


def quantize(model_id=None):
    """Quantize model to W8A8 INT8 using SmoothQuant + GPTQ."""
    model_id = model_id or config.MODEL_ID
    model, tokenizer = load_model(model_id)

    # Load calibration data
    ds = load_calibration_dataset(tokenizer)

    # Recipe: SmoothQuant untuk mempermudah kuantisasi aktivasi,
    # kemudian GPTQ untuk kuantisasi weight+activation ke INT8
    recipe = [
        SmoothQuantModifier(smoothing_strength=0.8),
        GPTQModifier(
            targets="Linear",
            scheme="W8A8",
            ignore=["lm_head"],
        ),
    ]

    # Apply
    print("[INFO] Applying W8A8 INT8 quantization (SmoothQuant + GPTQ)...")
    oneshot(
        model=model,
        dataset=ds,
        recipe=recipe,
        max_seq_length=config.MAX_SEQUENCE_LENGTH,
        num_calibration_samples=config.NUM_CALIBRATION_SAMPLES,
    )

    # Sanity check
    sample_generation(model, tokenizer)

    # Save
    save_dir = model_id.rstrip("/").split("/")[-1] + "-W8A8-INT8"
    model_path = save_quantized_model(model, tokenizer, save_dir, compressed=True)

    return model_path, save_dir


if __name__ == "__main__":
    quantize()
