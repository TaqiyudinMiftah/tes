"""
W4A16 AutoRound — 4-bit weight quantization via Intel AutoRound.
Optimasi iteratif menggunakan signed gradient descent.
Memerlukan dataset kalibrasi.
T4 Compatible: ✅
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
from llmcompressor.modifiers.autoround import AutoRoundModifier


def quantize(model_id=None):
    """Quantize model to W4A16 using AutoRound."""
    model_id = model_id or config.MODEL_ID
    model, tokenizer = load_model(model_id)

    # Load calibration data
    ds = load_calibration_dataset(tokenizer)

    # Recipe: AutoRound 4-bit weight-only quantization
    recipe = AutoRoundModifier(
        targets="Linear",
        scheme="W4A16",
        ignore=["lm_head"],
    )

    # Apply
    print("[INFO] Applying W4A16 AutoRound quantization...")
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
    save_dir = model_id.rstrip("/").split("/")[-1] + "-W4A16-AutoRound"
    model_path = save_quantized_model(model, tokenizer, save_dir, compressed=True)

    return model_path, save_dir


if __name__ == "__main__":
    quantize()
