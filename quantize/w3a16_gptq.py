"""
W3A16 GPTQ — 3-bit weight quantization via GPTQ.
Menggunakan custom config_groups untuk num_bits=3.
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
from llmcompressor.modifiers.gptq import GPTQModifier
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationType,
    QuantizationStrategy,
)


def quantize(model_id=None):
    """Quantize model to W3A16 using GPTQ (3-bit weights)."""
    model_id = model_id or config.MODEL_ID
    model, tokenizer = load_model(model_id)

    # Load calibration data
    ds = load_calibration_dataset(tokenizer)

    # Custom 3-bit config
    w3a16_scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(
            num_bits=3,
            type=QuantizationType.INT,
            strategy=QuantizationStrategy.GROUP,
            group_size=128,
            symmetric=True,
        ),
    )

    recipe = GPTQModifier(
        config_groups={"w3a16": w3a16_scheme},
        ignore=["lm_head"],
    )

    # Apply
    print("[INFO] Applying W3A16 GPTQ quantization (3-bit)...")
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
    save_dir = model_id.rstrip("/").split("/")[-1] + "-W3A16-GPTQ"
    model_path = save_quantized_model(model, tokenizer, save_dir, compressed=True)

    return model_path, save_dir


if __name__ == "__main__":
    quantize()
