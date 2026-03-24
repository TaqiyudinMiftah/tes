"""
Base utilities untuk pipeline kuantisasi.
Berisi fungsi umum: load model, load dataset, save model, sanity check.
"""

import os
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def load_model(model_id=None, dtype="auto"):
    """Load model dan tokenizer dari HuggingFace."""
    model_id = model_id or config.MODEL_ID
    print(f"[INFO] Loading model: {model_id}")
    start = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype if dtype != "auto" else "auto",
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    elapsed = time.time() - start
    print(f"[INFO] Model loaded in {elapsed:.1f}s")
    return model, tokenizer


def load_calibration_dataset(tokenizer, num_samples=None, max_length=None):
    """Load dan preprocess dataset kalibrasi (wikitext-2)."""
    num_samples = num_samples or config.NUM_CALIBRATION_SAMPLES
    max_length = max_length or config.MAX_SEQUENCE_LENGTH

    print(f"[INFO] Loading calibration dataset: {config.DATASET_ID}/{config.DATASET_CONFIG}")
    ds = load_dataset(
        config.DATASET_ID,
        config.DATASET_CONFIG,
        split=f"{config.DATASET_SPLIT_CALIBRATION}",
    )

    # Filter sampel kosong
    ds = ds.filter(lambda x: len(x["text"].strip()) > 10)
    ds = ds.shuffle(seed=42)

    # Ambil subset
    if len(ds) > num_samples:
        ds = ds.select(range(num_samples))

    # Tokenize
    def tokenize(sample):
        return tokenizer(
            sample["text"],
            padding=False,
            max_length=max_length,
            truncation=True,
            add_special_tokens=False,
        )

    ds = ds.map(tokenize, remove_columns=ds.column_names)
    print(f"[INFO] Calibration dataset ready: {len(ds)} samples")
    return ds


def save_quantized_model(model, tokenizer, save_dir, compressed=True):
    """Simpan model terkuantisasi ke disk."""
    full_path = os.path.join(config.OUTPUT_DIR, save_dir)
    os.makedirs(full_path, exist_ok=True)

    print(f"[INFO] Saving model to: {full_path}")
    model.save_pretrained(full_path, save_compressed=compressed)
    tokenizer.save_pretrained(full_path)
    print(f"[INFO] Model saved successfully")
    return full_path


def sample_generation(model, tokenizer, prompt="Hello my name is", max_new_tokens=50):
    """Sanity check: generasi sampel dari model."""
    from compressed_tensors.offload import dispatch_model

    print("\n========== SAMPLE GENERATION ==============")
    try:
        dispatch_model(model)
    except Exception:
        pass  # Model mungkin sudah di-dispatch

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model.device)
    with torch.no_grad():
        output = model.generate(input_ids, max_new_tokens=max_new_tokens)
    result = tokenizer.decode(output[0], skip_special_tokens=True)
    print(result)
    print("==========================================\n")
    return result


def get_model_size_mb(model_path):
    """Hitung ukuran model di disk dalam MB."""
    total = 0
    for dirpath, _, filenames in os.walk(model_path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            total += os.path.getsize(fp)
    return total / (1024 * 1024)
