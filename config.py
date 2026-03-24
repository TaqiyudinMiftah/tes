"""
Konfigurasi global untuk pipeline kuantisasi LLM.
"""

import os

# ============================================================
# Model Configuration
# ============================================================
MODEL_ID = "Qwen/Qwen3-0.6B"

# ============================================================
# Calibration Dataset Configuration
# ============================================================
DATASET_ID = "wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATASET_SPLIT_CALIBRATION = "train"
DATASET_SPLIT_EVAL = "test"
NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

# ============================================================
# Evaluation Configuration
# ============================================================
EVAL_NUM_SAMPLES = 100           # Jumlah sampel untuk evaluasi perplexity
EVAL_BATCH_SIZE = 1              # Batch size untuk evaluasi
GENERATION_MAX_NEW_TOKENS = 128  # Max tokens untuk throughput/latency test
GENERATION_NUM_PROMPTS = 20      # Jumlah prompt untuk throughput/latency
WARMUP_RUNS = 3                  # Warmup sebelum latency measurement

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Pastikan direktori ada
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# Prompt untuk evaluasi generasi
# ============================================================
EVAL_PROMPTS = [
    "Explain the concept of quantum computing in simple terms.",
    "Write a short story about a robot learning to paint.",
    "What are the main differences between Python and JavaScript?",
    "Describe the process of photosynthesis step by step.",
    "Write a poem about the changing seasons.",
    "Explain how neural networks learn from data.",
    "What is the significance of the Turing test?",
    "Describe the water cycle in detail.",
    "Write a brief history of artificial intelligence.",
    "Explain the theory of relativity in layman's terms.",
    "What are the benefits and risks of gene editing?",
    "Describe how a search engine works.",
    "Write a dialogue between a teacher and a curious student.",
    "Explain the concept of blockchain technology.",
    "What is the greenhouse effect and why does it matter?",
    "Describe the stages of software development.",
    "Write about the importance of biodiversity.",
    "Explain how vaccines work to protect against diseases.",
    "What are the key principles of machine learning?",
    "Describe the structure of the human brain.",
]

# ============================================================
# Metode Kuantisasi yang Tersedia (T4-Compatible)
# ============================================================
QUANTIZATION_METHODS = {
    "baseline_fp16": {
        "description": "Baseline FP16 (No Quantization)",
        "bits": 16,
        "algorithm": "None",
        "requires_calibration": False,
        "script": "quantize.baseline_fp16",
    },
    "w8a8_int8": {
        "description": "W8A8 INT8 (SmoothQuant + GPTQ)",
        "bits": 8,
        "algorithm": "SmoothQuant + GPTQ",
        "requires_calibration": True,
        "script": "quantize.w8a8_int8",
    },
    "w4a16_gptq": {
        "description": "W4A16 GPTQ (4-bit weights)",
        "bits": 4,
        "algorithm": "GPTQ",
        "requires_calibration": True,
        "script": "quantize.w4a16_gptq",
    },
    "w4a16_awq": {
        "description": "W4A16 AWQ (4-bit weights)",
        "bits": 4,
        "algorithm": "AWQ",
        "requires_calibration": True,
        "script": "quantize.w4a16_awq",
    },
    "w4a16_autoround": {
        "description": "W4A16 AutoRound (4-bit weights)",
        "bits": 4,
        "algorithm": "AutoRound",
        "requires_calibration": True,
        "script": "quantize.w4a16_autoround",
    },
    "w3a16_gptq": {
        "description": "W3A16 GPTQ (3-bit weights)",
        "bits": 3,
        "algorithm": "GPTQ",
        "requires_calibration": True,
        "script": "quantize.w3a16_gptq",
    },
    "w2a16_gptq": {
        "description": "W2A16 GPTQ (2-bit weights)",
        "bits": 2,
        "algorithm": "GPTQ",
        "requires_calibration": True,
        "script": "quantize.w2a16_gptq",
    },
}
