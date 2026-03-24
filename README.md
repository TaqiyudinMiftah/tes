# LLM Quantization Comparative Study

Studi komparatif metode kuantisasi LLM menggunakan [llm-compressor](https://github.com/vllm-project/llm-compressor). Membandingkan 7 metode dari baseline FP16 hingga 2-bit quantization.

## Metode Kuantisasi

| # | Metode | Bits | Algorithm | Kalibrasi | Deskripsi |
|---|--------|------|-----------|-----------|-----------|
| 1 | `baseline_fp16` | 16 | None | ❌ | Model asli tanpa kuantisasi |
| 2 | `w8a8_int8` | 8 | SmoothQuant + GPTQ | ✅ | Weight INT8 + Activation INT8 |
| 3 | `w4a16_gptq` | 4 | GPTQ | ✅ | Weight INT4, Activation FP16 |
| 4 | `w4a16_awq` | 4 | AWQ | ✅ | Activation-aware weight quant |
| 5 | `w4a16_autoround` | 4 | AutoRound | ✅ | Intel iterative optimization |
| 6 | `w3a16_gptq` | 3 | GPTQ | ✅ | 3-bit weight quantization |
| 7 | `w2a16_gptq` | 2 | GPTQ | ✅ | 2-bit weight quantization |

## Metrik Evaluasi

- **Perplexity** — Kualitas language modeling (wikitext-2 test)
- **Throughput** — Token per detik
- **Latency TTFT** — Time to first token
- **Latency Per-token** — Rata-rata waktu per token
- **Latency E2E** — End-to-end generation latency
- **Peak GPU Memory** — VRAM maksimal
- **Model Size** — Ukuran on disk
- **Compression Ratio** — Rasio kompresi vs FP16
- **ROUGE-L** — Kualitas generasi vs baseline
- **Output Similarity** — Kesamaan output vs baseline

## Hardware Requirements

- **GPU**: NVIDIA T4 atau lebih tinggi
- **VRAM**: Minimum 16 GB
- **Python**: 3.9+

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Jalankan seluruh pipeline
bash run_all.sh

# Atau jalankan metode tertentu saja
python run_all.py --methods baseline_fp16 w4a16_gptq

# Hanya evaluasi (jika model sudah ada)
python run_all.py --skip-quantize

# Hanya generate chart
python visualize.py

# Lihat tabel perbandingan
python run_all.py --compare-only
```

## Struktur Direktori

```
├── config.py                # Konfigurasi global
├── requirements.txt         # Dependencies
├── run_all.sh               # Shell script runner
├── run_all.py               # Python orchestrator
├── evaluate.py              # Evaluasi komprehensif
├── visualize.py             # Visualisasi chart
├── quantize/
│   ├── base.py              # Utilities
│   ├── baseline_fp16.py     # Baseline FP16
│   ├── w8a8_int8.py         # W8A8 INT8
│   ├── w4a16_gptq.py        # W4A16 GPTQ
│   ├── w4a16_awq.py         # W4A16 AWQ
│   ├── w4a16_autoround.py   # W4A16 AutoRound
│   ├── w3a16_gptq.py        # W3A16 GPTQ (3-bit)
│   └── w2a16_gptq.py        # W2A16 GPTQ (2-bit)
├── models/                  # Output model terkuantisasi
└── results/                 # Hasil evaluasi & chart
```

## Output

Setelah pipeline selesai, hasil terdapat di folder `results/`:
- `eval_*.json` — Hasil evaluasi per metode
- `comparison_all.json` — Gabungan semua hasil
- `chart_*.png` — Visualisasi perbandingan
- `radar_comparison.png` — Radar chart multi-dimensi

## Konfigurasi

Edit `config.py` untuk mengubah:
- `MODEL_ID` — Model HuggingFace target
- `NUM_CALIBRATION_SAMPLES` — Jumlah sampel kalibrasi (default: 512)
- `MAX_SEQUENCE_LENGTH` — Panjang sekuens maksimal (default: 2048)
- `EVAL_NUM_SAMPLES` — Jumlah sampel evaluasi perplexity
- `GENERATION_MAX_NEW_TOKENS` — Max token generasi untuk throughput test
