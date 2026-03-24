#!/bin/bash
# ============================================================
# LLM Quantization Comparative Study — Run All Pipeline
# ============================================================
# Script ini menjalankan seluruh pipeline kuantisasi dan evaluasi.
# Gunakan: bash run_all.sh [OPTIONS]
#
# Options:
#   --skip-quantize    Lewati kuantisasi, hanya evaluasi
#   --skip-evaluate    Lewati evaluasi, hanya kuantisasi
#   --methods "m1 m2"  Pilih metode tertentu
#   --visualize-only   Hanya generate chart
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================================"
echo "  LLM QUANTIZATION COMPARATIVE STUDY"
echo "  Model: Qwen/Qwen3-0.6B"
echo "  Date: $(date)"
echo "============================================================"

# ---- Parse Arguments ----
VISUALIZE_ONLY=false
EXTRA_ARGS=""

for arg in "$@"; do
    if [ "$arg" = "--visualize-only" ]; then
        VISUALIZE_ONLY=true
    else
        EXTRA_ARGS="$EXTRA_ARGS $arg"
    fi
done

# ---- Visualize Only Mode ----
if [ "$VISUALIZE_ONLY" = true ]; then
    echo ""
    echo "[STEP] Generating visualization charts..."
    python visualize.py
    echo "[DONE] Charts saved to results/"
    exit 0
fi

# ---- Step 1: Install Dependencies ----
echo ""
echo "[STEP 1/4] Checking dependencies..."
pip install -q -r requirements.txt 2>/dev/null || {
    echo "[WARN] Failed to auto-install. Install manually: pip install -r requirements.txt"
}

# ---- Step 2: Run Quantization + Evaluation ----
echo ""
echo "[STEP 2/4] Running quantization and evaluation pipeline..."
echo ""

if [ -n "$EXTRA_ARGS" ]; then
    python run_all.py $EXTRA_ARGS
else
    # Jalankan semua metode secara default
    python run_all.py \
        --methods baseline_fp16 w8a8_int8 w4a16_gptq w4a16_awq w4a16_autoround w3a16_gptq w2a16_gptq
fi

# ---- Step 3: Generate Charts ----
echo ""
echo "[STEP 3/4] Generating visualization charts..."
python visualize.py

# ---- Step 4: Print Summary ----
echo ""
echo "[STEP 4/4] Final comparison table..."
python run_all.py --compare-only

echo ""
echo "============================================================"
echo "  PIPELINE COMPLETE!"
echo "  Results: results/"
echo "  Models:  models/"
echo "  Charts:  results/*.png"
echo "============================================================"
