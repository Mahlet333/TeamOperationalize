#!/usr/bin/env bash
# filepath: /Users/mahletatrsawandargei/Desktop/a2s_project/run_pipeline.sh
# run_pipeline.sh — Run the full A2S pipeline end-to-end.
#
# Usage: bash run_pipeline.sh [--skip-inference] [--demo]
#
# Options:
#   --skip-inference    Skip Step 3 (useful if you've already run inference)
#   --demo              Use synthetic data (no NormBank or API keys needed)

set -euo pipefail

SKIP_INFERENCE=0
DEMO=0

for arg in "$@"; do
  case $arg in
    --skip-inference) SKIP_INFERENCE=1 ;;
    --demo)           DEMO=1 ;;
  esac
done

echo "=============================================="
echo "  A2S Transfer Task — Full Pipeline"
echo "  CS-UH 3260 · NYU Abu Dhabi · Spring 2026"
echo "=============================================="

# Check if .venv exists
if [ ! -d ".venv" ]; then
  echo "⚠️  Virtual environment not found. Creating one..."
  python3 -m venv .venv
  echo "✅ Virtual environment created."
fi

# Activate the virtual environment
source .venv/bin/activate

# Install dependencies
echo ""
echo "Step 0: Installing dependencies..."
pip install -r requirements.txt -q

# Step 1: Dataset construction
echo ""
echo "Step 1: Dataset construction (NormBank sampling)..."
.venv/bin/python src/dataset_constructor.py

# Step 2: Item generation
echo ""
echo "Step 2: Item generation (A/B/C triples)..."
.venv/bin/python src/item_generator.py

if [ $SKIP_INFERENCE -eq 0 ]; then
  # Step 3: Inference
  echo ""
  echo "Step 3: Running inference across all models and levels..."
  if [ $DEMO -eq 1 ]; then
    echo "  (Demo mode: running only available models)"
  fi
  .venv/bin/python src/inference_engine.py
else
  echo ""
  echo "Step 3: SKIPPED (--skip-inference flag set)"
fi

# Step 4: Evaluation
echo ""
echo "Step 4: Computing metrics and McNemar's test..."
.venv/bin/python src/evaluator.py

# Step 5: Visualisation
echo ""
echo "Step 5: Generating figures..."
.venv/bin/python src/visualizer.py

echo ""
echo "=============================================="
echo "  Pipeline complete!"
echo "  Results:  results/metrics_summary.json"
echo "  Figures:  results/figures/"
echo "  Analysis: notebooks/error_analysis.ipynb"
echo "=============================================="