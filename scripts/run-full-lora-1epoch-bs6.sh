#!/usr/bin/env bash
set -euo pipefail

# Reproducible wrapper for the successful full 1-epoch LoRA run.
# Run from anywhere; delegates to ./scripts/run.sh at the repo root.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/Dataset-Cantonese-Training"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  else
    PYTHON_BIN=python3
  fi
fi
MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://localhost:5000}"
export PYTHON_BIN MLFLOW_TRACKING_URI

exec "$ROOT/scripts/run.sh" train \
  --config configs/experiments/lora_single.yaml \
  --init_model_path "$DATA/Qwen3-TTS-12Hz-0.6B-Base" \
  --train_jsonl "$DATA/train_prepared.jsonl" \
  --output_model_path "$DATA/output/lora-full-1epoch-bs6" \
  --batch_size 1 \
  --gradient_accumulation_steps 6 \
  --num_epochs 1 \
  --lr 2e-4 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --attn_implementation sdpa \
  --mlflow_tracking_uri "$MLFLOW_TRACKING_URI"
