#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN=python
  else
    PYTHON_BIN=python3
  fi
fi
CONFIG="${CONFIG:-configs/experiments/lora_single.yaml}"

usage() {
  cat <<'EOF'
Usage: ./scripts/run.sh <stage> [--config configs/experiments/lora_single.yaml] [stage args...]

Stages:
  cluster    Cluster speakers → data.raw_jsonl
  prepare    Duration filter, split, audio_codes
  train      LoRA or full fine-tune
  evaluate   WER/CER, speaker similarity, UTMOS
  serve      Gradio UI (serve.mode=app|app_adv) or CLI clone
  all        prepare → train → evaluate

Environment:
  PYTHON_BIN              Python executable (default: python)
  CONFIG                  Default YAML if --config is omitted
  MLFLOW_TRACKING_URI     Tracking server (default in YAML)

Examples:
  ./scripts/run.sh prepare --config configs/experiments/lora_single.yaml
  ./scripts/run.sh train --config configs/experiments/lora_multi.yaml
  ./scripts/run.sh all --config configs/experiments/lora_single.yaml
  CONFIG=configs/experiments/full_ft.yaml ./scripts/run.sh train
EOF
}

STAGE="${1:-}"
if [[ -z "$STAGE" || "$STAGE" == "-h" || "$STAGE" == "--help" ]]; then
  usage
  exit 0
fi
shift

has_config=0
for arg in "$@"; do
  if [[ "$arg" == "--config" || "$arg" == --config=* ]]; then
    has_config=1
    break
  fi
done

cfg_args=()
if [[ "$has_config" -eq 0 ]]; then
  cfg_args=(--config "$CONFIG")
fi

run_module() {
  local module="$1"
  shift
  "$PYTHON_BIN" -m "$module" "${cfg_args[@]}" "$@"
}

case "$STAGE" in
  cluster)
    run_module qwen3_tts_ft.data.cluster "$@"
    ;;
  prepare)
    run_module qwen3_tts_ft.data.prepare "$@"
    ;;
  train)
    run_module qwen3_tts_ft.train "$@"
    ;;
  evaluate|eval)
    run_module qwen3_tts_ft.eval "$@"
    ;;
  serve)
    run_module qwen3_tts_ft.serve "$@"
    ;;
  all)
    run_module qwen3_tts_ft.data.prepare "$@"
    run_module qwen3_tts_ft.train "$@"
    run_module qwen3_tts_ft.eval "$@"
    ;;
  *)
    printf 'Unknown stage: %s\n\n' "$STAGE" >&2
    usage >&2
    exit 1
    ;;
esac
