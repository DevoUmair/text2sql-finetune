#!/usr/bin/env bash
# Start a vLLM server (OpenAI-compatible) on port 8000.
#
#   bash scripts/serve.sh           base model + adapter, so the page can compare both
#   bash scripts/serve.sh merged    only the merged model from "text2sql merge"
#
# Extra arguments go to vLLM: bash scripts/serve.sh adapter --gpu-memory-utilization 0.6
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-adapter}"
shift || true

case "$MODE" in
  adapter)
    MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
    NEEDED="outputs/adapter/adapter_config.json"
    STEP="text2sql train"
    MODE_ARGS=(--served-model-name base --enable-lora --max-lora-rank 64
               --lora-modules text2sql=outputs/adapter)
    ;;
  merged)
    MODEL="outputs/merged"
    NEEDED="outputs/merged/config.json"
    STEP="text2sql merge"
    MODE_ARGS=(--served-model-name text2sql)
    ;;
  *)
    echo "Usage: bash scripts/serve.sh [adapter|merged] [vLLM options]" >&2
    exit 1
    ;;
esac

if [ ! -f "$NEEDED" ]; then
  echo "$NEEDED not found. Run '$STEP' first." >&2
  exit 1
fi

exec vllm serve "$MODEL" "${MODE_ARGS[@]}" \
  --dtype half \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.85 \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-8000}" \
  "$@"
