#!/usr/bin/env bash
# Linux + NVIDIA GPU: create two environments, one for training and one for vLLM.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v nvidia-smi >/dev/null || ! nvidia-smi; then
  echo "No working NVIDIA driver found. Install it first, then run this again." >&2
  exit 1
fi

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --torch-backend=auto -e ".[train,app,dev]"

[ -d .venv-vllm ] || uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python --torch-backend=auto -e ".[vllm]"

.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'torch cannot see the GPU'"
.venv/bin/python -m pytest -q
echo "Setup finished."
