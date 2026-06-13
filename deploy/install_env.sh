#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

VENV_DIR=${VENV_DIR:-.venv}
PIP_JOBS=${PIP_JOBS:-$(nproc)}
INSTALL_VEOMNI=${INSTALL_VEOMNI:-0}
INSTALL_FLASH_ATTN=${INSTALL_FLASH_ATTN:-1}

python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -U huggingface_hub hf_transfer

export MAX_JOBS="$PIP_JOBS"
if [[ "$INSTALL_FLASH_ATTN" == "0" ]]; then
  TMP_REQ=$(mktemp)
  grep -v '^flash-attn==' requirements.txt > "$TMP_REQ"
  python -m pip install -r "$TMP_REQ"
  rm -f "$TMP_REQ"
else
  python -m pip install -r requirements.txt
fi

if [[ "$INSTALL_VEOMNI" == "1" ]]; then
  python -m pip install --no-deps git+https://github.com/ByteDance-Seed/VeOmni.git@v0.1.10
fi

python - <<'PY'
import gradio, torch
print("python environment ready")
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cuda_available:", torch.cuda.is_available())
print("gradio:", gradio.__version__)
PY
