#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"

MODEL=bernini-full
MODEL_DIR=
DOWNLOAD=0
PORT=7860
GPUS=8
SHARE=1
WORKERS=${HF_WORKERS:-16}

usage() {
  cat <<'EOF'
Usage:
  bash deploy/quick_start.sh [options]

Options:
  --model bernini-full|bernini-r-14b|bernini-r-1.3b
  --model-dir PATH
  --download
  --port PORT
  --gpus N
  --workers N
  --no-share
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --download) DOWNLOAD=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --no-share) SHARE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

case "$MODEL" in
  bernini-r-1.3b) DEFAULT_MODEL_DIR=pretrained_models/Bernini-R-1.3B-Diffusers ;;
  bernini-r-14b) DEFAULT_MODEL_DIR=pretrained_models/Bernini-R-Diffusers ;;
  bernini-full) DEFAULT_MODEL_DIR=pretrained_models/Bernini-Diffusers ;;
  *) echo "unsupported --model: $MODEL" >&2; exit 2 ;;
esac
MODEL_DIR=${MODEL_DIR:-$DEFAULT_MODEL_DIR}

if [[ ! -x .venv/bin/python ]]; then
  if [[ "$MODEL" == "bernini-full" || "$GPUS" -gt 1 ]]; then
    INSTALL_VEOMNI=1 bash deploy/install_env.sh
  else
    bash deploy/install_env.sh
  fi
fi

source .venv/bin/activate

if [[ "$DOWNLOAD" == "1" ]]; then
  python deploy/download_models.py --model "$MODEL" --local-dir "$MODEL_DIR" --workers "$WORKERS"
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "model directory missing: $MODEL_DIR" >&2
  echo "rerun with --download or pass --model-dir PATH" >&2
  exit 1
fi

SHARE_ARG=
if [[ "$SHARE" == "1" ]]; then
  SHARE_ARG=--share
fi

export NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-none}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}

if [[ "$GPUS" -gt 1 || "$MODEL" == "bernini-full" ]]; then
  export FSDP=${FSDP:-1}
  ULYSSES=${ULYSSES:-$GPUS}
  torchrun --nproc-per-node "$GPUS" gradio_demo.py --ulysses "$ULYSSES" \
    --config "$MODEL_DIR" --port "$PORT" $SHARE_ARG
else
  python gradio_demo.py --config "$MODEL_DIR" --port "$PORT" $SHARE_ARG
fi
