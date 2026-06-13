#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${1:-/workspace/bernini_ui_deploy_handoff.tar.gz}

cd "$ROOT_DIR"

tar \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='pretrained_models' \
  --exclude='models' \
  --exclude='outputs' \
  --exclude='results' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.log' \
  --exclude='*.tmp' \
  --exclude='*.safetensors' \
  --exclude='*.bin' \
  --exclude='*.pt' \
  --exclude='*.pth' \
  --exclude='*.ckpt' \
  --exclude='*.onnx' \
  --exclude='*.gguf' \
  -czf "$OUT" \
  README.md LICENSE pyproject.toml requirements.txt \
  gradio_demo.py infer_single_gpu.py infer_multi_gpu.py \
  bernini configs docs scripts assets deploy

echo "$OUT"
