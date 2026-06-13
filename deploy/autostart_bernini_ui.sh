#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=${BERNINI_PROJECT_DIR:-/workspace/bernini_full_ui_handoff}
VENV_DIR=${BERNINI_VENV_DIR:-"$PROJECT_DIR/.venv"}
MODEL_DIR=${BERNINI_MODEL_DIR:-"$PROJECT_DIR/pretrained_models/Bernini-Diffusers"}
PORT=${BERNINI_PORT:-7860}
GPUS=${BERNINI_GPUS:-4}
ULYSSES=${BERNINI_ULYSSES:-$GPUS}
HOST=${BERNINI_HOST:-0.0.0.0}
SHARE=${BERNINI_SHARE:-0}
BACKGROUND_PRELOAD=${BERNINI_BACKGROUND_PRELOAD:-0}
EAGER_LOAD=${BERNINI_EAGER_LOAD:-0}
RESTART=${BERNINI_RESTART:-1}
RESTART_DELAY=${BERNINI_RESTART_DELAY:-10}
LOG_FILE=${BERNINI_LOG_FILE:-"$PROJECT_DIR/deploy/bernini_ui_7860.log"}

cd "$PROJECT_DIR"

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "virtual environment missing: $VENV_DIR" >&2
  echo "run: bash deploy/install_env.sh" >&2
  exit 1
fi

if [[ ! -d "$MODEL_DIR" ]]; then
  echo "model directory missing: $MODEL_DIR" >&2
  exit 1
fi

source "$VENV_DIR/bin/activate"

export NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-none}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export FSDP=${FSDP:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}

mkdir -p "$(dirname "$LOG_FILE")"

cmd=(
  torchrun
  --nproc-per-node "$GPUS"
  gradio_demo.py
  --ulysses "$ULYSSES"
  --config "$MODEL_DIR"
  --port "$PORT"
)

# gradio_demo.py exposes Gradio's server_name argument in recent builds.
if "$VENV_DIR/bin/python" gradio_demo.py --help 2>/dev/null | grep -q -- "--server_name"; then
  cmd+=(--server_name "$HOST")
fi

if [[ "$SHARE" == "1" ]]; then
  cmd+=(--share)
fi

if [[ "$BACKGROUND_PRELOAD" == "1" ]]; then
  cmd+=(--background_preload)
fi

if [[ "$EAGER_LOAD" == "1" ]]; then
  cmd+=(--eager_load)
fi

echo "[$(date -Is)] Bernini UI autostart"
echo "project: $PROJECT_DIR"
echo "model: $MODEL_DIR"
echo "port: $PORT"
echo "gpus: $GPUS"
echo "ulysses: $ULYSSES"
echo "cuda visible devices: $CUDA_VISIBLE_DEVICES"
echo "background preload: $BACKGROUND_PRELOAD"
echo "eager load: $EAGER_LOAD"
echo "log: $LOG_FILE"
printf 'command:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "${BERNINI_DRY_RUN:-0}" == "1" ]]; then
  exit 0
fi

while true; do
  set +e
  {
    echo
    echo "[$(date -Is)] starting Bernini UI"
    printf 'command:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
    status=$?
    echo "[$(date -Is)] Bernini UI exited with status $status"
  } >> "$LOG_FILE" 2>&1
  set -e

  if [[ "$RESTART" != "1" ]]; then
    exit "$status"
  fi

  echo "[$(date -Is)] restart in ${RESTART_DELAY}s after status $status" >> "$LOG_FILE"
  sleep "$RESTART_DELAY"
done
