# Bernini Studio UI

A Gradio-first web UI and deployment handoff for
[ByteDance Bernini](https://github.com/bytedance/Bernini).

This repository keeps the official Bernini inference code structure, then adds
a more operator-friendly UI layer, launch scripts, environment setup, and model
download helpers. Model weights are intentionally not committed.

## What This Adds

Compared with the official Bernini Gradio demo, this UI focuses on repeatable
local operation:

- Chinese task labels and UI copy for the main generation/editing workflows.
- Preset examples wired to the bundled `assets/testcases` JSON files.
- Task-aware input routing for text, image, video, reference image, and mixed
  reference workflows.
- Full Bernini defaults alongside Bernini-R renderer defaults.
- Background pipeline loading status, live generation progress, and system
  status display.
- Recent output history for generated videos.
- Advanced controls for guidance weights, planning steps, VIT settings,
  block-swap options, and optional acceleration LoRA lists.
- Deployment helpers for venv creation, dependency installation, Hugging Face
  downloads, and one-command Gradio launch.

The local `gradio_demo.py` is about 1,383 lines versus the official 777-line
demo at the time this handoff was prepared, with roughly 700 added lines in
the UI/deployment workflow.

## Relationship To Official Bernini

This is not a new model and does not redistribute model weights. It is a web UI
and deployment wrapper around the official Apache-2.0 Bernini code and
checkpoints.

Use the official project for the paper, model card, baseline inference scripts,
and upstream implementation details:

- Code: https://github.com/bytedance/Bernini
- Full model: https://huggingface.co/ByteDance/Bernini-Diffusers
- Bernini-R renderer: https://huggingface.co/ByteDance/Bernini-R-Diffusers

## Quick Start

Create the environment:

```bash
bash deploy/install_env.sh
```

Download the full Bernini checkpoint:

```bash
source .venv/bin/activate
python deploy/download_models.py \
  --model bernini-full \
  --local-dir pretrained_models/Bernini-Diffusers \
  --workers 16
```

Launch the UI:

```bash
source .venv/bin/activate
python gradio_demo.py \
  --config pretrained_models/Bernini-Diffusers \
  --port 7860
```

For multi-GPU full Bernini:

```bash
source .venv/bin/activate
NPROC_PER_NODE=8 ULYSSES=8 \
torchrun --nproc-per-node 8 gradio_demo.py \
  --ulysses 8 \
  --config pretrained_models/Bernini-Diffusers \
  --port 7860 --share
```

The helper script combines those steps:

```bash
bash deploy/quick_start.sh --model bernini-full --download --port 7860
```

## Cloud Autostart

For platforms that execute scripts from `/start.d`, this repo includes:

```text
deploy/autostart_bernini_ui.sh
```

The current instance is configured with:

```text
/start.d/bernini-ui.sh
```

Default autostart behavior:

- project: `/workspace/bernini_full_ui_handoff`
- model: `pretrained_models/Bernini-Diffusers`
- port: `7860`
- GPUs: `4`
- Ulysses: `4`
- listen address: `0.0.0.0` from `gradio_demo.py`
- log file: `deploy/bernini_ui_7860.log`
- restart on crash: enabled
- model loading: lazy by default; the UI starts first and loads on first generation

Useful overrides:

```bash
export BERNINI_GPUS=4
export BERNINI_ULYSSES=4
export BERNINI_PORT=7860
export BERNINI_MODEL_DIR=/workspace/bernini_full_ui_handoff/pretrained_models/Bernini-Diffusers
export BERNINI_BACKGROUND_PRELOAD=1   # optional: start UI, then load model in background
export BERNINI_EAGER_LOAD=1           # optional: load model before opening UI
export BERNINI_RESTART=1
```

Dry-run without loading the model:

```bash
BERNINI_DRY_RUN=1 /start.d/bernini-ui.sh
```

## Models

Supported downloader names:

```bash
python deploy/download_models.py --model bernini-full
python deploy/download_models.py --model bernini-r-14b
python deploy/download_models.py --model bernini-r-1.3b
```

Default local paths:

- `pretrained_models/Bernini-Diffusers`
- `pretrained_models/Bernini-R-Diffusers`
- `pretrained_models/Bernini-R-1.3B-Diffusers`

Large model directories, virtual environments, caches, logs, and generated
outputs are excluded from git.

## Environment Notes

Recommended baseline:

- Python 3.11
- PyTorch 2.5.1 with CUDA 12.4
- NVIDIA GPU with enough VRAM for the selected model
- VeOmni for multi-GPU Ulysses sequence parallel inference

FlashAttention can be skipped when a prebuilt wheel is not available:

```bash
INSTALL_FLASH_ATTN=0 bash deploy/install_env.sh
```

Install VeOmni when using full Bernini or multi-GPU launch:

```bash
INSTALL_VEOMNI=1 bash deploy/install_env.sh
```

## Prompt Enhancer

Prompt enhancement is optional and uses an OpenAI-compatible endpoint:

```bash
export BERNINI_PE_API_KEY=...
export BERNINI_PE_BASE_URL=...
export BERNINI_PE_MODEL=...
```

## License

Apache License 2.0. This repository preserves the upstream Bernini license and
copyright headers.
