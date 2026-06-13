# Bernini UI / Deploy Handoff

This package is a lightweight handoff for the next image. It intentionally
excludes model weights, virtual environments, caches, logs, and generated
outputs.

## What Is Included

- `gradio_demo.py`: the Gradio UI and local workflow customizations.
- `bernini/`: inference code, pipeline code, prompt enhancer, and helpers.
- `configs/`: model/config JSON files needed to launch supported layouts.
- `scripts/`: original per-task launch scripts.
- `assets/`: UI images and small bundled examples.
- `deploy/`: one-command install, model download, and launch helpers.
- `README.md`, `docs/`, `requirements.txt`, `pyproject.toml`, `LICENSE`.

## What Is Not Included

- `pretrained_models/`
- `models/`
- `.venv/`
- `.git/`
- `outputs/`, `results/`
- `*.safetensors`, `*.bin`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.gguf`
- Python caches and logs

## Fast Path For The Next Codex

From the unpacked repo root:

```bash
bash deploy/quick_start.sh --download --port 7860
```

If the model already exists locally:

```bash
bash deploy/quick_start.sh --model-dir pretrained_models/Bernini-Diffusers --port 7860
```

The default is full Bernini: `ByteDance/Bernini-Diffusers`, 8 GPUs, 8-way
Ulysses. Only pass `--model bernini-r-1.3b` or `--model bernini-r-14b` when you
explicitly want the renderer-only fallback.

## Model Download Notes

Use the downloader directly when you only need weights:

```bash
python deploy/download_models.py --model bernini-r-1.3b --local-dir pretrained_models/Bernini-R-1.3B-Diffusers --workers 16
python deploy/download_models.py --model bernini-r-14b --local-dir pretrained_models/Bernini-R-Diffusers --workers 16
python deploy/download_models.py --model bernini-full --local-dir pretrained_models/Bernini-Diffusers --workers 16
```

Recommended environment for faster transfer:

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HOME=${HF_HOME:-$PWD/.hf-cache}
```

If the target image has weak network access, download models to a mounted
volume outside the repo and pass `--model-dir /mnt/models/...`.

## Install Notes

`deploy/install_env.sh` creates `.venv` by default and installs pinned
dependencies from `requirements.txt`.

```bash
bash deploy/install_env.sh
```

Knobs:

- `VENV_DIR=.venv`: virtual environment path.
- `PIP_JOBS=8`: build job count passed via `MAX_JOBS`.
- `INSTALL_VEOMNI=1`: install Open-VeOmni for full Bernini or multi-GPU Ulysses.
- `INSTALL_FLASH_ATTN=0`: skip FlashAttention if the image cannot compile it.

## Launch Notes

Renderer UI:

```bash
python gradio_demo.py --config pretrained_models/Bernini-R-1.3B-Diffusers --port 7860
```

Multi-GPU renderer UI:

```bash
NPROC_PER_NODE=8 ULYSSES=8 \
torchrun --nproc-per-node 8 gradio_demo.py --ulysses 8 \
  --config pretrained_models/Bernini-R-Diffusers --port 7860 --share
```

Full Bernini UI:

```bash
NPROC_PER_NODE=8 ULYSSES=8 \
torchrun --nproc-per-node 8 gradio_demo.py --ulysses 8 \
  --config pretrained_models/Bernini-Diffusers --port 7860 --share
```

Prompt enhancer is optional. Set these only if needed:

```bash
export BERNINI_PE_API_KEY=...
export BERNINI_PE_BASE_URL=...
export BERNINI_PE_MODEL=...
```

## Practical Handoff Advice

Start with `bernini-r-1.3b` to validate Python, CUDA, Gradio, and the UI quickly.
Move to `bernini-r-14b` or `bernini-full` only after the small path launches.
Keep model directories outside git and outside future migration packages.
