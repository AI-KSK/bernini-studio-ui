#!/usr/bin/env python3
"""Parallel Hugging Face model downloader for Bernini handoffs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


MODEL_REPOS = {
    "bernini-r-1.3b": "ByteDance/Bernini-R-1.3B-Diffusers",
    "bernini-r-14b": "ByteDance/Bernini-R-Diffusers",
    "bernini-full": "ByteDance/Bernini-Diffusers",
    "wan22-base": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "bernini-r-separate": "ByteDance/Bernini-R",
}

DEFAULT_DIRS = {
    "bernini-r-1.3b": "pretrained_models/Bernini-R-1.3B-Diffusers",
    "bernini-r-14b": "pretrained_models/Bernini-R-Diffusers",
    "bernini-full": "pretrained_models/Bernini-Diffusers",
    "wan22-base": "pretrained_models/Wan2.2-T2V-A14B-Diffusers",
    "bernini-r-separate": "pretrained_models/Bernini-R",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODEL_REPOS), required=True)
    parser.add_argument("--local-dir", default=None)
    parser.add_argument("--workers", type=int, default=int(os.getenv("HF_WORKERS", "16")))
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token", default=os.getenv("HF_TOKEN"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".hf-cache"))

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is missing. Run: pip install -U huggingface_hub hf_transfer"
        ) from exc

    repo_id = MODEL_REPOS[args.model]
    local_dir = Path(args.local_dir or DEFAULT_DIRS[args.model])
    local_dir.mkdir(parents=True, exist_ok=True)

    print(f"repo: {repo_id}")
    print(f"local_dir: {local_dir}")
    print(f"workers: {args.workers}")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        max_workers=args.workers,
        revision=args.revision,
        token=args.token,
        resume_download=True,
    )
    print("download complete")


if __name__ == "__main__":
    main()
