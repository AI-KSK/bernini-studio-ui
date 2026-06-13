# Copyright (c) 2026 Bytedance Ltd. and/or its affiliate
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bernini / Bernini-R Gradio demo.

One task type per request; the guidance mode is derived automatically from
the task type (see ``GUIDANCE_MODE_BY_TASK`` below). Image tasks (``t2i`` /
``i2i``) force ``num_frames=1`` regardless of the UI slider.

Single-GPU:
    python gradio_demo.py \\
        --high_noise_ckpt <path-or-hf-repo> --low_noise_ckpt <path-or-hf-repo>

Single-GPU full Bernini:
    python gradio_demo.py \\
        --config ByteDance/Bernini-Diffusers

Multi-GPU with Ulysses sequence parallel (Open-VeOmni required):
    torchrun --nproc-per-node 8 gradio_demo.py --ulysses 8 \\
        --high_noise_ckpt <path-or-hf-repo> --low_noise_ckpt <path-or-hf-repo> \\
        --port 7860 --share

Multi-GPU full Bernini with Ulysses sequence parallel:
    torchrun --nproc-per-node 8 gradio_demo.py --ulysses 8 \\
        --config ByteDance/Bernini-Diffusers \\
        --port 7860 --share
"""

import argparse
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
import traceback
from datetime import datetime, timedelta

import gradio as gr
import psutil
import torch
import torch.distributed as dist
from transformers import PretrainedConfig

from bernini.cli import DEFAULT_NEG_PROMPT, GUIDANCE_MODES, build_pipeline
from bernini.pipeline import BerniniPipeline
from bernini.prompt_enhancer import get_system_prompt_for_task


logger = logging.getLogger("bernini.gradio")


# Task types backed by assets/testcases/. Selecting one of these in the UI
# fully determines the guidance mode below.
TASK_TYPE_CHOICES = ["t2i", "t2v", "i2i", "v2v", "mv2v", "r2v", "rv2v", "ads2v"]
TASK_TYPE_LABELS = {
    "t2i": "文生图（t2i）",
    "t2v": "文生视频（t2v）",
    "i2i": "图像编辑/图生图（i2i）",
    "v2v": "视频编辑/视频生视频（v2v）",
    "mv2v": "多视频参考生成（mv2v）",
    "r2v": "参考图生视频（r2v）",
    "rv2v": "参考图 + 视频生成（rv2v）",
    "ads2v": "广告视频生成（ads2v）",
}
TASK_TYPE_DROPDOWN_CHOICES = [(TASK_TYPE_LABELS[t], t) for t in TASK_TYPE_CHOICES]

PRESET_CASE_FILES = [
    ("文生图：梵高风格柯基", "assets/testcases/t2i/t2i.json"),
    ("文生视频：弹吉他的北极熊", "assets/testcases/t2v/t2v.json"),
    ("图像编辑：移除窗前自行车", "assets/testcases/i2i/i2i.json"),
    ("视频编辑：雪路右侧添加雪人", "assets/testcases/v2v/v2v_case1.json"),
    ("多视频参考：人物蹲下靠近狗", "assets/testcases/v2v/v2v_case2.json"),
    ("视频编辑：机器人替换为机器狗", "assets/testcases/v2v/v2v_case3.json"),
    ("参考图生视频：海边长椅雕像穿搭", "assets/testcases/r2v/r2v.json"),
    ("参考图+视频：替换外搭衬衫", "assets/testcases/rv2v/rv2v_case1.json"),
    ("广告视频：把视频放到电脑屏幕", "assets/testcases/rv2v/rv2v_case2.json"),
]

# Derived from the case files under assets/testcases/<task>/*.json.
GUIDANCE_MODE_BY_TASK = {
    "t2i":   "t2v_apg",
    "t2v":   "t2v_apg",
    "i2i":   "v2v",
    "v2v":   "v2v_apg",
    "mv2v":  "v2v_apg",
    "r2v":   "r2v_apg",
    "rv2v":  "rv2v",
    "ads2v": "v2v_apg",
}
GUIDANCE_MODE_LABELS = {
    "t2v_apg": "文生视频 APG 引导（t2v_apg）",
    "v2v": "视频/图像编辑引导（v2v）",
    "v2v_chain": "视频编辑链式引导（v2v_chain）",
    "t2v": "文生视频基础引导（t2v）",
    "v2v_apg": "视频编辑 APG 引导（v2v_apg）",
    "r2v_apg": "参考图生视频 APG 引导（r2v_apg）",
    "rv2v": "参考图 + 视频引导（rv2v）",
    "vae_txt_vit_wapg": "完整 Bernini 多模态 WAPG 引导（vae_txt_vit_wapg）",
    "rv2v_wapg": "参考图/视频 WAPG 引导（rv2v_wapg）",
}
GUIDANCE_MODE_DROPDOWN_CHOICES = [
    (GUIDANCE_MODE_LABELS.get(mode, f"{mode}"), mode) for mode in GUIDANCE_MODES
]

# Which media inputs each task consumes. `image_role` decides how the single-
# image tab is interpreted: "source" routes it to the pipeline's `image` slot
# (the editing source, used by i2i); "reference" merges it into `images` so
# the user can drop one ref image without opening the gallery tab; "none" is
# discarded.
TASK_INPUTS = {
    "t2i":   {"video": False, "image_role": "none",      "images": False},
    "t2v":   {"video": False, "image_role": "none",      "images": False},
    "i2i":   {"video": False, "image_role": "source",    "images": False},
    "v2v":   {"video": True,  "image_role": "none",      "images": False},
    "mv2v":  {"video": True,  "image_role": "none",      "images": False},
    "r2v":   {"video": False, "image_role": "reference", "images": True},
    "rv2v":  {"video": True,  "image_role": "reference", "images": True},
    "ads2v": {"video": True,  "image_role": "reference", "images": True},
}

IMAGE_TASKS = {"t2i", "i2i"}

BASE_TASK_DEFAULTS = {
    "max_image_size": 848,
    "num_inference_steps": 8,
    "num_frames": 81,
    "flow_shift": 5.0,
    "seed": 42,
    "fps": 16,
    "height": 480,
    "width": 848,
    "omega_vid": 1.25,
    "omega_img": 4.5,
    "omega_txt": 4.0,
    "omega_tgt": 0.5,
    "omega_scale": 0.8,
    "eta": 0.5,
    "momentum": 0.0,
    "planning_step": 25,
    "vit_txt_cfg": 1.2,
    "vit_img_cfg": 1.0,
    "vit_denoising_step": 5,
    "block_swap_blocks_per_group": 1,
    "block_swap_fp8_storage": True,
    "acceleration_lora_enabled": True,
    "acceleration_lora_high_list": "\n".join([
        "models/loras/LoRAs/Wan22_UnifiedReward/Wan22_T2V_UnifiedReward-Flex_LoRA_HIGH_rank64_bf16.safetensors | 1",
        "models/loras/wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors | 1",
        "models/loras/Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank128_bf16.safetensors | 3",
    ]),
    "acceleration_lora_low_list": "\n".join([
        "models/loras/LoRAs/Wan22_UnifiedReward/Wan22_T2V_UnifiedReward-Flex_LoRA_LOW_rank64_bf16.safetensors | 1",
        "models/loras/wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors | 1",
        "models/loras/Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank128_bf16.safetensors | 1",
    ]),
}

RENDERER_TASK_DEFAULTS = {
    "t2i": {"num_frames": 1, "guidance_mode": "t2v_apg"},
    "i2i": {"num_frames": 1, "guidance_mode": "v2v"},
    "t2v": {"guidance_mode": "t2v_apg"},
    "v2v": {"guidance_mode": "v2v_apg"},
    "mv2v": {"guidance_mode": "v2v_apg"},
    "r2v": {"guidance_mode": "r2v_apg"},
    "rv2v": {"guidance_mode": "rv2v"},
    "ads2v": {"guidance_mode": "v2v_apg"},
}

FULL_BERNINI_TASK_DEFAULTS = {
    "t2i": {
        "guidance_mode": "vae_txt_vit_wapg",
        "num_frames": 1,
        "max_image_size": 842,
        "height": 512,
        "width": 512,
        "num_inference_steps": 8,
        "omega_vid": 1.0,
        "omega_img": 1.0,
        "omega_txt": 1.0,
        "omega_tgt": 1.0,
        "omega_scale": 1.0,
    },
    "i2i": {
        "guidance_mode": "vae_txt_vit_wapg",
        "num_frames": 1,
        "max_image_size": 842,
        "height": 512,
        "width": 512,
        "num_inference_steps": 8,
        "omega_vid": 1.25,
        "omega_img": 1.25,
        "omega_txt": 1.0,
        "omega_tgt": 0.5,
        "omega_scale": 0.75,
    },
    "t2v": {
        "guidance_mode": "vae_txt_vit_wapg",
        "num_frames": 81,
        "max_image_size": 842,
        "height": 480,
        "width": 848,
        "num_inference_steps": 8,
        "omega_vid": 1.0,
        "omega_img": 1.0,
        "omega_txt": 1.0,
        "omega_tgt": 1.0,
        "omega_scale": 1.0,
    },
    "v2v": {
        "guidance_mode": "vae_txt_vit_wapg",
        "num_frames": 81,
        "max_image_size": 848,
        "num_inference_steps": 8,
        "omega_vid": 1.25,
        "omega_img": 1.25,
        "omega_txt": 1.0,
        "omega_tgt": 0.5,
        "omega_scale": 0.75,
    },
    "mv2v": {
        "guidance_mode": "vae_txt_vit_wapg",
        "num_frames": 81,
        "max_image_size": 848,
        "num_inference_steps": 8,
        "omega_vid": 1.25,
        "omega_img": 1.25,
        "omega_txt": 1.0,
        "omega_tgt": 0.5,
        "omega_scale": 0.75,
    },
    "rv2v": {
        "guidance_mode": "rv2v_wapg",
        "num_frames": 81,
        "max_image_size": 842,
        "num_inference_steps": 8,
        "omega_vid": 0.75,
        "omega_img": 3.0,
        "omega_txt": 1.0,
        "omega_tgt": 1.5,
        "omega_scale": 0.75,
    },
    "r2v": {
        "guidance_mode": "rv2v_wapg",
        "num_frames": 81,
        "max_image_size": 842,
        "num_inference_steps": 8,
        "omega_vid": 1.25,
        "omega_img": 2.5,
        "omega_txt": 1.0,
        "omega_tgt": 1.5,
        "omega_scale": 0.8,
    },
    "ads2v": {
        "guidance_mode": "vae_txt_vit_wapg",
        "num_frames": 81,
        "max_image_size": 848,
        "num_inference_steps": 8,
        "omega_vid": 1.25,
        "omega_img": 1.25,
        "omega_txt": 1.0,
        "omega_tgt": 0.5,
        "omega_scale": 0.75,
    },
}


# Filled in main().
PIPELINE = None
DEVICE = None
SAVE_BASE = None
REWRITER = None
ARGS = None
PIPELINE_IS_FULL = False
PIPELINE_LOAD_LOCK = threading.Lock()
PIPELINE_LOAD_STATE = "未加载"
PIPELINE_LOAD_ERROR = None
PIPELINE_LOAD_STARTED_AT = None
GENERATION_PROGRESS = 0
GENERATION_STATUS = "空闲"
GENERATION_OUTPUT_PATH = None


def _is_full_bernini_pipeline() -> bool:
    if PIPELINE is not None:
        return isinstance(PIPELINE, BerniniPipeline)
    return PIPELINE_IS_FULL


def _detect_full_pipeline(config_path: str) -> bool:
    try:
        config_dict, _ = PretrainedConfig.get_config_dict(config_path)
        return config_dict.get("model_type") == "bernini"
    except Exception as e:  # noqa: BLE001
        logger.warning("could not inspect config '%s' before lazy load: %s", config_path, e)
        return False


def _latest_checkpoint_load_percent():
    log_path = os.path.join(os.getcwd(), "bernini_gradio.log")
    try:
        with open(log_path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 262144), os.SEEK_SET)
            text = f.read().decode("utf-8", errors="ignore")
    except OSError:
        return None
    matches = re.findall(r"Loading checkpoint shards:\s+(\d+)%", text)
    if not matches:
        return None
    return int(matches[-1])


def _start_pipeline_load_progress_monitor(stop_event):
    def _worker():
        while not stop_event.is_set():
            if PIPELINE_LOAD_STATE != "正在加载" or PIPELINE is not None:
                return
            pct = _latest_checkpoint_load_percent()
            elapsed = int(time.time() - PIPELINE_LOAD_STARTED_AT) if PIPELINE_LOAD_STARTED_AT else 0
            if pct is None:
                progress = min(12, 5 + elapsed // 20)
                status = f"首次加载完整 Bernini 权重中：已等待 {elapsed} 秒，正在初始化组件..."
            else:
                progress = 5 + pct * 0.25
                status = f"首次加载完整 Bernini 权重中：checkpoint 分片 {pct}%（已等待 {elapsed} 秒）"
            _set_generation_progress(progress, status)
            stop_event.wait(2)

    thread = threading.Thread(target=_worker, name="bernini-load-progress", daemon=True)
    thread.start()
    return thread


def _ensure_pipeline_loaded(progress_callback=None):
    global PIPELINE, PIPELINE_LOAD_STATE, PIPELINE_LOAD_ERROR, PIPELINE_LOAD_STARTED_AT
    if PIPELINE is not None:
        return
    with PIPELINE_LOAD_LOCK:
        if PIPELINE is not None:
            return
        PIPELINE_LOAD_STATE = "正在加载"
        PIPELINE_LOAD_ERROR = None
        PIPELINE_LOAD_STARTED_AT = time.time()
        load_stop_event = threading.Event()
        load_monitor = _start_pipeline_load_progress_monitor(load_stop_event)
        if progress_callback is not None:
            _progress_callback(progress_callback, 0.05, "首次运行：正在加载完整 Bernini 模型权重...")
        logger.info("lazy-loading pipeline from config: %s", ARGS.config)
        try:
            PIPELINE = build_pipeline(ARGS, DEVICE)
        except Exception as e:  # noqa: BLE001
            PIPELINE_LOAD_STATE = "加载失败"
            PIPELINE_LOAD_ERROR = str(e)
            raise
        finally:
            load_stop_event.set()
            load_monitor.join(timeout=1)
        PIPELINE_LOAD_STATE = "已加载"
        logger.info(
            "loaded pipeline: %s",
            "BerniniPipeline" if _is_full_bernini_pipeline() else "BerniniRendererPipeline",
        )
        if progress_callback is not None:
            _progress_callback(progress_callback, 0.30, "模型加载完成，开始生成...")


def _set_generation_progress(percent: float, status: str):
    global GENERATION_PROGRESS, GENERATION_STATUS
    GENERATION_PROGRESS = max(0, min(100, int(round(percent))))
    GENERATION_STATUS = status


def _progress_callback(progress, fraction: float, desc: str):
    _set_generation_progress(fraction * 100, desc)
    progress(fraction, desc=desc)


def _start_background_preload():
    def _worker():
        logger.info("background preload started")
        try:
            _ensure_pipeline_loaded()
        except Exception as e:  # noqa: BLE001
            logger.error("background preload failed: %s\n%s", e, traceback.format_exc())
        else:
            logger.info("background preload finished")

    thread = threading.Thread(target=_worker, name="bernini-background-preload", daemon=True)
    thread.start()


def _pipeline_is_background_loading() -> bool:
    return PIPELINE is None and PIPELINE_LOAD_STATE == "正在加载" and PIPELINE_LOAD_LOCK.locked()


def _task_defaults(task_type: str) -> dict:
    defaults = dict(BASE_TASK_DEFAULTS)
    table = FULL_BERNINI_TASK_DEFAULTS if _is_full_bernini_pipeline() else RENDERER_TASK_DEFAULTS
    defaults.update(table.get(task_type, {}))
    defaults.setdefault("guidance_mode", GUIDANCE_MODE_BY_TASK.get(task_type))
    return defaults


def _parse_lora_list(value, fallback):
    text = value if value not in (None, "") else fallback
    entries = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "|" in line:
            path, strength = line.rsplit("|", 1)
        else:
            path, strength = line, "1"
        path = path.strip()
        if not path:
            continue
        try:
            strength = float(strength.strip())
        except ValueError:
            strength = 1.0
        if strength != 0:
            entries.append((path, strength))
    return entries


def _preset_choices():
    choices = [("不使用预设", None)]
    for label, path in PRESET_CASE_FILES:
        if os.path.exists(path):
            choices.append((label, path))
    return choices


def _load_preset_case(case_path: str) -> dict:
    with open(case_path, "r", encoding="utf-8") as f:
        case = json.load(f)
    base_dir = os.path.dirname(case_path)

    def _resolve(path):
        if not path:
            return path
        if os.path.isabs(path) or os.path.exists(path):
            return path
        return os.path.normpath(os.path.join(base_dir, path))

    if isinstance(case.get("video"), list):
        case["video"] = [_resolve(path) for path in case["video"]]
    elif case.get("video"):
        case["video"] = _resolve(case["video"])
    if case.get("image"):
        case["image"] = _resolve(case["image"])
    if isinstance(case.get("images"), list):
        case["images"] = [_resolve(path) for path in case["images"]]
    return case


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _coerce_video_paths(video_input):
    """gr.File(file_count='multiple') hands us a list of dicts / paths / None."""
    if not video_input:
        return None
    if isinstance(video_input, str):
        return [video_input]
    if isinstance(video_input, list):
        out = []
        for v in video_input:
            if v is None:
                continue
            if isinstance(v, str):
                out.append(v)
            elif hasattr(v, "name"):
                out.append(v.name)
            elif isinstance(v, dict) and v.get("path"):
                out.append(v["path"])
        return out or None
    return None


def _coerce_gallery_paths(gallery_input):
    """gr.Gallery returns a list of (path, caption) tuples."""
    if not gallery_input:
        return None
    out = []
    for item in gallery_input:
        if isinstance(item, (list, tuple)) and item:
            item = item[0]
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict) and item.get("path"):
            out.append(item["path"])
        elif hasattr(item, "name"):
            out.append(item.name)
    return out or None


def _output_path(task_type: str) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    ext = "png" if task_type in IMAGE_TASKS else "mp4"
    return os.path.join(SAVE_BASE, f"{task_type}_{ts}.{ext}")


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def _history_video_records(limit: int = 20):
    output_dir = SAVE_BASE or os.path.join(os.getcwd(), "outputs", "gradio")
    records = []
    try:
        entries = os.scandir(output_dir)
    except OSError:
        return records
    with entries:
        for entry in entries:
            if not entry.is_file():
                continue
            if os.path.splitext(entry.name)[1].lower() not in {".mp4", ".webm", ".mov", ".mkv"}:
                continue
            try:
                stat = entry.stat()
            except OSError:
                continue
            records.append((stat.st_mtime, stat.st_size, entry.path))
    return sorted(records, reverse=True)[:limit]


def _history_video_choices(records=None):
    choices = []
    for mtime, size, path in records if records is not None else _history_video_records():
        when = datetime.fromtimestamp(mtime).strftime("%m-%d %H:%M:%S")
        choices.append((f"{when} | {_format_size(size)} | {os.path.basename(path)}", path))
    return choices


def _history_video_text(records=None) -> str:
    records = records if records is not None else _history_video_records()
    if not records:
        return "暂无历史视频。"
    lines = []
    for mtime, size, path in records:
        when = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f"{when} | {_format_size(size)} | {path}")
    return "\n".join(lines)


def _refresh_history_videos(preferred_path=None):
    records = _history_video_records()
    choices = _history_video_choices(records)
    paths = [path for _, _, path in records]
    selected = preferred_path if preferred_path in paths else (paths[0] if paths else None)
    return gr.update(choices=choices, value=selected), selected, selected, _history_video_text(records)


def _select_history_video(path):
    return path, path


def _build_kwargs(
    prompt,
    task_type,
    video_input,
    image_input,
    gallery_input,
    guidance_mode,
    max_image_size,
    num_inference_steps,
    num_frames,
    flow_shift,
    seed,
    fps,
    height,
    width,
    omega_vid,
    omega_img,
    omega_txt,
    omega_tgt,
    omega_scale,
    eta,
    momentum,
    planning_step,
    vit_txt_cfg,
    vit_img_cfg,
    vit_denoising_step,
    block_swap_blocks_per_group,
    block_swap_fp8_storage,
    acceleration_lora_enabled,
    acceleration_lora_high_list,
    acceleration_lora_low_list,
):
    needs = TASK_INPUTS[task_type]
    video = _coerce_video_paths(video_input) if needs["video"] else None
    images = _coerce_gallery_paths(gallery_input) if needs["images"] else None
    image = None
    if needs["image_role"] == "source":
        image = image_input or None
    elif needs["image_role"] == "reference" and image_input:
        # Treat the single-image tab as one more reference image so the user
        # does not have to use the gallery tab just for one ref.
        images = [image_input] + (images or [])

    # Image tasks must run with a single frame; surface that here instead of
    # silently honouring whatever the slider was set to.
    if task_type in IMAGE_TASKS:
        num_frames = 1

    task_defaults = _task_defaults(task_type)

    return dict(
        prompt=prompt or "",
        neg_prompt=DEFAULT_NEG_PROMPT,
        video=video,
        image=image,
        images=images,
        max_image_size=int(max_image_size if max_image_size is not None else task_defaults["max_image_size"]),
        num_inference_steps=int(num_inference_steps if num_inference_steps is not None else task_defaults["num_inference_steps"]),
        num_frames=int(num_frames if num_frames is not None else task_defaults["num_frames"]),
        flow_shift=float(flow_shift if flow_shift is not None else task_defaults["flow_shift"]),
        seed=int(seed if seed is not None else task_defaults["seed"]),
        fps=int(fps if fps is not None else task_defaults["fps"]),
        height=int(height if height is not None else task_defaults["height"]),
        width=int(width if width is not None else task_defaults["width"]),
        guidance_mode=guidance_mode or task_defaults["guidance_mode"],
        omega_vid=float(omega_vid if omega_vid is not None else task_defaults["omega_vid"]),
        omega_img=float(omega_img if omega_img is not None else task_defaults["omega_img"]),
        omega_txt=float(omega_txt if omega_txt is not None else task_defaults["omega_txt"]),
        omega_tgt=float(omega_tgt if omega_tgt is not None else task_defaults["omega_tgt"]),
        omega_scale=float(omega_scale if omega_scale is not None else task_defaults["omega_scale"]),
        eta=float(eta if eta is not None else task_defaults["eta"]),
        momentum=float(momentum if momentum is not None else task_defaults["momentum"]),
        planning_step=int(planning_step if planning_step is not None else task_defaults["planning_step"]),
        vit_txt_cfg=float(vit_txt_cfg if vit_txt_cfg is not None else task_defaults["vit_txt_cfg"]),
        vit_img_cfg=float(vit_img_cfg if vit_img_cfg is not None else task_defaults["vit_img_cfg"]),
        vit_denoising_step=int(vit_denoising_step if vit_denoising_step is not None else task_defaults["vit_denoising_step"]),
        block_swap_blocks_per_group=int(
            block_swap_blocks_per_group
            if block_swap_blocks_per_group is not None
            else task_defaults["block_swap_blocks_per_group"]
        ),
        block_swap_fp8_storage=bool(
            block_swap_fp8_storage
            if block_swap_fp8_storage is not None
            else task_defaults["block_swap_fp8_storage"]
        ),
        acceleration_lora_enabled=bool(
            acceleration_lora_enabled
            if acceleration_lora_enabled is not None
            else task_defaults["acceleration_lora_enabled"]
        ),
        acceleration_lora_high_loras=_parse_lora_list(
            acceleration_lora_high_list,
            task_defaults["acceleration_lora_high_list"],
        ),
        acceleration_lora_low_loras=_parse_lora_list(
            acceleration_lora_low_list,
            task_defaults["acceleration_lora_low_list"],
        ),
        system_prompt=get_system_prompt_for_task(task_type),
    )


def _broadcast(request):
    if dist.is_initialized() and dist.get_world_size() > 1:
        data = [request]
        dist.broadcast_object_list(data, src=0, device=torch.device("cpu"))


def _run_pipeline(task_type: str, *, write_output: bool, kwargs: dict):
    if _is_full_bernini_pipeline():
        full_kwargs = dict(kwargs)
        if isinstance(full_kwargs.get("video"), list):
            full_kwargs["video"] = [v for v in full_kwargs["video"] if v is not None]
            if len(full_kwargs["video"]) == 0:
                full_kwargs["video"] = None
            elif len(full_kwargs["video"]) == 1:
                full_kwargs["video"] = full_kwargs["video"][0]
        return PIPELINE(task_type, write_output=write_output, **full_kwargs)
    kwargs = dict(kwargs)
    kwargs.pop("progress_callback", None)
    return PIPELINE(write_output=write_output, **kwargs)


def _run_pe_on_rank0(task_type, prompt, video, image, images):
    if REWRITER is None:
        return prompt
    try:
        rewritten = REWRITER(task_type, prompt, video=video, image=image, images=images)
    except Exception as e:  # noqa: BLE001
        logger.warning("PE failed (%s); using the raw prompt", e)
        return prompt
    return (rewritten or prompt).strip() or prompt


def _task_display_name(task_type: str) -> str:
    return TASK_TYPE_LABELS.get(task_type, task_type)


def _system_status_text() -> str:
    if PIPELINE_LOAD_ERROR:
        model_line = f"模型状态：{PIPELINE_LOAD_STATE}（{PIPELINE_LOAD_ERROR}）"
    else:
        model_line = f"模型状态：{PIPELINE_LOAD_STATE}"
    try:
        cpu = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        lines = [
            model_line,
            f"CPU：{cpu:.0f}% | 内存：{mem.used / (1024 ** 3):.1f}/{mem.total / (1024 ** 3):.1f} GB（{mem.percent:.0f}%）"
        ]
    except Exception as e:  # noqa: BLE001
        lines = [model_line, f"CPU/内存：读取失败：{e}"]

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
        for row in result.stdout.strip().splitlines():
            idx, name, util, used, total, temp, power = [part.strip() for part in row.split(",")]
            lines.append(
                f"GPU {idx}：{name} | 利用率 {util}% | 显存 {int(float(used))}/{int(float(total))} MB | "
                f"温度 {temp}C | 功耗 {float(power):.0f}W"
            )
    except Exception as e:  # noqa: BLE001
        lines.append(f"GPU：读取失败：{e}")
    return "\n".join(lines)


def _live_status_update():
    status = GENERATION_STATUS
    if GENERATION_OUTPUT_PATH:
        status = f"{status}\n当前输出：{GENERATION_OUTPUT_PATH}"
    return _system_status_text(), gr.update(value=GENERATION_PROGRESS), gr.update(value=status)


# ---------------------------------------------------------------------------
# rank 0 handler / worker loop
# ---------------------------------------------------------------------------

def generate_handler(
    prompt,
    task_type,
    video_input,
    image_input,
    gallery_input,
    use_pe,
    guidance_mode,
    max_image_size,
    num_inference_steps,
    num_frames,
    flow_shift,
    seed,
    fps,
    height,
    width,
    omega_vid,
    omega_img,
    omega_txt,
    omega_tgt,
    omega_scale,
    eta,
    momentum,
    planning_step,
    vit_txt_cfg,
    vit_img_cfg,
    vit_denoising_step,
    block_swap_blocks_per_group,
    block_swap_fp8_storage,
    acceleration_lora_enabled,
    acceleration_lora_high_list,
    acceleration_lora_low_list,
    progress=gr.Progress(),
):
    global GENERATION_OUTPUT_PATH
    if not task_type:
        gr.Warning("请先选择任务类型。")
        _set_generation_progress(0, "请先选择任务类型。")
        history_dropdown, history_video, history_file, history_text = _refresh_history_videos()
        return None, None, "", 0, "请先选择任务类型。", history_dropdown, history_video, history_file, history_text
    if not (prompt or "").strip():
        gr.Warning("请输入提示词。")
        _set_generation_progress(0, "请输入提示词。")
        history_dropdown, history_video, history_file, history_text = _refresh_history_videos()
        return None, None, "", 0, "请输入提示词。", history_dropdown, history_video, history_file, history_text
    if _pipeline_is_background_loading():
        msg = "完整 Bernini 模型仍在后台加载，请等待“模型状态：已加载”后再点击生成。"
        gr.Warning(msg)
        _set_generation_progress(0, msg)
        history_dropdown, history_video, history_file, history_text = _refresh_history_videos()
        return None, None, "", 0, msg, history_dropdown, history_video, history_file, history_text

    kwargs = _build_kwargs(
        prompt, task_type, video_input, image_input, gallery_input,
        guidance_mode,
        max_image_size, num_inference_steps, num_frames, flow_shift,
        seed, fps, height, width,
        omega_vid, omega_img, omega_txt, omega_tgt, omega_scale, eta, momentum,
        planning_step, vit_txt_cfg, vit_img_cfg, vit_denoising_step,
        block_swap_blocks_per_group,
        block_swap_fp8_storage,
        acceleration_lora_enabled,
        acceleration_lora_high_list,
        acceleration_lora_low_list,
    )

    if use_pe and REWRITER is not None:
        progress(0.02, desc=f"GPT 提示词增强中（{_task_display_name(task_type)}）...")
        kwargs["prompt"] = _run_pe_on_rank0(
            task_type=task_type,
            prompt=kwargs["prompt"],
            video=kwargs["video"],
            image=kwargs["image"],
            images=kwargs["images"],
        )

    kwargs["output_path"] = _output_path(task_type)
    GENERATION_OUTPUT_PATH = kwargs["output_path"]
    kwargs["progress_callback"] = lambda fraction, desc=None: _progress_callback(
        progress,
        fraction,
        desc or "生成中...",
    )

    ws = dist.get_world_size() if dist.is_initialized() else 1
    _progress_callback(progress, 0.05, f"正在分发到 {ws} 张 GPU...")

    logger.info(
        "[handler] task=%s guidance_mode=%s steps=%d frames=%d size=%dx%d",
        task_type, kwargs["guidance_mode"], kwargs["num_inference_steps"],
        kwargs["num_frames"], kwargs["width"], kwargs["height"],
    )

    _ensure_pipeline_loaded(progress)

    worker_kwargs = dict(kwargs)
    worker_kwargs.pop("progress_callback", None)
    _broadcast({"action": "generate", "task_type": task_type, "kwargs": worker_kwargs})

    try:
        output_path = _run_pipeline(task_type, write_output=True, kwargs=kwargs)
    except Exception as e:  # noqa: BLE001
        logger.error("generate failed: %s\n%s", e, traceback.format_exc())
        _set_generation_progress(GENERATION_PROGRESS, f"生成失败：{e}")
        history_dropdown, history_video, history_file, history_text = _refresh_history_videos()
        return (
            None, None, kwargs["prompt"], GENERATION_PROGRESS, f"生成失败：{e}",
            history_dropdown, history_video, history_file, history_text,
        )

    out_video = out_image = None
    if output_path:
        if output_path.endswith(".png") or task_type in IMAGE_TASKS:
            out_image = output_path
        else:
            out_video = output_path

    GENERATION_OUTPUT_PATH = output_path
    _set_generation_progress(100, f"已保存：{output_path}")
    history_dropdown, history_video, history_file, history_text = _refresh_history_videos(output_path)
    return (
        out_video, out_image, kwargs["prompt"], 100, f"已保存：{output_path}",
        history_dropdown, history_video, history_file, history_text,
    )


def worker_loop():
    while True:
        data = [None]
        dist.broadcast_object_list(data, src=0, device=torch.device("cpu"))
        request = data[0]
        if not request or request.get("action") == "shutdown":
            break
        if request.get("action") != "generate":
            continue
        try:
            _ensure_pipeline_loaded()
            _run_pipeline(request["task_type"], write_output=False, kwargs=request["kwargs"])
        except Exception as e:  # noqa: BLE001
            logger.error("[worker] generate error: %s\n%s", e, traceback.format_exc())


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def _task_input_hint(task_type: str) -> str:
    if not task_type:
        return ""
    needs = TASK_INPUTS[task_type]
    bits = []
    if needs["video"]:
        bits.append("源视频")
    if needs["image_role"] == "source":
        bits.append("单张源图")
    if needs["image_role"] == "reference" or needs["images"]:
        bits.append("参考图")
    extra = "输入：" + "、".join(bits) if bits else "仅文本输入"
    frames = " | 图像任务会强制帧数为 1" if task_type in IMAGE_TASKS else ""
    return f"{extra}{frames}"


def _on_task_change(task_type: str):
    """Update the guidance_mode dropdown and the input-hint when the user
    picks a task. The dropdown is still user-editable afterwards."""
    if not task_type:
        return (
            gr.update(value=None), "", *(gr.update() for _ in range(19))
        )
    defaults = _task_defaults(task_type)
    return (
        gr.update(value=defaults.get("guidance_mode")),
        _task_input_hint(task_type),
        gr.update(value=defaults["max_image_size"]),
        gr.update(value=defaults["num_frames"]),
        gr.update(value=defaults["num_inference_steps"]),
        gr.update(value=defaults["flow_shift"]),
        gr.update(value=defaults["seed"]),
        gr.update(value=defaults["fps"]),
        gr.update(value=defaults["height"]),
        gr.update(value=defaults["width"]),
        gr.update(value=defaults["omega_vid"]),
        gr.update(value=defaults["omega_img"]),
        gr.update(value=defaults["omega_txt"]),
        gr.update(value=defaults["omega_tgt"]),
        gr.update(value=defaults["omega_scale"]),
        gr.update(value=defaults["eta"]),
        gr.update(value=defaults["momentum"]),
        gr.update(value=defaults["planning_step"]),
        gr.update(value=defaults["vit_txt_cfg"]),
        gr.update(value=defaults["vit_img_cfg"]),
        gr.update(value=defaults["vit_denoising_step"]),
    )


def _on_preset_change(case_path: str):
    if not case_path:
        return (
            gr.update(), gr.update(value=None), gr.update(value=None), "",
            gr.update(value=None), gr.update(value=None), gr.update(value=None),
            *(gr.update() for _ in range(19)),
        )

    case = _load_preset_case(case_path)
    task_type = case.get("task_type")
    defaults = _task_defaults(task_type)
    prompt = case.get("prompt", "")

    video = case.get("video")
    if isinstance(video, str):
        video_value = [video]
    else:
        video_value = video

    image_value = case.get("image")
    gallery_value = case.get("images")

    return (
        gr.update(value=prompt),
        gr.update(value=task_type),
        gr.update(value=defaults.get("guidance_mode")),
        _task_input_hint(task_type),
        gr.update(value=video_value),
        gr.update(value=image_value),
        gr.update(value=gallery_value),
        gr.update(value=defaults["max_image_size"]),
        gr.update(value=defaults["num_frames"]),
        gr.update(value=defaults["num_inference_steps"]),
        gr.update(value=defaults["flow_shift"]),
        gr.update(value=defaults["seed"]),
        gr.update(value=defaults["fps"]),
        gr.update(value=defaults["height"]),
        gr.update(value=defaults["width"]),
        gr.update(value=defaults["omega_vid"]),
        gr.update(value=defaults["omega_img"]),
        gr.update(value=defaults["omega_txt"]),
        gr.update(value=defaults["omega_tgt"]),
        gr.update(value=defaults["omega_scale"]),
        gr.update(value=defaults["eta"]),
        gr.update(value=defaults["momentum"]),
        gr.update(value=defaults["planning_step"]),
        gr.update(value=defaults["vit_txt_cfg"]),
        gr.update(value=defaults["vit_img_cfg"]),
        gr.update(value=defaults["vit_denoising_step"]),
    )


def create_ui():
    ws = dist.get_world_size() if dist.is_initialized() else 1
    demo_name = "Bernini 完整版演示" if _is_full_bernini_pipeline() else "Bernini-R 渲染器演示"
    with gr.Blocks(title=demo_name) as demo:
        gr.Markdown(f"# 🎬 {demo_name}")
        gr.Markdown(
            f"**GPU 进程数：{ws}** | 当前运行 **{'完整 Bernini' if _is_full_bernini_pipeline() else 'Bernini-R'}**。"
            "选择任务类型后会自动填充引导模式，并切换对应输入槽位和默认推理参数。"
        )
        gr.Markdown(
            "**首次运行说明：** 页面会先启动，完整 Bernini 模型不会在打开页面时立刻加载。"
            "第一次点击“生成”时才会把 `ByteDance/Bernini-Diffusers` 完整权重加载到内存/显存，"
            "因此首次生成会明显变慢；模型加载完成后，同一进程内后续生成会直接复用已加载模型。"
        )

        with gr.Row():
            # ===== inputs =====
            with gr.Column(scale=1):
                with gr.Group():
                    gr.Markdown("### 输入")
                    preset_case = gr.Dropdown(
                        choices=_preset_choices(),
                        value=None,
                        label="官方预设资源",
                        info="选择后会自动填入任务、提示词、源媒体和完整 Bernini 默认参数。",
                    )
                    prompt = gr.Textbox(
                        label="提示词", lines=3,
                        placeholder="描述要生成的画面、视频内容或编辑指令...",
                    )

                    with gr.Tabs():
                        with gr.TabItem("视频"):
                            video_input = gr.File(
                                label="上传视频（支持多文件；ads2v 可上传源视频和参考视频）",
                                file_count="multiple",
                                file_types=["video"],
                                type="filepath",
                            )
                        with gr.TabItem("单张图片"):
                            image_input = gr.Image(
                                label="上传图片（i2i 作为源图；r2v/rv2v 可作为单张参考图）",
                                type="filepath",
                            )
                        with gr.TabItem("多张图片"):
                            gallery_input = gr.Gallery(
                                label="上传参考图（r2v / rv2v）",
                                columns=4, height="auto", interactive=True,
                            )

                with gr.Group():
                    gr.Markdown("### 任务")
                    task_type = gr.Dropdown(
                        choices=TASK_TYPE_DROPDOWN_CHOICES,
                        value=None,
                        label="任务类型（必选）",
                        info="选择后会自动填充引导模式；仍可手动覆盖",
                    )
                    guidance_mode = gr.Dropdown(
                        choices=GUIDANCE_MODE_DROPDOWN_CHOICES,
                        value=None,
                        label="引导模式",
                        info="任务变化时会自动重写；需要时可以手动修改",
                    )
                    input_hint = gr.Markdown("")
                    use_pe = gr.Checkbox(
                        value=False,
                        label="启用 GPT 提示词增强",
                        info="需要启动时带 --use_pe，并配置提示词增强接口密钥和地址",
                    )

                with gr.Group():
                    gr.Markdown("### 基础参数")
                    with gr.Row():
                        max_image_size = gr.Slider(256, 1280, value=848, step=16, label="最大图像尺寸")
                        num_frames = gr.Slider(1, 360, value=81, step=4, label="帧数")
                    with gr.Row():
                        num_inference_steps = gr.Slider(1, 50, value=8, step=1, label="推理步数")
                        flow_shift = gr.Slider(0.0, 12.0, value=5.0, step=0.5, label="流偏移（flow_shift）")
                    with gr.Row():
                        seed = gr.Number(value=42, precision=0, label="随机种子")
                        fps = gr.Slider(1, 30, value=16, step=1, label="FPS")
                    with gr.Row():
                        height = gr.Number(value=480, precision=0, label="高度（纯文本任务）")
                        width = gr.Number(value=848, precision=0, label="宽度（纯文本任务）")

                with gr.Accordion("引导与显存优化（高级）", open=False):
                    with gr.Row():
                        omega_vid = gr.Slider(0.0, 10.0, value=1.25, step=0.05, label="视频引导权重（omega_vid）")
                        omega_img = gr.Slider(0.0, 10.0, value=4.5, step=0.05, label="图像引导权重（omega_img）")
                        omega_txt = gr.Slider(0.0, 10.0, value=4.0, step=0.05, label="文本引导权重（omega_txt）")
                    with gr.Row():
                        omega_tgt = gr.Slider(0.0, 10.0, value=0.5, step=0.05, label="目标引导权重（omega_tgt）")
                        omega_scale = gr.Slider(0.0, 2.0, value=0.8, step=0.05, label="引导缩放（omega_scale）")
                        eta = gr.Slider(0.0, 2.0, value=0.5, step=0.05, label="采样强度（eta）")
                    with gr.Row():
                        momentum = gr.Slider(-2.0, 2.0, value=0.0, step=0.05, label="动量（momentum）")
                        planning_step = gr.Slider(1, 50, value=25, step=1, label="语义规划步数（planning_step）")
                        vit_denoising_step = gr.Slider(1, 20, value=5, step=1, label="视觉去噪步数（vit_denoising_step）")
                    with gr.Row():
                        vit_txt_cfg = gr.Slider(0.0, 3.0, value=1.2, step=0.05, label="视觉文本 CFG（vit_txt_cfg）")
                        vit_img_cfg = gr.Slider(0.0, 3.0, value=1.0, step=0.05, label="视觉图像 CFG（vit_img_cfg）")
                    block_swap_blocks_per_group = gr.Slider(
                        0,
                        8,
                        value=1,
                        step=1,
                        label="块交换每组块数（block swap）",
                        info="0 表示关闭 Transformer 块卸载；1 最省显存但速度较慢。",
                    )
                    block_swap_fp8_storage = gr.Checkbox(
                        value=True,
                        label="FP8 Transformer 权重存储",
                        info="扩散 Transformer 权重以 FP8 存储，计算时使用 bf16。",
                    )
                    acceleration_lora_enabled = gr.Checkbox(
                        value=True,
                        label="启用工作流加速 LoRA",
                        info="默认外挂高噪 3 个、低噪 3 个 LoRA，并配合 8 步低 CFG 路线。首次合并会增加等待时间。",
                    )
                    acceleration_lora_high_list = gr.Textbox(
                        value=BASE_TASK_DEFAULTS["acceleration_lora_high_list"],
                        label="High-noise LoRA 列表（每行：路径 | 强度）",
                        lines=4,
                        info="对应工作流高噪阶段：UnifiedReward HIGH、Wan2.2 LightX2V HIGH、cfg-step distill。",
                    )
                    acceleration_lora_low_list = gr.Textbox(
                        value=BASE_TASK_DEFAULTS["acceleration_lora_low_list"],
                        label="Low-noise LoRA 列表（每行：路径 | 强度）",
                        lines=4,
                        info="对应工作流低噪阶段：UnifiedReward LOW、Wan2.2 LightX2V LOW、cfg-step distill。",
                    )

                generate_btn = gr.Button("生成", variant="primary", size="lg")

            # ===== outputs =====
            with gr.Column(scale=1):
                gr.Markdown("### 资源状态")
                system_status = gr.Textbox(
                    label="实时 GPU / CPU",
                    value=_system_status_text(),
                    interactive=False,
                    lines=4,
                )
                gr.Markdown("### 输出")
                gr.Markdown(f"输出目录：`{os.path.abspath(SAVE_BASE or os.path.join(os.getcwd(), 'outputs', 'gradio'))}`")
                generation_progress = gr.Slider(
                    0,
                    100,
                    value=0,
                    step=1,
                    label="生成进度",
                    interactive=False,
                )
                output_video = gr.Video(label="生成视频")
                output_image = gr.Image(label="生成图片")
                final_prompt = gr.Textbox(label="实际使用的提示词", interactive=False, lines=3)
                output_status = gr.Textbox(label="状态", interactive=False, lines=4)
                gr.Markdown("### 历史视频")
                history_records = _history_video_records()
                history_choices = _history_video_choices(history_records)
                history_value = history_choices[0][1] if history_choices else None
                history_dropdown = gr.Dropdown(
                    choices=history_choices,
                    value=history_value,
                    label="最近生成的视频",
                    interactive=True,
                )
                with gr.Row():
                    refresh_history_btn = gr.Button("刷新历史视频")
                history_video = gr.Video(
                    label="历史视频预览",
                    value=history_value,
                )
                history_file = gr.File(
                    label="历史视频文件",
                    value=history_value,
                    type="filepath",
                    interactive=False,
                )
                history_text = gr.Textbox(
                    label="历史视频记录",
                    value=_history_video_text(history_records),
                    interactive=False,
                    lines=6,
                )

        # Auto-fill guidance_mode (still user-editable) + show input hint.
        task_type.change(
            fn=_on_task_change,
            inputs=task_type,
            outputs=[
                guidance_mode, input_hint,
                max_image_size, num_frames, num_inference_steps, flow_shift,
                seed, fps, height, width,
                omega_vid, omega_img, omega_txt, omega_tgt, omega_scale, eta, momentum,
                planning_step, vit_txt_cfg, vit_img_cfg, vit_denoising_step,
            ],
        )

        preset_case.change(
            fn=_on_preset_change,
            inputs=[preset_case],
            outputs=[
                prompt, task_type, guidance_mode, input_hint,
                video_input, image_input, gallery_input,
                max_image_size, num_frames, num_inference_steps, flow_shift,
                seed, fps, height, width,
                omega_vid, omega_img, omega_txt, omega_tgt, omega_scale, eta, momentum,
                planning_step, vit_txt_cfg, vit_img_cfg, vit_denoising_step,
            ],
        )

        status_timer = gr.Timer(2.0)
        status_timer.tick(
            fn=_live_status_update,
            inputs=None,
            outputs=[system_status, generation_progress, output_status],
            show_progress=False,
        )

        generate_btn.click(
            fn=generate_handler,
            inputs=[
                prompt, task_type, video_input, image_input, gallery_input,
                use_pe, guidance_mode,
                max_image_size, num_inference_steps, num_frames,
                flow_shift, seed, fps, height, width,
                omega_vid, omega_img, omega_txt, omega_tgt, omega_scale, eta, momentum,
                planning_step, vit_txt_cfg, vit_img_cfg, vit_denoising_step,
                block_swap_blocks_per_group,
                block_swap_fp8_storage,
                acceleration_lora_enabled,
                acceleration_lora_high_list,
                acceleration_lora_low_list,
            ],
            outputs=[
                output_video, output_image, final_prompt, generation_progress, output_status,
                history_dropdown, history_video, history_file, history_text,
            ],
        )

        refresh_history_btn.click(
            fn=_refresh_history_videos,
            inputs=history_dropdown,
            outputs=[history_dropdown, history_video, history_file, history_text],
            show_progress=False,
        )

        history_dropdown.change(
            fn=_select_history_video,
            inputs=history_dropdown,
            outputs=[history_video, history_file],
            show_progress=False,
        )

        demo.load(
            fn=_refresh_history_videos,
            inputs=history_dropdown,
            outputs=[history_dropdown, history_video, history_file, history_text],
            show_progress=False,
        )

    return demo


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Bernini / Bernini-R Gradio demo")
    parser.add_argument("--config", default="configs/bernini_renderer_wan22")
    parser.add_argument("--high_noise_ckpt", default=None)
    parser.add_argument("--low_noise_ckpt", default=None)
    parser.add_argument("--use_unipc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_src_tgt_id", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--flow_shift", type=float, default=5.0)
    parser.add_argument("--ulysses", type=int, default=1)

    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="output root (default: a fresh tempdir)")

    parser.add_argument("--use_pe", action="store_true",
                        help="instantiate the prompt rewriter at startup")
    parser.add_argument("--pe_model", type=str, default=None)
    parser.add_argument("--eager_load", action="store_true",
                        help="load the model before starting the UI instead of lazy-loading on first generation")
    parser.add_argument("--background_preload", action="store_true",
                        help="start the UI first, then load the model in a background thread")
    return parser.parse_args()


def main():
    global ARGS, DEVICE, SAVE_BASE, REWRITER, PIPELINE_IS_FULL

    args = parse_args()
    ARGS = args
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    DEVICE = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(DEVICE)

    if world_size > 1:
        dist.init_process_group(
            backend="cuda:nccl,cpu:gloo",
            timeout=timedelta(seconds=3600),
            rank=rank, world_size=world_size,
        )

    # Ulysses SP groups (no-op when ulysses=1).
    if args.ulysses > 1:
        from bernini.parallel import init_parallel_state
        init_parallel_state(ulysses_size=args.ulysses)

    PIPELINE_IS_FULL = _detect_full_pipeline(args.config)
    if args.eager_load:
        _ensure_pipeline_loaded()
    elif args.background_preload:
        _start_background_preload()

    SAVE_BASE = args.save_dir or os.path.join(os.getcwd(), "outputs", "gradio")
    os.makedirs(SAVE_BASE, exist_ok=True)

    if rank == 0 and args.use_pe:
        from bernini.prompt_enhancer import PromptEnhancer
        REWRITER = PromptEnhancer(model=args.pe_model)

    if rank == 0:
        logger.info("output dir: %s", SAVE_BASE)
        logger.info(
            "pipeline mode: %s (%s)",
            "BerniniPipeline" if _is_full_bernini_pipeline() else "BerniniRendererPipeline",
            "eager loaded" if args.eager_load else (
                "background preload" if args.background_preload else "lazy load on first generation"
            ),
        )
        demo = create_ui()
        try:
            demo.queue(max_size=20, default_concurrency_limit=1).launch(
                server_name="0.0.0.0",
                server_port=args.port,
                share=args.share,
                allowed_paths=[os.path.abspath(SAVE_BASE)],
            )
        finally:
            if dist.is_initialized() and dist.get_world_size() > 1:
                _broadcast({"action": "shutdown"})
    else:
        worker_loop()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
