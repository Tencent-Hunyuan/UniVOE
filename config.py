#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py — central configuration for UniVOE inference.

All weights live under ./checkpoints/ by default (see README "Model Weights" for the
expected layout); every entry can be overridden via an environment variable (VE_*).
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _env(key, default):
    v = os.environ.get(key, "").strip()
    return v if v else default


# ============================================================
# 1. Base model & UniVOE weights
# ============================================================
CKPT_DIR = Path(_env("VE_CKPT_DIR", str(ROOT / "checkpoints")))

# Wan2.1-VACE-14B base (DIT base / T5 / VAE / tokenizer).
MODEL_BASE = _env("VE_MODEL_BASE", str(CKPT_DIR / "Wan2.1-VACE-14B"))

_W = CKPT_DIR / "UniVOE"

# UniVOE model variants. Each one = full VACE weights (+ an optional DIT LoRA) and the
# sampling setup it was trained for:
#   remove-12step : 12-step distilled removal (VACE + DIT LoRA), fast
#   remove-50step : 50-step removal (VACE only)
#   inject-50step : 50-step injection (VACE only)
# `mid_refs`: whether the model was trained with the two mid-video reference frames.
MODELS = {
    "remove-12step": dict(
        vace=_env("VE_REMOVE12_VACE", str(_W / "remove_12step_vace.safetensors")),
        dit_lora=_env("VE_REMOVE12_DIT", str(_W / "remove_12step_dit_lora.safetensors")),
        num_steps=12, mid_refs=True),
    "remove-50step": dict(
        vace=_env("VE_REMOVE50_VACE", str(_W / "remove_50step_vace.safetensors")),
        dit_lora=None, num_steps=50, mid_refs=False),
    "inject-50step": dict(
        vace=_env("VE_INJECT50_VACE", str(_W / "inject_50step_vace.safetensors")),
        dit_lora=None, num_steps=50, mid_refs=False),
}


# ============================================================
# 2. SAM2 + GroundingDINO (per-frame mask generation for the removal task; code lives
#    in ./third_party/, weights under ./checkpoints/)
# ============================================================
_TP = str(ROOT / "third_party")
SAM2_PKG   = _env("VE_SAM2_PKG", f"{_TP}/sam2")                 # sam2 package (contains the sam2/ subdir)
GSAM2      = _env("VE_GSAM2", _TP)                              # parent dir of grounding_dino
SAM2_CKPT  = _env("VE_SAM2_CKPT", str(CKPT_DIR / "sam2.1_hiera_large.pt"))
SAM2_CFG   = _env("VE_SAM2_CFG", "configs/sam2.1/sam2.1_hiera_l.yaml")
GDINO_CFG  = _env("VE_GDINO_CFG", f"{_TP}/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py")
GDINO_CKPT = _env("VE_GDINO_CKPT", str(CKPT_DIR / "groundingdino_swint_ogc.pth"))
GDINO_BERT = _env("VE_GDINO_BERT", str(CKPT_DIR / "bert-base-uncased"))  # GDINO text encoder (local)
BOX_THRESH  = float(_env("VE_BOX_THRESH", "0.30"))
TEXT_THRESH = float(_env("VE_TEXT_THRESH", "0.25"))
BLUR_KSIZE  = int(_env("VE_BLUR_KSIZE", "51"))
BLUR_THRESH = int(_env("VE_BLUR_THRESH", "10"))


# ============================================================
# 3. Inference hyper-parameters (must match the training distribution)
# ============================================================
HEIGHT = int(_env("VE_HEIGHT", "480"))
WIDTH  = int(_env("VE_WIDTH", "832"))
FPS    = int(_env("VE_FPS", "24"))
SIGMA_SHIFT = float(_env("VE_SIGMA_SHIFT", "5.0"))
CFG_SCALE   = float(_env("VE_CFG_SCALE", "5.0"))
SEED        = int(_env("VE_SEED", "42"))
LORA_RANK   = int(_env("VE_LORA_RANK", "32"))      # DIT LoRA of remove-12step
LORA_TARGETS = ["q", "k", "v", "o", "ffn.0", "ffn.2"]
MAX_SAFE_NF  = int(_env("VE_MAX_NF", "237"))   # Wan VAE upper bound, guards against OOM

# Wan2.1 default negative prompt (kept in Chinese: this exact string was used in training).
NEGATIVE_PROMPT = _env("VE_NEGATIVE_PROMPT",
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，"
    "三条腿，背景人很多，倒着走")


# ============================================================
# Helpers
# ============================================================
def ensure_sys_path():
    """Add this folder (which contains the bundled diffsynth package) to sys.path
    so `import diffsynth` works."""
    p = str(ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)
