#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common/pipeline_loader.py — load the Wan2.1-VACE-14B pipeline + UniVOE weights.

UniVOE weights = full VACE weights (*_vace.safetensors) [+ DIT LoRA (*_dit_lora.safetensors),
12-step model only]. All variants share the same loading logic (paths in config.MODELS).

CUDA_VISIBLE_DEVICES must be set before calling (one GPU per process).
"""
from __future__ import annotations
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    MODEL_BASE, LORA_RANK, LORA_TARGETS, SAM2_CKPT, GDINO_CKPT, GDINO_BERT, ensure_sys_path,
)


def check_weights(model: dict, need_sam2: bool):
    """Fail early (before any model loading) if a required weight is missing."""
    required = [
        (f"{MODEL_BASE}/models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1-VACE-14B base"),
        (f"{MODEL_BASE}/Wan2.1_VAE.pth", "Wan2.1-VACE-14B base"),
        (f"{MODEL_BASE}/google/umt5-xxl", "Wan2.1-VACE-14B base"),
        (model["vace"], "UniVOE weights"),
    ]
    if model["dit_lora"]:
        required.append((model["dit_lora"], "UniVOE weights"))
    if need_sam2:
        required += [(SAM2_CKPT, "SAM2"), (GDINO_CKPT, "GroundingDINO"),
                     (GDINO_BERT, "GroundingDINO text encoder")]
    missing = [(p, what) for p, what in required if not Path(p).exists()]
    if not glob.glob(f"{MODEL_BASE}/diffusion_pytorch_model*.safetensors"):
        missing.insert(0, (f"{MODEL_BASE}/diffusion_pytorch_model*.safetensors", "Wan2.1-VACE-14B base"))
    if missing:
        print("[FATAL] missing weights (see README \"Model Weights\"):", flush=True)
        for p, what in missing:
            print(f"  [{what}] {p}", flush=True)
        sys.exit(2)


def _load_into(module, ckpt: str, name: str):
    """load_state_dict(strict=False), but require every checkpoint key to be consumed."""
    from diffsynth.core import load_state_dict
    sd = load_state_dict(ckpt)
    unexpected = module.load_state_dict(sd, strict=False).unexpected_keys
    if unexpected:
        raise RuntimeError(f"{name}: {len(unexpected)}/{len(sd)} keys of {ckpt} do not match "
                           f"the model, e.g. {unexpected[:3]}")
    print(f"    {name}: loaded {len(sd)} tensors from {Path(ckpt).name}", flush=True)
    del sd


def load_pipeline(model: dict, gpu_id: int):
    """Load the Wan VACE pipeline and inject the UniVOE full-VACE (+ DIT LoRA) weights."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    import torch
    ensure_sys_path()
    from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig

    dit_files = sorted(glob.glob(f"{MODEL_BASE}/diffusion_pytorch_model*.safetensors"))
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[
            ModelConfig(path=dit_files),
            ModelConfig(path=f"{MODEL_BASE}/models_t5_umt5-xxl-enc-bf16.pth"),
            ModelConfig(path=f"{MODEL_BASE}/Wan2.1_VAE.pth"),
        ],
        tokenizer_config=ModelConfig(path=f"{MODEL_BASE}/google/umt5-xxl"),
    )
    # full VACE weights
    _load_into(pipe.vace, model["vace"], "VACE")
    # DIT LoRA (rank / targets must match training)
    if model["dit_lora"]:
        from peft import LoraConfig, inject_adapter_in_model
        lora_cfg = LoraConfig(r=LORA_RANK, lora_alpha=LORA_RANK, target_modules=LORA_TARGETS)
        pipe.dit = inject_adapter_in_model(lora_cfg, pipe.dit)
        _load_into(pipe.dit, model["dit_lora"], "DIT LoRA")
    torch.cuda.empty_cache()
    return pipe


def make_line_progress(prefix: str):
    """Line-by-line denoising progress (replaces tqdm carriage-return, easier to read in multi-node logs)."""
    import time

    def _prog(iterable, *args, **kwargs):
        try:
            total = len(iterable)
        except Exception:
            total = None
        t0 = time.time()
        for i, x in enumerate(iterable):
            yield x
            done = i + 1
            el = time.time() - t0
            if total:
                eta = el / done * (total - done) if done else 0.0
                print(f"{prefix} denoise {done}/{total}  {el:.0f}s, ETA {eta:.0f}s", flush=True)
            else:
                print(f"{prefix} denoise step {done}  {el:.0f}s", flush=True)
    return _prog
