#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common/sam2_mask.py — SAM2 + GroundingDINO per-frame mask generation for the removal task.

  - load_sam2_models()                  : load GDINO + SAM2(image/video) once per GPU process
  - sam2_mask_frames(sam2, frames, noun, out_mp4) : GDINO detect on frame 0 -> SAM2 segment ->
                                          video tracking/propagation -> Gaussian smoothing ->
                                          write mask mp4; returns (masks: list[0/255], n_boxes)

The injection task does not need a mask (all-ones) and never uses this module.
Model paths / thresholds are all in config.py.
"""
from __future__ import annotations
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    HEIGHT, WIDTH, FPS,
    SAM2_PKG, GSAM2, SAM2_CKPT, SAM2_CFG, GDINO_CFG, GDINO_CKPT, GDINO_BERT,
    BOX_THRESH, TEXT_THRESH, BLUR_KSIZE, BLUR_THRESH,
)


def load_sam2_models():
    """Load the GroundingDINO + SAM2(image & video) models; return a dict of handles."""
    import torch
    # make the GDINO config (SLConfig.fromfile) read the correct local bert path
    os.environ.setdefault("VE_GDINO_BERT", GDINO_BERT)
    sys.path.insert(0, SAM2_PKG)
    sys.path.insert(0, GSAM2)
    from sam2.build_sam import build_sam2_video_predictor, build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from grounding_dino.groundingdino.util.inference import load_model

    # NOTE: do NOT __enter__ a permanent global bf16 autocast here -- it leaks into
    # GroundingDINO and feeds its ms_deform_attn CUDA op bf16 (unsupported). The bf16 that
    # SAM2 needs is wrapped by a local autocast inside sam2_mask_frames; GDINO runs in fp32.
    # Also do NOT enable allow_tf32: on sm_90 (H20) + torch 2.5, tf32 makes GDINO's fp32 FFN
    # trigger a cuBLAS floating-point exception (core dump). Disabling tf32 has negligible
    # precision impact and still produces correct boxes.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    gdino = load_model(GDINO_CFG, GDINO_CKPT, device="cuda")
    vp = build_sam2_video_predictor(SAM2_CFG, SAM2_CKPT)
    ip = SAM2ImagePredictor(build_sam2(SAM2_CFG, SAM2_CKPT))
    return {"gdino": gdino, "vp": vp, "ip": ip}


def sam2_mask_frames(sam2, video_frames, obj_noun, out_mask_path):
    """Generate a per-frame binary mask for the frame sequence and write the mask mp4.
    Returns (masks, n_boxes)."""
    import torch
    from grounding_dino.groundingdino.util.inference import load_image, predict
    from torchvision.ops import box_convert
    import imageio.v2 as iio

    gdino, vp, ip = sam2["gdino"], sam2["vp"], sam2["ip"]
    n = len(video_frames)
    tmp = tempfile.mkdtemp(prefix="ve_sam2_")
    for i, f in enumerate(video_frames):
        f.convert("RGB").save(f"{tmp}/{i:05d}.jpg", quality=95)

    caption = obj_noun.strip().rstrip(".") + " ."
    src, t = load_image(f"{tmp}/00000.jpg")
    # GroundingDINO runs in default fp32 (its ms_deform_attn op does not support bf16).
    boxes, _, _ = predict(model=gdino, image=t, caption=caption,
                          box_threshold=BOX_THRESH, text_threshold=TEXT_THRESH)
    masks = [np.zeros((HEIGHT, WIDTH), np.uint8) for _ in range(n)]
    if len(boxes) > 0:
        h, w, _ = src.shape
        bxyxy = box_convert(boxes * torch.Tensor([w, h, w, h]).to(boxes.device),
                            in_fmt="cxcywh", out_fmt="xyxy").cpu().numpy()
        # SAM2 image/video segmentation uses a local bf16 autocast (wraps SAM2 only, not GDINO).
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ip.set_image(src)
            im, _, _ = ip.predict(box=bxyxy, multimask_output=False,
                                  point_coords=None, point_labels=None)
            if im.ndim == 4:
                im = im.squeeze(1)
            state = vp.init_state(video_path=tmp)
            for oid, m in enumerate(im, start=1):
                vp.add_new_mask(inference_state=state, frame_idx=0, obj_id=oid, mask=m)
            seg = {}
            for fi, ids, logits in vp.propagate_in_video(state):
                seg[fi] = [(logits[i] > 0).cpu().numpy() for i in range(len(ids))]
        for i in range(n):
            if i in seg:
                comb = np.zeros((HEIGHT, WIDTH), np.uint8)
                for om in seg[i]:
                    mm = om.squeeze().astype(np.uint8) * 255
                    if mm.shape != (HEIGHT, WIDTH):
                        mm = cv2.resize(mm, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
                    comb = np.maximum(comb, mm)
                blurred = cv2.GaussianBlur(comb, (BLUR_KSIZE, BLUR_KSIZE), 0)
                masks[i] = (blurred > BLUR_THRESH).astype(np.uint8) * 255
        vp.reset_state(state)
    shutil.rmtree(tmp, ignore_errors=True)

    os.makedirs(os.path.dirname(out_mask_path), exist_ok=True)
    wri = iio.get_writer(out_mask_path, codec="libx264", pixelformat="yuv420p",
                         quality=7, fps=FPS, ffmpeg_params=["-movflags", "+faststart"])
    for m in masks:
        wri.append_data(np.stack([m, m, m], -1))
    wri.close()
    return masks, len(boxes)
