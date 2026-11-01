#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common/video_proc.py — video preprocessing / frame IO.

  - preprocess_video(path) : read mp4 -> crop_and_resize each frame to HEIGHT x WIDTH
                             -> trim to 1+4n frames -> list[PIL.Image] (the vace_video fed to VACE)
  - first_frame_pil(path)  : first frame after the same preprocessing (handy for producing
                             the injection first-frame reference with an image editor)
  - load_masks_from_video  : read per-frame 0/255 masks from a SAM2 mask mp4 (frame-aligned)
  - save_result_video      : save the result mp4 (optionally also a drop-first-frame copy)

crop_and_resize and 1+4n frame alignment are hard input requirements of Wan VACE
(the VAE needs (nf-1)%4==0).
"""
from __future__ import annotations
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import HEIGHT, WIDTH, FPS, MAX_SAFE_NF, ensure_sys_path


def round_nf_1plus4n(nf: int) -> int:
    """Trim the frame count to the largest value satisfying (nf-1)%4==0 (and <= MAX_SAFE_NF)."""
    nf = min(nf, MAX_SAFE_NF)
    if (nf - 1) % 4 != 0:
        nf = (nf - 1) // 4 * 4 + 1
    return max(1, nf)


def preprocess_video(video_path: str, height=HEIGHT, width=WIDTH):
    """Read the video -> crop_and_resize each frame to height x width -> trim to 1+4n frames.
    Returns list[PIL.Image] RGB."""
    ensure_sys_path()
    from diffsynth.utils.data import crop_and_resize

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(crop_and_resize(Image.fromarray(rgb), height, width))
    cap.release()
    if not frames:
        raise RuntimeError(f"video has 0 frames: {video_path}")
    nf = min(round_nf_1plus4n(len(frames)), len(frames))
    return frames[:nf]


def first_frame_pil(video_path: str, height=HEIGHT, width=WIDTH):
    """Take the video's first frame and crop_and_resize it (used when producing an injection
    reference image). Returns PIL.Image or None."""
    ensure_sys_path()
    from diffsynth.utils.data import crop_and_resize
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return crop_and_resize(Image.fromarray(rgb), height, width)


def load_masks_from_video(mask_path: str, n_expected: int):
    """Read per-frame 0/255 masks from a SAM2 mask mp4 (aligned to the post-preprocess frame count)."""
    cap = cv2.VideoCapture(str(mask_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open mask video: {mask_path}")
    masks = []
    while len(masks) < n_expected:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape != (HEIGHT, WIDTH):
            gray = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
        masks.append((gray >= 127).astype(np.uint8) * 255)
    cap.release()
    if len(masks) < n_expected:
        raise RuntimeError(f"mask video has too few frames: {mask_path} ({len(masks)} < {n_expected})")
    return masks[:n_expected]


def save_result_video(frames, full_path: str, drop1f_path: str = None, fps=FPS, quality=5):
    """Save the full result mp4; if drop1f_path is given and there are >1 frames, also save a
    drop-first-frame version (for eval/display)."""
    import os
    ensure_sys_path()
    from diffsynth.utils.data import save_video
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    save_video(frames, full_path, fps=fps, quality=quality)
    if drop1f_path and len(frames) > 1:
        save_video(frames[1:], drop1f_path, fps=fps, quality=quality)
