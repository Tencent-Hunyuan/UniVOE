#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
erase.py — UniVOE video object removal inference.

For each <stem>.mp4 under --input_dir (with a matching <stem>.txt instruction):
  preprocess (crop -> 832x480, frame count trimmed to 1+4n)
  -> SAM2 + GroundingDINO generate the per-frame mask of the object to remove
  -> Wan2.1-VACE-14B + UniVOE removal weights (--model remove-12step | remove-50step)
     (text-only by default; uses <stem>_ref.png etc. if provided, see common/cases.py)
  -> save <out_dir>/<stem>_removed.mp4 (+ <stem>_mask.mp4)

Usage:
  python erase.py                                   # run all cases under ./examples/remove (12-step)
  python erase.py --model remove-50step             # 50-step model (~4x slower)
  python erase.py --input_dir DIR --out_dir OUT
  python erase.py --single 40068                    # run one case only
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import (
    HEIGHT, WIDTH, SIGMA_SHIFT, CFG_SCALE, SEED, NEGATIVE_PROMPT, MODELS, ensure_sys_path,
)
from common import video_proc, sam2_mask
from common.cases import find_cases, load_refs, ref_mode, build_prompt, removal_noun
from common.pipeline_loader import check_weights, load_pipeline, make_line_progress


def main():
    ap = argparse.ArgumentParser(description="UniVOE video object removal")
    ap.add_argument("--model", default="remove-12step", choices=["remove-12step", "remove-50step"])
    ap.add_argument("--input_dir", default=str(ROOT / "examples" / "remove"))
    ap.add_argument("--out_dir", default=None, help="default: ./outputs/<model>")
    ap.add_argument("--single", default=None, help="run a single stem only")
    ap.add_argument("--gpu", type=int, default=int(os.environ.get("GPU", "0")))
    ap.add_argument("--redo", action="store_true", help="overwrite existing results")
    cli = ap.parse_args()

    model = MODELS[cli.model]
    check_weights(model, need_sam2=True)

    input_dir = Path(cli.input_dir)
    out_dir = Path(cli.out_dir or ROOT / "outputs" / cli.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = find_cases(input_dir, cli.single)
    if not cases:
        print(f"[erase] no processable cases under {input_dir}", flush=True)
        return
    print(f"[erase] {len(cases)} case(s) to process ({cli.model}, GPU {cli.gpu})", flush=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cli.gpu)
    ensure_sys_path()
    from PIL import Image

    t0 = time.time()
    print("[erase] loading SAM2 + GroundingDINO ...", flush=True)
    sam2 = sam2_mask.load_sam2_models()
    print(f"[erase] loading Wan2.1-VACE-14B + UniVOE {cli.model} weights ...", flush=True)
    pipe = load_pipeline(model, cli.gpu)
    print(f"[erase] models ready in {time.time()-t0:.0f}s", flush=True)

    summary = []
    for ci, case in enumerate(cases):
        stem = case["stem"]
        result = out_dir / f"{stem}_removed.mp4"
        mask_mp4 = out_dir / f"{stem}_mask.mp4"
        if result.exists() and not cli.redo:
            print(f"[{ci+1}/{len(cases)}] skip existing: {result.name}", flush=True)
            summary.append((stem, "cached")); continue
        print(f"[{ci+1}/{len(cases)}] {stem} :: {case['instruction']}", flush=True)
        ts = time.time()
        try:
            frames = video_proc.preprocess_video(case["video"])
            nf = len(frames)
            # ---- mask (reuse an already-generated mask mp4 to save time on reruns) ----
            masks = None
            if mask_mp4.exists() and not cli.redo:
                try:
                    masks = video_proc.load_masks_from_video(str(mask_mp4), nf)
                except Exception:
                    masks = None
            if masks is None:
                noun = removal_noun(case)
                print(f"    GroundingDINO caption = '{noun}'", flush=True)
                masks, n_boxes = sam2_mask.sam2_mask_frames(sam2, frames, noun, str(mask_mp4))
                if n_boxes == 0:
                    print(f"    WARN detected 0 boxes, skipping {stem} "
                          f"(try a shorter object phrase in {stem}_noun.txt)", flush=True)
                    summary.append((stem, "empty-mask")); continue
            mask_frac = float(np.mean([m.mean() / 255.0 for m in masks]))
            if mask_frac < 1e-4:
                print(f"    WARN empty mask, skipping {stem}", flush=True)
                summary.append((stem, "empty-mask")); continue
            mask_pils = [Image.fromarray(m).convert("RGB") for m in masks]

            refs = load_refs(input_dir, stem, model["mid_refs"])
            prompt = build_prompt(cli.model, case["instruction"], case["scene"], with_ref=bool(refs))
            print(f"    mode = {ref_mode(refs)}, prompt = '{prompt}'", flush=True)
            video = pipe(
                prompt=prompt, negative_prompt=NEGATIVE_PROMPT,
                vace_video=frames, vace_video_mask=mask_pils, **refs,
                seed=SEED, tiled=True, height=HEIGHT, width=WIDTH, num_frames=nf,
                num_inference_steps=model["num_steps"], cfg_scale=CFG_SCALE, sigma_shift=SIGMA_SHIFT,
                progress_bar_cmd=make_line_progress(f"    [{stem}]"),
            )
            video_proc.save_result_video(video, str(result))
            ok = result.exists() and result.stat().st_size > 1024
            print(f"    {'DONE' if ok else 'EMPTY'} in {time.time()-ts:.0f}s "
                  f"({nf}f) -> {result}", flush=True)
            summary.append((stem, "done" if ok else "empty"))
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                import torch as _t; _t.cuda.empty_cache()
            except Exception:
                pass
            print(f"    ERROR {stem}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            summary.append((stem, f"error:{type(e).__name__}"))

    print(f"\n[erase] === done ({time.time()-t0:.0f}s) ===", flush=True)
    for stem, st in summary:
        print(f"  {stem}: {st}", flush=True)
    print(f"[erase] output dir: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
