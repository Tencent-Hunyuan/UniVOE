#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common/cases.py — input-case scanning, reference images and prompt construction
shared by erase.py / inject.py.

Input layout (per case, everything keyed by the video stem):
  <stem>.mp4          input video (required)
  <stem>.txt          editing instruction (required), e.g. "remove the black woman"
  <stem>_scene.txt    short scene description (optional, default "a natural scene")
  <stem>_noun.txt     removal only: object phrase fed to GroundingDINO (optional)
  <stem>_ref.png      first-frame reference (optional for removal, required for injection)
  <stem>_tail.png     last-frame reference (optional, only used with _ref.png)
  <stem>_mid1.png / <stem>_mid2.png
                      references at 1/3 and 2/3 of the video (optional, only used with
                      _ref.png and only by models trained with them: remove-12step)

Prompt format follows the training recipe of each model exactly:
  with a first-frame reference : "Description of reference image: <scene>. <Word>: <instruction>"
  text-only, remove-12step     : "<scene>. <instruction>"
  text-only, remove-50step     : "Removing instruction: <instruction>"
where <Word> is "Removing instruction" (removal) or "Injection instruction" (injection).
"""
from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import HEIGHT, WIDTH, ensure_sys_path

DEFAULT_SCENE = "a natural scene"
INSTR_WORD = {"remove": "Removing instruction", "inject": "Injection instruction"}
_IMG_EXTS = (".png", ".jpg", ".jpeg")


def _read_txt(p: Path):
    if p.exists():
        t = p.read_text(encoding="utf-8").strip()
        return t or None
    return None


def find_cases(input_dir: Path, single: str | None = None):
    """Collect <stem>.mp4 + <stem>.txt pairs (plus the optional side files)."""
    cases = []
    for mp4 in sorted(Path(input_dir).glob("*.mp4")):
        stem = mp4.stem
        if single and stem != single:
            continue
        instruction = _read_txt(mp4.with_suffix(".txt"))
        if instruction is None:
            print(f"[skip] {stem}: missing instruction {stem}.txt", flush=True)
            continue
        cases.append({
            "stem": stem, "video": str(mp4), "instruction": instruction,
            "scene": _read_txt(mp4.parent / f"{stem}_scene.txt") or DEFAULT_SCENE,
            "noun": _read_txt(mp4.parent / f"{stem}_noun.txt"),
        })
    return cases


def _load_image(input_dir: Path, stem: str, suffix: str):
    ensure_sys_path()
    from PIL import Image
    from diffsynth.utils.data import crop_and_resize
    for ext in _IMG_EXTS:
        p = Path(input_dir) / f"{stem}_{suffix}{ext}"
        if p.exists():
            return crop_and_resize(Image.open(p).convert("RGB"), HEIGHT, WIDTH)
    return None


def load_refs(input_dir: Path, stem: str, mid_refs: bool):
    """Load the optional temporal references. Returns a dict of pipeline kwargs
    (empty for text-only). Mid/tail refs are only meaningful together with the
    first-frame ref (that is the only way they were seen in training); mid refs are
    dropped for models not trained with them (mid_refs=False)."""
    head = _load_image(input_dir, stem, "ref")
    mids = [_load_image(input_dir, stem, "mid1"), _load_image(input_dir, stem, "mid2")]
    tail = _load_image(input_dir, stem, "tail")
    has_mid = any(m is not None for m in mids)
    if head is None:
        if tail is not None or has_mid:
            print(f"    WARN {stem}: mid/tail refs given without {stem}_ref.png, ignored", flush=True)
        return {}
    kw = {"vace_reference_image": head}
    if tail is not None:
        kw["tail_reference_image"] = tail
    if has_mid:
        if mid_refs:
            kw["mid_reference_images"] = mids
        else:
            print(f"    WARN {stem}: this model does not use mid refs, {stem}_mid*.png ignored", flush=True)
    return kw


def ref_mode(refs: dict) -> str:
    if not refs:
        return "text-only"
    names = ["first"]
    if "mid_reference_images" in refs:
        names.append("mid")
    if "tail_reference_image" in refs:
        names.append("tail")
    return "+".join(names)


def _sentence(s: str) -> str:
    s = s.strip()
    return s if s.endswith(".") else s + "."


def normalize_remove_instruction(instruction: str) -> str:
    """Unify "erase X" / "delete X" / "X" into "remove X" (the training form)."""
    o = instruction.strip().rstrip(".")
    low = o.lower()
    for verb in ("remove ", "erase ", "delete "):
        if low.startswith(verb):
            o = o[len(verb):].strip()
            break
    return f"remove {o}"


def removal_noun(case: dict) -> str:
    """GroundingDINO caption: <stem>_noun.txt if given, else the instruction without
    the verb / leading article (e.g. "remove the black woman" -> "black woman")."""
    if case.get("noun"):
        return case["noun"]
    o = normalize_remove_instruction(case["instruction"])[len("remove "):]
    for art in ("the ", "a ", "an "):
        if o.lower().startswith(art):
            o = o[len(art):]
            break
    return o


def build_prompt(model_name: str, instruction: str, scene: str, with_ref: bool) -> str:
    task = model_name.split("-")[0]
    scene = scene.strip().rstrip(".")
    instr = _sentence(normalize_remove_instruction(instruction) if task == "remove" else instruction)
    if with_ref:
        return f"Description of reference image: {scene}. {INSTR_WORD[task]}: {instr}"
    if model_name == "remove-50step":
        return f"{INSTR_WORD[task]}: {instr}"
    return f"{scene}. {instr}"
