#!/bin/bash
# ==============================================================================
# run_inject.sh — UniVOE video object injection.
#
#   bash run_inject.sh                                          # run ./examples/inject
#   GPU=1 bash run_inject.sh                                    # choose a GPU
#   VIDEO=/path/bg.mp4 REF=/path/bg_ref.png INSTRUCTION="Place a dog on the grass" bash run_inject.sh
#
# Each case needs:
#   <stem>.mp4       background video
#   <stem>.txt       injection instruction
#   <stem>_ref.png   first-frame reference (frame 0 with the target object edited in)
#
# Results go to ./outputs/inject/ (override with OUT_DIR=...).
# ==============================================================================
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
PY="${PY:-python}"
GPU="${GPU:-0}"
OUT_DIR="${OUT_DIR:-$DIR/outputs/inject}"
export PYTHONUNBUFFERED=1

if [ -n "${VIDEO:-}" ]; then
  [ -f "$VIDEO" ] || { echo "video not found: $VIDEO"; exit 2; }
  STEM="$(basename "$VIDEO")"; STEM="${STEM%.*}"
  STAGE="$OUT_DIR/_custom_input"; mkdir -p "$STAGE"
  cp -f "$VIDEO" "$STAGE/$STEM.mp4"
  if [ -n "${INSTRUCTION:-}" ]; then printf '%s\n' "$INSTRUCTION" > "$STAGE/$STEM.txt"
  elif [ -f "${VIDEO%.*}.txt" ]; then cp -f "${VIDEO%.*}.txt" "$STAGE/$STEM.txt"
  else echo "no INSTRUCTION given and no matching .txt"; exit 2; fi
  if [ -n "${REF:-}" ]; then [ -f "$REF" ] || { echo "reference image not found: $REF"; exit 2; }; cp -f "$REF" "$STAGE/${STEM}_ref.png"
  elif [ -f "${VIDEO%.*}_ref.png" ]; then cp -f "${VIDEO%.*}_ref.png" "$STAGE/${STEM}_ref.png"
  else echo "a first-frame reference image is required: set REF=/path/xxx_ref.png (or place a matching <video>_ref.png)"; exit 2; fi
  $PY inject.py --input_dir "$STAGE" --out_dir "$OUT_DIR" --single "$STEM" --gpu "$GPU"
else
  $PY inject.py --input_dir "${INPUT_DIR:-$DIR/examples/inject}" --out_dir "$OUT_DIR" --gpu "$GPU"
fi
echo "results in $OUT_DIR/"
