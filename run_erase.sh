#!/bin/bash
# ==============================================================================
# run_erase.sh — UniVOE video object removal.
#
#   bash run_erase.sh                                                   # run ./examples/remove (12-step)
#   STEPS=50 bash run_erase.sh                                          # 50-step model
#   GPU=1 bash run_erase.sh                                             # choose a GPU
#   VIDEO=/path/foo.mp4 INSTRUCTION="remove the cat" bash run_erase.sh  # a custom video
#
# Results go to ./outputs/remove-<STEPS>step/ (override with OUT_DIR=...).
# ==============================================================================
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
PY="${PY:-python}"
GPU="${GPU:-0}"
STEPS="${STEPS:-12}"
case "$STEPS" in 12|50) ;; *) echo "STEPS must be 12 or 50"; exit 2;; esac
MODEL="remove-${STEPS}step"
OUT_DIR="${OUT_DIR:-$DIR/outputs/$MODEL}"
export PYTHONUNBUFFERED=1

if [ -n "${VIDEO:-}" ]; then
  # ---- custom single video: stage it into a temp input dir, then run ----
  [ -f "$VIDEO" ] || { echo "video not found: $VIDEO"; exit 2; }
  STEM="$(basename "$VIDEO")"; STEM="${STEM%.*}"
  STAGE="$OUT_DIR/_custom_input"; mkdir -p "$STAGE"
  cp -f "$VIDEO" "$STAGE/$STEM.mp4"
  if [ -n "${INSTRUCTION:-}" ]; then
    printf '%s\n' "$INSTRUCTION" > "$STAGE/$STEM.txt"
  elif [ -f "${VIDEO%.*}.txt" ]; then
    cp -f "${VIDEO%.*}.txt" "$STAGE/$STEM.txt"
  else
    echo "no INSTRUCTION given and no matching .txt: ${VIDEO%.*}.txt"; exit 2
  fi
  [ -n "${NOUN:-}" ] && printf '%s\n' "$NOUN" > "$STAGE/${STEM}_noun.txt"
  $PY erase.py --input_dir "$STAGE" --out_dir "$OUT_DIR" --single "$STEM" --model "$MODEL" --gpu "$GPU"
else
  $PY erase.py --input_dir "${INPUT_DIR:-$DIR/examples/remove}" --out_dir "$OUT_DIR" --model "$MODEL" --gpu "$GPU"
fi
echo "results in $OUT_DIR/"
