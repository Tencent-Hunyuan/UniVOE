#!/bin/bash
# ==============================================================================
# install.sh — set up the conda environment for UniVOE inference (removal + injection).
#
# Requirements: conda, an NVIDIA GPU. No manual CUDA-extension compilation needed.
# Produces: conda env `univoe` (Python 3.10 + torch 2.6.0 cu124 + all dependencies).
#
# Notes:
#   * Use torch 2.6.0: earlier 2.4/2.5 trigger a cuBLAS floating-point exception (core dump)
#     on some Hopper cards (e.g. H20) when running Wan-VACE's bf16 GEMMs; 2.6.0 fixes it.
#   * GroundingDINO does NOT compile its custom CUDA op (_C); it uses the built-in pure-PyTorch
#     implementation (multi_scale_deformable_attn_pytorch), avoiding nvcc compilation and
#     version-matching hassle. Results are identical, only the detection step is slightly slower.
#
# Usage:  bash install.sh
#         conda activate univoe   # then run: bash run_erase.sh / run_inject.sh
# ==============================================================================
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-univoe}"

echo "===== [1/5] create conda env $ENV_NAME (python 3.10) ====="
conda create -n "$ENV_NAME" python=3.10 -y

PY="$(conda run -n "$ENV_NAME" which python)"
PIP="$PY -m pip"

echo "===== [2/5] install PyTorch 2.6.0 (CUDA 12.4) ====="
$PIP install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

echo "===== [3/5] install Python dependencies ====="
$PIP install -r "$DIR/requirements.txt"

echo "===== [4/5] register SAM2 (GroundingDINO is loaded via sys.path at runtime, no install needed) ====="
# Install SAM2 as editable (its inference does not depend on the custom CUDA extension; a failed
# extension build does not affect this pipeline). GroundingDINO is neither pip-installed nor _C-compiled:
# at runtime common/sam2_mask.py adds third_party/ to sys.path and imports it directly, and its
# deformable-attention automatically falls back to the pure-PyTorch implementation.
$PIP install -e "$DIR/third_party/sam2" --no-build-isolation --no-deps || \
  echo "  (a failed SAM2 extension build can be ignored: the inference path does not use it)"

echo "===== [5/5] self-check ====="
$PY - <<PYEOF
import sys
sys.path.insert(0, "$DIR/third_party")
sys.path.insert(0, "$DIR/third_party/sam2")
import torch, transformers, peft, imageio, cv2, safetensors, einops
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
import sam2
from grounding_dino.groundingdino.util.inference import load_model  # noqa: F401
print("sam2 + groundingdino OK")
PYEOF

echo ""
echo "===== installation complete ====="
echo "  1) Download the weights into ./checkpoints/ (see README \"Model Weights\")"
echo "  2) conda activate $ENV_NAME && bash run_erase.sh    (removal)"
echo "                                bash run_inject.sh   (injection)"
