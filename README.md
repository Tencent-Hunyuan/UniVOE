# UniVOE: A Removal-Driven Framework for Interaction-Aware Universal Video Object Editing

<p align="center">
  <a href="https://arxiv.org/abs/2610.31641"><img src="https://img.shields.io/badge/arXiv-2610.31641-b31b1b.svg" alt="arXiv"></a>
  <a href="https://univoe.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/Ysz2022/UniVOE"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-yellow.svg" alt="Weights"></a>
</p>

<p align="center">
  <a href="https://ysz2022.github.io/">Shuzhou Yang</a><sup>1</sup>,
  <a href="https://guolanqing.github.io/">Lanqing Guo</a><sup>2‡</sup>,
  <a href="https://lg-li.github.io/">Lingen Li</a><sup>3</sup>,
  <a href="https://scholar.google.com/citations?user=SIkQdEsAAAAJ">Weiqi Li</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=igtXP_kAAAAJ">Zhao Zhong</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=FJwtMf0AAAAJ">Liefeng Bo</a><sup>2</sup>,
  <a href="https://jianzhang.tech/">Jian Zhang</a><sup>1✉</sup>
  <br>
  <sup>1</sup>SECE, Peking University &nbsp; <sup>2</sup>Tencent Hunyuan &nbsp; <sup>3</sup>The Chinese University of Hong Kong
  <br>
  <sup>‡</sup>Project leader &nbsp; <sup>✉</sup>Corresponding author
</p>

Official inference code and weights for **UniVOE**, a video object editing framework built on
[Wan2.1-VACE-14B](https://github.com/Wan-Video/Wan2.1).
More results and comparisons are on the [project page](https://univoe.github.io/).

Video object **removal** and **injection** are reciprocal operations between an object-present and an
object-absent video. UniVOE trains both from one backbone and, beyond the object itself, edits the
**interaction effects** it leaves on the scene — shadows, reflections, footprints, lighting.

- **Removal** — given a video and a text instruction (e.g. *"remove the black woman"*), UniVOE
  locates the object (GroundingDINO + SAM2), erases it together with its interaction effects and
  inpaints a temporally consistent background.
- **Injection** — given an object-absent video, an instruction (e.g. *"Place a man walking up the
  stairs"*) and an optional first-frame reference image, UniVOE inserts the object together with its
  motion and interaction effects.

## Models

| Model | Task | Steps | Weights | Notes |
|---|---|---|---|---|
| `remove-12step` (default) | removal | 12 | VACE + DiT LoRA | 12-step distilled remover, ~4× faster than `remove-50step`; also accepts mid-video references |
| `remove-50step` | removal | 50 | VACE | 50-step remover |
| `inject-50step` | injection | 50 | VACE | injector after GRAR post-training |

**Model size.** The whole system is 23B parameters: a 14B frozen Transformer backbone, a 3B trainable
control branch (VACE), and the text encoder / VAE. The files in the UniVOE checkpoint repository are
the **3B control branch** (6.1 GB in bf16 each), plus a 153M DiT LoRA for `remove-12step`; the 14B
backbone is the public Wan2.1-VACE-14B base model (see [Model Weights](#model-weights)).

All models run at 832×480.

---

## Installation

Requirements: conda and an NVIDIA GPU with 80 GB memory (peak usage is about 50 GB for a
97-frame video; bf16, VAE tiling enabled).

```bash
git clone https://github.com/Tencent-Hunyuan/UniVOE.git
cd UniVOE
bash install.sh
conda activate univoe
```

`install.sh` creates the `univoe` environment (Python 3.10 + PyTorch 2.6.0/cu124) and installs all
dependencies. No CUDA extension needs to be compiled (GroundingDINO falls back to its pure-PyTorch
deformable attention).

---

## Model Weights

| Model | Download | Location in this repo |
|---|---|---|
| Wan2.1-VACE-14B (base) | [🤗 Wan-AI/Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B) | `checkpoints/Wan2.1-VACE-14B/` |
| UniVOE (2 removal + 1 injection models) | [🤗 Ysz2022/UniVOE](https://huggingface.co/Ysz2022/UniVOE) | `checkpoints/UniVOE/` |
| SAM2.1 hiera-large | [sam2.1_hiera_large.pt](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) | `checkpoints/sam2.1_hiera_large.pt` |
| GroundingDINO SwinT-OGC | [groundingdino_swint_ogc.pth](https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth) | `checkpoints/groundingdino_swint_ogc.pth` |
| BERT (GroundingDINO text encoder) | [🤗 google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased) | `checkpoints/bert-base-uncased/` |

SAM2, GroundingDINO and BERT are only needed for removal. Of the UniVOE files you only need those of
the model(s) you use:

```
checkpoints/
├── Wan2.1-VACE-14B/
│   ├── diffusion_pytorch_model-0000{1..7}-of-00007.safetensors
│   ├── diffusion_pytorch_model.safetensors.index.json
│   ├── models_t5_umt5-xxl-enc-bf16.pth
│   ├── Wan2.1_VAE.pth
│   └── google/umt5-xxl/                     # tokenizer
├── UniVOE/
│   ├── remove_12step_vace.safetensors       # remove-12step
│   ├── remove_12step_dit_lora.safetensors   # remove-12step
│   ├── remove_50step_vace.safetensors       # remove-50step
│   └── inject_50step_vace.safetensors       # inject-50step
├── sam2.1_hiera_large.pt
├── groundingdino_swint_ogc.pth
└── bert-base-uncased/
```

<details>
<summary>Download commands</summary>

```bash
huggingface-cli download Wan-AI/Wan2.1-VACE-14B --local-dir checkpoints/Wan2.1-VACE-14B
huggingface-cli download Ysz2022/UniVOE --local-dir checkpoints/UniVOE
huggingface-cli download google-bert/bert-base-uncased --local-dir checkpoints/bert-base-uncased
wget -P checkpoints https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
wget -P checkpoints https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

To download a single UniVOE model only, add e.g. `--include "remove_12step_*"` to the second command.
</details>

File sizes and SHA-256 (for checking a download):

| File | Size | SHA-256 |
|---|---|---|
| `remove_12step_vace.safetensors` | 6.1 GB | `5b8f224841232c26abe403774920b9fd0ae5b3c674bd8faf4680c181e31c66a8` |
| `remove_12step_dit_lora.safetensors` | 307 MB | `beffa706a6b0261c6c92fa270ac466a33deda2ea4e703a384a30ac01d3c6bd8c` |
| `remove_50step_vace.safetensors` | 6.1 GB | `3971aaa457aaeb977c40aa4e1b7d58238ccf15a80ed9224851f95d6edd4eb4ea` |
| `inject_50step_vace.safetensors` | 6.1 GB | `098936173cb0e8f40e8e4712c047052287b09d3b82f133cda63a1caaf04d75cd` |

Weights stored elsewhere can be used via `VE_CKPT_DIR=/path/to/checkpoints`, or per file
(`VE_MODEL_BASE`, `VE_REMOVE12_VACE`, `VE_REMOVE12_DIT`, `VE_REMOVE50_VACE`, `VE_INJECT50_VACE`, ...;
see `config.py`).

---

## Inference

### Removal

Removal comes in two versions, selected with `STEPS` (`run_erase.sh`) or `--model` (`erase.py`):

- **`remove-12step`** (default): the 12-step distilled remover, the fast choice.
- **`remove-50step`**: the 50-step remover, about 4× slower.

```bash
bash run_erase.sh                                              # 12-step, examples in examples/remove/
STEPS=50 bash run_erase.sh                                     # 50-step
VIDEO=/path/video.mp4 INSTRUCTION="remove the red car" bash run_erase.sh
GPU=1 bash run_erase.sh                                        # choose a GPU
```

Results: `outputs/remove-<12|50>step/<stem>_removed.mp4`, plus the predicted mask
`outputs/remove-<12|50>step/<stem>_mask.mp4`.
`assets/demo_remove/` holds `remove-12step` results for the bundled examples.

The reference-guided mode follows the paper: when `<stem>_ref.png` is given, it should be the first
frame with the target object removed (produced with an image editing model such as HunyuanImage 3),
and it is prepended to the video as an additional conditioning frame.

### Injection

Injection uses the 50-step injector `inject-50step` (after GRAR post-training).

```bash
bash run_inject.sh                                             # examples in examples/inject/
VIDEO=/path/bg.mp4 REF=/path/bg_ref.png INSTRUCTION="Place a dog sitting on the grass" bash run_inject.sh
```

Results: `outputs/inject/<stem>_injected.mp4`.

Injection is mask-free: the object may appear anywhere in the video. The first-frame reference
`<stem>_ref.png` is frame 0 of the background video with the target object already edited in; it can
be produced with any image-editing model, or the injector can run from the instruction alone. Use
`common.video_proc.first_frame_pil(video)` to get the exact (cropped, 832×480) frame the model sees.

### Input format

`erase.py` and `inject.py` process every case in `--input_dir`. A case is a set of files sharing a stem:

| File | Removal | Injection | Meaning |
|---|---|---|---|
| `<stem>.mp4` | required | required | input video (center-cropped to 832×480, trimmed to 4n+1 frames, ≤ 237) |
| `<stem>.txt` | required | required | editing instruction |
| `<stem>_ref.png` | optional | required | first-frame reference (for removal: frame 0 with the object removed) |
| `<stem>_tail.png` | optional | optional | last-frame reference; only used together with `_ref.png` |
| `<stem>_mid1.png`, `<stem>_mid2.png` | optional (`remove-12step` only) | – | references at 1/3 and 2/3 of the video; only used together with `_ref.png` |
| `<stem>_scene.txt` | optional | optional | short scene description (default: `a natural scene`) |
| `<stem>_noun.txt` | optional | – | object phrase for GroundingDINO (default: the instruction without the verb) |

```bash
python erase.py  --input_dir my_cases --out_dir my_outputs [--model remove-12step|remove-50step] [--single <stem>] [--gpu 0] [--redo]
python inject.py --input_dir my_cases --out_dir my_outputs [--single <stem>] [--gpu 0] [--redo]
```

---

## Settings

| Item | `remove-12step` | `remove-50step` | `inject-50step` |
|---|---|---|---|
| Denoising steps | 12 | 50 | 50 |
| Trainable weights | control branch + DiT LoRA (rank 32, `q,k,v,o,ffn.0,ffn.2`) | control branch | control branch |
| References | none / first / first+tail / first+mid+tail | none / first / first+tail | none / first / first+tail |
| Resolution | 832 × 480 | 832 × 480 | 832 × 480 |
| Frames | 4n+1, at most 237 | 4n+1, at most 237 | 4n+1, at most 237 |
| CFG scale / sigma shift / seed | 5.0 / 5.0 / 42 | 5.0 / 5.0 / 42 | 5.0 / 5.0 / 42 |

The prompt is built automatically in the format each model was trained with (see `common/cases.py`).
CFG scale, sigma shift and seed can be overridden via `VE_CFG_SCALE`, `VE_SIGMA_SHIFT` and `VE_SEED`.

## Method at a glance

1. **Effect-aware remover.** An inpainting prior is transferred to object removal and finetuned on
   object-present / object-absent pairs with an inflated object mask, so the model recovers the whole
   object-absent scene, including effects that extend beyond the object mask.
2. **12-step distillation.** The remover is distilled from 50 steps to 12 (fixed sigma shift 5.0) with
   a rank-32 LoRA on the backbone; this makes large-scale object-absent generation practical.
3. **Removal-driven injection.** The trained remover turns real object-present videos into
   object-absent counterparts; the original videos are the injection targets, giving paired
   supervision with real motion and interaction effects.
4. **GRAR post-training.** Group-Relative Advantage Regression updates the injector online with
   signed group-relative rewards from a preference-aligned reward model, without a reference policy.

## FAQ

- **Out of memory**: shorten the input video (memory grows with the frame count).
- **`Floating point exception (core dumped)`**: a cuBLAS bug of torch 2.4/2.5 on some Hopper GPUs; use torch 2.6.0.
- **`Failed to load custom C++ ops`** from GroundingDINO: expected, it falls back to the PyTorch implementation.
- **Removal reports 0 boxes**: put a shorter object phrase (e.g. `woman`) into `<stem>_noun.txt`.

## Acknowledgements

This code builds on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (bundled in
`diffsynth/`, Apache-2.0, see `LICENSE.DiffSynth-Studio`), [Wan2.1](https://github.com/Wan-Video/Wan2.1),
[SAM2](https://github.com/facebookresearch/sam2) and
[GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) (bundled in `third_party/` with their licenses).

## Citation

```bibtex
@article{yang2026univoe,
  title   = {UniVOE: A Removal-Driven Framework for Interaction-Aware Universal Video Object Editing},
  author  = {Yang, Shuzhou and Guo, Lanqing and Li, Lingen and Li, Weiqi and Zhong, Zhao and Bo, Liefeng and Zhang, Jian},
  journal = {arXiv preprint arXiv:2610.31641},
  year    = {2026}
}
```
