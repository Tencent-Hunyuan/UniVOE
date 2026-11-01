"""VFMGAN discriminator — port of SenseFlow's
``senseflow/models/{vfmgan.py, vfmgan_utils.py, diffaug.py, clip.py}``.

Two changes from the upstream SenseFlow code:

1. ``FullyConnectedLayer`` is replaced by ``torch.nn.Linear`` so we don't
   need the StyleGAN custom CUDA plugin (`torch_utils.ops.bias_act`).
   The plugin is only invoked when activation != 'linear', which never
   happens in SenseFlow's ProjectedDiscriminatorPlus.
2. ``checkpoint`` from ``senseflow.utils`` is replaced with the standard
   ``torch.utils.checkpoint.checkpoint``.

Public API:
    GANLoss(gan_type='hinge', ...)
    ProjectedDiscriminatorPlus(c_dim, dino_name, hooks, ...)
    CLIPTextEmbedder(name='ViT-L/14', pretrained='openai')

Usage (single image / single frame):
    cri = GANLoss(gan_type='hinge', ...)
    net_d = ProjectedDiscriminatorPlus(
        c_dim=768, dino_name='vit_large_patch14_dinov2.lvd142m',
        hooks=[2, 5, 8, 10, 14, 19, 23], crop_plan='none',
        p_crop=0.5, use_checkpoint=False, fix_res_dino=True,
        useatt=False, ret_cls=False, conv2d=True, downsample=3,
        diffaug=True, dino_pretrain=True,
    )
    pred = net_d(rgb_in_minus1_to_1, clipcond, ref_rgb_in_minus1_to_1)
    loss = cri(pred, target_is_real=True, is_disc=False)
"""
from __future__ import annotations

import math
import os
import types
from typing import Callable, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.spectral_norm import SpectralNorm
from torch.utils.checkpoint import checkpoint as _torch_checkpoint
from torchvision.transforms import RandomCrop, Normalize, CenterCrop
import torchvision.transforms.functional as TF


# -----------------------------------------------------------------------------
# Local-weight paths.  Resolved at import time but can be overridden via
# environment variables before the import. The defaults match the layout the
# user committed under ``local/`` in this project.
# -----------------------------------------------------------------------------

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DINOV2_DEFAULT = os.path.join(
    _PROJECT_ROOT, "local", "dinov2", "vit_large_patch14_dinov2.lvd142m",
    "model.safetensors",
)
_CLIP_VITL14_DEFAULT = os.path.join(
    _PROJECT_ROOT, "local", "clip", "ViT-L-14.pt",
)
DINOV2_LOCAL_PATH = os.environ.get("DMD2_DINOV2_LOCAL", _DINOV2_DEFAULT)
CLIP_VITL14_LOCAL_PATH = os.environ.get("DMD2_CLIP_VITL14_LOCAL", _CLIP_VITL14_DEFAULT)


# -----------------------------------------------------------------------------
# DiffAugment (mit-han-lab/data-efficient-gans, BSD-2)
# -----------------------------------------------------------------------------

def _rand_brightness(x):
    return x + (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) - 0.5)


def _rand_saturation(x):
    m = x.mean(dim=1, keepdim=True)
    return (x - m) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) * 2) + m


def _rand_contrast(x):
    m = x.mean(dim=[1, 2, 3], keepdim=True)
    return (x - m) * (torch.rand(x.size(0), 1, 1, 1, dtype=x.dtype, device=x.device) + 0.5) + m


def _rand_translation(x, ratio: float = 0.125):
    sx = int(x.size(2) * ratio + 0.5)
    sy = int(x.size(3) * ratio + 0.5)
    tx = torch.randint(-sx, sx + 1, size=[x.size(0), 1, 1], device=x.device)
    ty = torch.randint(-sy, sy + 1, size=[x.size(0), 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(x.size(2), dtype=torch.long, device=x.device),
        torch.arange(x.size(3), dtype=torch.long, device=x.device),
        indexing="ij",
    )
    gx = torch.clamp(gx + tx + 1, 0, x.size(2) + 1)
    gy = torch.clamp(gy + ty + 1, 0, x.size(3) + 1)
    xp = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return xp.permute(0, 2, 3, 1).contiguous()[gb, gx, gy].permute(0, 3, 1, 2)


def _rand_cutout(x, ratio: float = 0.2):
    cs = (int(x.size(2) * ratio + 0.5), int(x.size(3) * ratio + 0.5))
    ox = torch.randint(0, x.size(2) + (1 - cs[0] % 2), size=[x.size(0), 1, 1], device=x.device)
    oy = torch.randint(0, x.size(3) + (1 - cs[1] % 2), size=[x.size(0), 1, 1], device=x.device)
    gb, gx, gy = torch.meshgrid(
        torch.arange(x.size(0), dtype=torch.long, device=x.device),
        torch.arange(cs[0], dtype=torch.long, device=x.device),
        torch.arange(cs[1], dtype=torch.long, device=x.device),
        indexing="ij",
    )
    gx = torch.clamp(gx + ox - cs[0] // 2, 0, x.size(2) - 1)
    gy = torch.clamp(gy + oy - cs[1] // 2, 0, x.size(3) - 1)
    mask = torch.ones(x.size(0), x.size(2), x.size(3), dtype=x.dtype, device=x.device)
    mask[gb, gx, gy] = 0
    return x * mask.unsqueeze(1)


_AUGMENT_FNS = {
    "color": [_rand_brightness, _rand_saturation, _rand_contrast],
    "translation": [_rand_translation],
    "cutout": [_rand_cutout],
}


def DiffAugment(x: torch.Tensor, policy: str = "") -> torch.Tensor:
    if not policy:
        return x
    for p in policy.split(","):
        for f in _AUGMENT_FNS[p]:
            x = f(x)
    return x.contiguous()


# -----------------------------------------------------------------------------
# GANLoss (SenseFlow's implementation, hinge default)
# -----------------------------------------------------------------------------

class GANLoss(nn.Module):
    def __init__(self, gan_type: str = "hinge", real_label_val: float = 1.0,
                 fake_label_val: float = 0.0, loss_weight: float = 1.0):
        super().__init__()
        self.gan_type = gan_type
        self.loss_weight = loss_weight
        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val
        if gan_type == "vanilla":
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_type == "lsgan":
            self.loss = nn.MSELoss()
        elif gan_type == "hinge":
            self.loss = nn.ReLU()
        else:
            raise NotImplementedError(f"GAN type {gan_type} is not implemented.")

    def get_target_label(self, input, target_is_real):
        v = self.real_label_val if target_is_real else self.fake_label_val
        return input.new_ones(input.size()) * v

    def forward(self, input, target_is_real, is_disc: bool = False, keepdim: bool = False):
        if self.gan_type == "hinge":
            if is_disc:
                input = -input if target_is_real else input
                if keepdim:
                    loss = self.loss(1 + input).mean(dim=(1,))
                else:
                    loss = self.loss(1 + input).mean()
            else:
                loss = -input.mean(dim=(1,)) if keepdim else -input.mean()
        else:
            loss = self.loss(input, self.get_target_label(input, target_is_real))
        return loss if is_disc else loss * self.loss_weight


# -----------------------------------------------------------------------------
# Building blocks (SenseFlow vfmgan.py)
# -----------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, fn: Callable):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return (self.fn(x) + x) / math.sqrt(2)


class _LinearLayer(nn.Module):
    """Drop-in replacement for SenseFlow's FullyConnectedLayer with
    activation='linear' — uses torch.addmm and matches the lr-multiplier
    weight init scheme (so behaviour is bit-equivalent at activation='linear')."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 lr_multiplier: float = 1.0, weight_init: float = 1.0,
                 bias_init: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.randn([out_features, in_features]) * (weight_init / lr_multiplier))
        bias_init_arr = np.broadcast_to(np.asarray(bias_init, dtype=np.float32), [out_features])
        self.bias = nn.Parameter(torch.from_numpy(bias_init_arr / lr_multiplier)) if bias else None
        self.weight_gain = lr_multiplier / math.sqrt(in_features)
        self.bias_gain = lr_multiplier

    def forward(self, x):
        w = self.weight.to(x.dtype) * self.weight_gain
        b = self.bias
        if b is not None:
            b = b.to(x.dtype) * (self.bias_gain if self.bias_gain != 1 else 1.0)
            return torch.addmm(b.unsqueeze(0), x, w.t())
        return x.matmul(w.t())


class SpectralConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        SpectralNorm.apply(self, name="weight", n_power_iterations=1, dim=0, eps=1e-12)


class SpectralConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        SpectralNorm.apply(self, name="weight", n_power_iterations=1, dim=0, eps=1e-12)


class BatchNormLocal(nn.Module):
    def __init__(self, num_features: int, affine: bool = True, virtual_bs: int = 8, eps: float = 1e-5):
        super().__init__()
        self.virtual_bs = virtual_bs
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        shape = x.size()
        if len(shape) == 4:
            x = x.reshape(shape[0], shape[1], -1)
        G = int(np.ceil(x.size(0) / self.virtual_bs))
        x = x.view(G, -1, x.size(-2), x.size(-1))
        m = x.mean([1, 3], keepdim=True)
        v = x.var([1, 3], keepdim=True, unbiased=False)
        x = (x - m) / torch.sqrt(v + self.eps)
        if self.affine:
            x = x * self.weight[None, :, None] + self.bias[None, :, None]
        return x.view(shape)


def _make_block(channels: int, kernel_size: int) -> nn.Module:
    return nn.Sequential(
        SpectralConv1d(channels, channels, kernel_size=kernel_size,
                       padding=kernel_size // 2, padding_mode="circular"),
        BatchNormLocal(channels),
        nn.LeakyReLU(0.2, True),
    )


def _make_block_2d(channels: int, kernel_size: int) -> nn.Module:
    return nn.Sequential(
        SpectralConv2d(channels, channels, kernel_size=kernel_size,
                       padding=kernel_size // 2, padding_mode="circular"),
        BatchNormLocal(channels),
        nn.LeakyReLU(0.2, True),
    )


class DiscHeadPlus(nn.Module):
    """1D head — features as (B, C, N_tokens) sequence."""

    def __init__(self, channels: int, c_dim: int, cmap_dim: int = 64, useatt: bool = False,
                 ret_cls: bool = False, downsample: int = 0):
        super().__init__()
        if useatt:
            raise NotImplementedError("useatt=True is not supported (SenseFlow OSS limitation).")
        self.channels = channels
        self.c_dim = c_dim
        self.cmap_dim = cmap_dim
        self.main = nn.Sequential(
            _make_block(channels, kernel_size=1),
            ResidualBlock(_make_block(channels, kernel_size=9 if not ret_cls else 1)),
        )
        assert c_dim > 0
        self.cmapper = _LinearLayer(c_dim, cmap_dim)
        self.refmapper = nn.Sequential(
            _make_block(channels, kernel_size=1),
            ResidualBlock(_make_block(channels, kernel_size=9 if not ret_cls else 1)),
            SpectralConv1d(channels, cmap_dim, kernel_size=1, padding=0),
        )
        self.cls = SpectralConv1d(channels, cmap_dim, kernel_size=1, padding=0)

    def forward(self, x, c, refimg):
        h = self.main(x)
        out = self.cls(h)
        cmap = self.cmapper(c).unsqueeze(-1)
        refmap = self.refmapper(refimg)
        out = (out * (cmap + refmap)).sum(1, keepdim=True) * (1.0 / math.sqrt(self.cmap_dim))
        return out


class DiscHeadPlus_2d(nn.Module):
    """2D head — features reshaped to (B, C, h, w)."""

    def __init__(self, channels: int, c_dim: int, cmap_dim: int = 64,
                 useatt: bool = False, ret_cls: bool = False, downsample: int = 0):
        super().__init__()
        if useatt or ret_cls:
            raise NotImplementedError("useatt / ret_cls are not supported here.")
        self.c_dim = c_dim
        self.cmap_dim = cmap_dim

        def maybe_downsample(level: int):
            if downsample > level:
                return SpectralConv2d(channels, channels, kernel_size=3, padding=1,
                                      padding_mode="circular", stride=2)
            return nn.Identity()

        self.main = nn.Sequential(
            _make_block_2d(channels, kernel_size=1),
            maybe_downsample(0),
            ResidualBlock(_make_block_2d(channels, kernel_size=3)),
            maybe_downsample(1),
            ResidualBlock(_make_block_2d(channels, kernel_size=3)),
            maybe_downsample(2),
        )
        self.cmapper = _LinearLayer(c_dim, cmap_dim)
        self.refmapper = nn.Sequential(
            _make_block_2d(channels, kernel_size=1),
            maybe_downsample(0),
            ResidualBlock(_make_block_2d(channels, kernel_size=3)),
            maybe_downsample(1),
            ResidualBlock(_make_block_2d(channels, kernel_size=3)),
            maybe_downsample(2),
            SpectralConv2d(channels, cmap_dim, kernel_size=1, padding=0),
        )
        self.cls = SpectralConv2d(channels, cmap_dim, kernel_size=1, padding=0)

    def forward(self, x, c, refimg):
        h = self.main(x)
        out = self.cls(h)
        cmap = self.cmapper(c).unsqueeze(-1).unsqueeze(-1)
        refmap = self.refmapper(refimg)
        out = (out * (cmap + refmap)).sum(1, keepdim=True) * (1.0 / math.sqrt(self.cmap_dim))
        return out


# -----------------------------------------------------------------------------
# DINO ViT backbone with multi-block hooks (port of vfmgan_utils.py)
# -----------------------------------------------------------------------------

class _AddReadout(nn.Module):
    def __init__(self, start_index: int = 1):
        super().__init__()
        self.start_index = start_index

    def forward(self, x):
        readout = (x[:, 0] + x[:, 1]) / 2 if self.start_index == 2 else x[:, 0]
        return x[:, self.start_index:] + readout.unsqueeze(1)


class _Transpose(nn.Module):
    def __init__(self, d0: int, d1: int):
        super().__init__()
        self.d0, self.d1 = d0, d1

    def forward(self, x):
        return x.transpose(self.d0, self.d1).contiguous()


_activations: Dict[str, torch.Tensor] = {}


def _get_activation(name: str):
    def hook(_m, _inp, output):
        _activations[name] = output
    return hook


def _resize_pos_embed(self, posemb, gs_h: int, gs_w: int):
    posemb_tok = posemb[:, : self.start_index]
    posemb_grid = posemb[0, self.start_index:]
    gs_old = int(math.sqrt(len(posemb_grid)))
    posemb_grid = posemb_grid.reshape(1, gs_old, gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=(gs_h, gs_w), mode="bilinear", align_corners=False)
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_h * gs_w, -1)
    return torch.cat([posemb_tok, posemb_grid], dim=1)


def _forward_flex(self, x, in_check: bool = False):
    B, C, H, W = x.size()
    x = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
    pos_embed = self._resize_pos_embed(
        self.pos_embed, H // self.patch_size[1], W // self.patch_size[0]
    )
    cls_tokens = self.cls_token.expand(x.size(0), -1, -1)
    x = torch.cat((cls_tokens, x), dim=1) + pos_embed
    x = self.pos_drop(x)
    for blk in self.blocks:
        if in_check:
            x = _torch_checkpoint(blk, x, use_reentrant=False)
        else:
            x = blk(x)
    return self.norm(x)


def _make_vit_backbone(model: nn.Module, patch_size=(16, 16), hooks=(2, 5, 8, 11),
                      hook_patch: bool = True, start_index: int = 1):
    pretrained = nn.Module()
    pretrained.model = model
    for i, h in enumerate(hooks):
        pretrained.model.blocks[h].register_forward_hook(_get_activation(str(i)))
    if hook_patch:
        pretrained.model.pos_drop.register_forward_hook(_get_activation(str(len(hooks))))
    pretrained.rearrange = nn.Sequential(_AddReadout(start_index), _Transpose(1, 2))
    pretrained.model.start_index = start_index
    pretrained.model.patch_size = patch_size
    pretrained.model.forward_flex = types.MethodType(_forward_flex, pretrained.model)
    pretrained.model._resize_pos_embed = types.MethodType(_resize_pos_embed, pretrained.model)
    return pretrained


def _forward_vit(pretrained: nn.Module, x: torch.Tensor, in_check: bool = False,
                return_cls: bool = False):
    pretrained.model.forward_flex(x, in_check)
    if return_cls:
        return {k: v[:, 0:1].transpose(1, 2).contiguous() for k, v in _activations.items()}
    return {k: pretrained.rearrange(v) for k, v in _activations.items()}


class DINO(nn.Module):
    def __init__(self, hooks=(2, 5, 8, 11), hook_patch: bool = True,
                 dino_name: str = "vit_small_patch16_224_dino", patch_size: int = 16,
                 use_checkpoint: bool = False, fix_res_dino: bool = True,
                 ret_cls: bool = False, dino_pretrain: bool = True,
                 local_weights_path: str | None = None):
        super().__init__()
        import timm
        from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        self.n_hooks = len(hooks) + int(hook_patch)
        self.fix_res_dino = fix_res_dino

        # When dino_pretrain=True, SenseFlow downloads weights via timm. We
        # avoid network access by loading from a local safetensors file
        # instead, which the project ships under ``local/dinov2/``.
        load_local = dino_pretrain and (local_weights_path is not None
                                        or dino_name.endswith("dinov2.lvd142m"))
        timm_kwargs = dict(pretrained=False if load_local else dino_pretrain)

        timm_model = timm.create_model(dino_name, **timm_kwargs)

        if load_local:
            path = local_weights_path or DINOV2_LOCAL_PATH
            if not os.path.isfile(path):
                raise FileNotFoundError(
                    f"[DINO] expected local DINOv2 weights at {path}. "
                    f"Set DMD2_DINOV2_LOCAL or pass local_weights_path."
                )
            import safetensors.torch as st
            sd = st.load_file(path)
            missing, unexpected = timm_model.load_state_dict(sd, strict=False)
            if missing or unexpected:
                print(f"[DINO] loaded {path}: missing={len(missing)} unexpected={len(unexpected)}")
            else:
                print(f"[DINO] loaded {path}: ALL keys matched ({sum(t.numel() for t in sd.values())/1e6:.1f}M params).")
            del sd

        self.model = _make_vit_backbone(
            timm_model,
            patch_size=(patch_size, patch_size), hooks=list(hooks), hook_patch=hook_patch,
        )
        self.model = self.model.eval().requires_grad_(False)
        self.img_resolution = self.model.model.patch_embed.img_size[0]
        self.embed_dim = self.model.model.embed_dim
        self.norm = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        self.use_checkpoint = use_checkpoint
        self.ret_cls = ret_cls
        self.in_check = True

    def forward(self, x):
        if self.use_checkpoint:
            return _torch_checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    def _forward(self, x):
        if self.fix_res_dino:
            x = F.interpolate(x, self.img_resolution, mode="area")
        x = self.norm(x)
        return _forward_vit(self.model, x, self.in_check, return_cls=self.ret_cls)


# -----------------------------------------------------------------------------
# ProjectedDiscriminatorPlus
# -----------------------------------------------------------------------------

class ProjectedDiscriminatorPlus(nn.Module):
    def __init__(self, c_dim: int, diffaug: bool = True, p_crop: float = 0.5,
                 dino_name: str = "vit_large_patch14_dinov2.lvd142m",
                 hooks: List[int] | None = None, crop_plan: str = "short",
                 use_checkpoint: bool = False, fix_res_dino: bool = True,
                 useatt: bool = False, ret_cls: bool = False, conv2d: bool = False,
                 downsample: int = 0, dino_pretrain: bool = True,
                 dino_local_path: str | None = None):
        super().__init__()
        if hooks is None:
            hooks = [2, 5, 8, 11]
            if "large" in dino_name:
                hooks = [5, 10, 14, 19, 23]
        self.c_dim = c_dim
        self.diffaug = diffaug
        self.p_crop = p_crop
        self.crop_plan = crop_plan
        self.conv2d = conv2d
        self.dino_pretrain = dino_pretrain
        ps = int(dino_name.split("_patch")[-1].split("_")[0])
        self.dino = DINO(dino_name=dino_name, patch_size=ps, hooks=tuple(hooks),
                         use_checkpoint=use_checkpoint, fix_res_dino=fix_res_dino,
                         ret_cls=ret_cls, dino_pretrain=dino_pretrain,
                         local_weights_path=dino_local_path)
        head_cls = DiscHeadPlus_2d if conv2d else DiscHeadPlus
        heads = []
        for i in range(self.dino.n_hooks):
            heads.append([str(i), head_cls(self.dino.embed_dim, c_dim, useatt=useatt,
                                          ret_cls=ret_cls, downsample=downsample)])
        self.heads = nn.ModuleDict(heads)
        self.dino_fp16 = False

    def train(self, mode: bool = True):
        if self.dino_pretrain:
            self.dino = self.dino.train(False)
        else:
            self.dino = self.dino.train(mode)
        self.heads = self.heads.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def _maybe_resize_crop(self, x, ref):
        if self.crop_plan in ("long", "longms", "longmms"):
            if np.random.random() < self.p_crop:
                short_len = min(list(x.size())[-2:])
                ratio = (self.dino.img_resolution + 1) / short_len
                if "mms" in self.crop_plan:
                    ratio *= float(np.random.choice([1.0, 1.25, 1.5, 1.75, 1.8, 2.0]))
                x = F.interpolate(x, scale_factor=ratio, mode="area")
                ref = F.interpolate(ref, scale_factor=ratio, mode="area")
                i, j, h, w = RandomCrop.get_params(
                    x, output_size=(self.dino.img_resolution, self.dino.img_resolution))
                x = TF.crop(x, i, j, h, w)
                ref = TF.crop(ref, i, j, h, w)
            else:
                long_len = max(list(x.size())[-2:])
                ratio = self.dino.img_resolution / long_len
                if "ms" in self.crop_plan:
                    ratio *= float(np.random.choice([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.25]))
                x = F.interpolate(x, scale_factor=ratio, mode="area")
                ref = F.interpolate(ref, scale_factor=ratio, mode="area")
                _, _, H, W = x.shape
                pad = [0, 0, 0, 0]
                if H < self.dino.img_resolution:
                    pad[2] = (self.dino.img_resolution - H) // 2
                    pad[3] = self.dino.img_resolution - H - pad[2]
                if W < self.dino.img_resolution:
                    pad[0] = (self.dino.img_resolution - W) // 2
                    pad[1] = self.dino.img_resolution - W - pad[0]
                x = F.pad(x, pad, "constant", 0)
                ref = F.pad(ref, pad, "constant", 0)
        elif self.crop_plan == "short":
            short_len = min(list(x.size())[-2:])
            ratio = self.dino.img_resolution / short_len
            x = F.interpolate(x, scale_factor=ratio, mode="area")
            ref = F.interpolate(ref, scale_factor=ratio, mode="area")
            if np.random.random() < self.p_crop:
                i, j, h, w = RandomCrop.get_params(
                    x, output_size=(self.dino.img_resolution, self.dino.img_resolution))
                x = TF.crop(x, i, j, h, w)
                ref = TF.crop(ref, i, j, h, w)
            else:
                x = CenterCrop(self.dino.img_resolution)(x)
                ref = CenterCrop(self.dino.img_resolution)(ref)
        elif self.crop_plan.lower() == "none":
            pass  # DINO does its own resize when fix_res_dino=True
        else:
            raise NotImplementedError(f"crop_plan={self.crop_plan}")
        return x, ref

    def forward(self, x, c, ref, timesteps=None, return_ref: bool = False):
        if self.diffaug:
            x = DiffAugment(x, policy="color,translation,cutout")
            # SenseFlow comments "ref image show do the same" but does NOT augment ref;
            # we follow the upstream behaviour exactly.
        x = x.add(1).div(2)
        ref = ref.add(1).div(2)
        x, ref = self._maybe_resize_crop(x, ref)
        if self.dino_fp16:
            with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16, cache_enabled=False):
                features = self.dino(x)
                ref_features = self.dino(ref)
        else:
            features = self.dino(x)
            ref_features = self.dino(ref)
        _, _, HH, WW = x.shape
        if self.conv2d:
            hh, ww = HH // 14, WW // 14
            for k in features:
                features[k] = features[k].reshape(features[k].shape[0], features[k].shape[1], hh, ww)
                ref_features[k] = ref_features[k].reshape(ref_features[k].shape[0], ref_features[k].shape[1], hh, ww)
        logits = []
        for k, head in self.heads.items():
            logits.append(head(features[k], c, ref_features[k].requires_grad_(True)).view(x.size(0), -1))
        logits = torch.cat(logits, dim=1)
        if return_ref:
            return logits, ref, ref_features
        return logits


# -----------------------------------------------------------------------------
# CLIP text embedder (port of senseflow/models/clip.py)
# -----------------------------------------------------------------------------

class CLIPTextEmbedder(nn.Module):
    """open_clip-based text encoder used as ``c`` (cmap conditioning) for
    VFM-GAN. Output is L2-normalised 768-d embedding (ViT-L/14 OpenAI weights).

    The original SenseFlow code calls ``open_clip.create_model('ViT-L/14',
    pretrained='openai')`` which downloads the OpenAI TorchScript checkpoint
    from a CDN. To avoid network access during training we instead load that
    same archive from disk: ``local/clip/ViT-L-14.pt`` (path overridable via
    ``DMD2_CLIP_VITL14_LOCAL`` env var or the ``local_weights_path`` kw).
    """

    def __init__(self, name: str = "ViT-L-14", pretrained: str = "openai",
                 local_weights_path: str | None = None):
        super().__init__()
        import open_clip
        from open_clip.model import build_model_from_openai_state_dict, get_cast_dtype
        self._open_clip = open_clip

        path = local_weights_path or CLIP_VITL14_LOCAL_PATH
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[CLIPTextEmbedder] expected local OpenAI CLIP weights at {path}. "
                f"Set DMD2_CLIP_VITL14_LOCAL or pass local_weights_path."
            )

        # OpenAI ships ViT-L-14 as a TorchScript archive, not a plain
        # state_dict. Mirror what open_clip.openai.load_openai_model does:
        # try jit.load first, fall back to torch.load.
        try:
            jit_model = torch.jit.load(path, map_location="cpu").eval()
            sd = jit_model.state_dict()
            del jit_model
        except RuntimeError:
            sd = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = {k[7:] if k.startswith("module.") else k: v
                      for k, v in sd["state_dict"].items()}

        self.model = build_model_from_openai_state_dict(sd, cast_dtype=get_cast_dtype("fp32"))
        self.model.float()
        self.model = self.model.eval().requires_grad_(False)
        self.txt_dim = self.model.ln_final.normalized_shape[0]
        print(f"[CLIPTextEmbedder] loaded {path} ({sum(p.numel() for p in self.model.parameters())/1e6:.1f}M params, txt_dim={self.txt_dim})")

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def encode_text(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        tok = self._open_clip.tokenize(texts).to(self.device)
        feat = self.model.encode_text(tok)
        return F.normalize(feat, dim=-1).float()

    def forward(self, texts):
        return self.encode_text(texts)
