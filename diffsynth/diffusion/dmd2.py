"""DMD2 distillation for Wan2.1-VACE, with the full SenseFlow recipe (ICLR 2026).

References
----------
- DMD2 paper:  https://arxiv.org/abs/2405.14867
- SenseFlow:   https://arxiv.org/abs/2506.00523 (FM adaptation of DMD + scaling)
- SenseFlow code:  https://github.com/XingtongGe/SenseFlow

The math here is a 1:1 port of
``senseflow/trainer/trainer_flux_senseflow.py`` (lines 700-967, 1147-1417),
generalised to call ``pipe.model_fn`` (Wan's flow-match velocity predictor)
instead of FLUX's ``transformer``.

We KEEP the DMD2 ingredients (paper § 3.2):
  1. Stochastic backward simulation for the multi-step student
  2. TTUR (μ_fake updates 5x more often than G)
  3. GAN auxiliary loss

…AND we KEEP the SenseFlow-specific scaling fixes:
  - IDA (Implicit Distribution Alignment): running EMA of G into μ_fake,
    ``param_fake = ida_w * param_fake + (1 - ida_w) * param_g``  (ida_w=0.97)
    See ``trainer_flux_senseflow.py`` lines 939-945. The IDA step itself
    happens in the runner; here we expose ``ida_step`` as a helper.
  - ISG (Intra-Segment Guidance): teacher rollout at a mid-timestep, with
    the student rolled out from there, compared (Charbonnier) against the
    student's direct rollout. See ``trainer_flux_senseflow.py`` lines
    700-773. We mirror that exactly via Wan's ``pipe.model_fn``.
  - VFM-GAN: DINO + CLIP-conditioned ``ProjectedDiscriminatorPlus`` on
    decoded RGB frames (sampled every 4 frames from the 33-frame student
    output). See ``diffsynth/diffusion/vfmgan.py``.

Public API
----------
  build_dmd2_aux_pipes(self_pipe, init_ckpt) -> (pipe_real, pipe_fake)
  PixelDiscriminator       # small Conv3d head on VAE latent (DMD2 default)
  GANLoss                  # hinge GAN loss (kept for the latent path)
  compute_distribution_matching_loss          # G's DM gradient (FM)
  compute_loss_fake                            # μ_fake critic loss (FM)
  sample_backward                              # stochastic K-step student rollout
  flow_match_step_x0                           # inference-side x0-stochastic FM step
  prepare_denoising_data                       # samples (timestep, sigma, noisy)
  get_isg_guidance                             # SenseFlow ISG loss
  ida_step                                     # SenseFlow IDA EMA update
  decode_frames_for_vfm                        # VAE-decode + sample frames for VFM-GAN
  build_vfm_discriminator                      # construct VFM-GAN net_d + GANLoss
"""
from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# Aux pipeline construction
# ----------------------------------------------------------------------


def _clone_vace(self_pipe):
    if getattr(self_pipe, "vace", None) is None:
        raise RuntimeError(
            "DMD2 requires `self_pipe.vace` to exist; got None. Make sure "
            "you've loaded a VACE-enabled Wan checkpoint."
        )
    return copy.deepcopy(self_pipe.vace)


class _SharedBackbonePipe:
    """Lightweight wrapper around an existing pipeline, swapping only ``vace``.

    All other heavy attributes (``dit``, ``vae``, ``text_encoder``, ``scheduler``,
    ``units``, ``model_fn``) are aliased to the source pipe. This means the 3
    pipelines (G / μ_real / μ_fake) jointly hold ONE copy of the DiT (~22 GB)
    and 3 copies of VACE (~6 GB each).
    """

    def __init__(self, src_pipe, vace_module):
        object.__setattr__(self, "_src_pipe", src_pipe)
        object.__setattr__(self, "vace", vace_module)
        object.__setattr__(self, "model_fn", src_pipe.model_fn)
        object.__setattr__(self, "scheduler", src_pipe.scheduler)
        object.__setattr__(self, "device", src_pipe.device)
        object.__setattr__(self, "torch_dtype", src_pipe.torch_dtype)

    def __getattr__(self, name):
        return getattr(self._src_pipe, name)


def build_dmd2_aux_pipes(self_pipe, init_ckpt: str | None = None):
    """Build (pipe_real, pipe_fake) pipelines.

    pipe_real.vace is FROZEN (no grad, eval mode); pipe_fake.vace is trainable.
    Both share self_pipe's DiT/VAE/T5/scheduler.
    """
    from ..core import load_state_dict

    # NOTE on ZeRO-3 interaction:
    # When this is called under deepspeed.zero.Init() (entered by Accelerator
    # with a stage-3 plugin), self_pipe.vace's params are pre-partitioned to
    # 0-shape shards. Both _clone_vace (which deepcopies the module) and
    # load_state_dict need the full-shape params to do their job. We:
    #  1. Wrap _clone_vace in GatheredParameters of self_pipe.vace so the
    #     deepcopy starts from full-shape weights.
    #  2. Wrap each load_state_dict in GatheredParameters of the cloned
    #     module's parameters — but the deepcopy may have produced regular
    #     (non-DS-tracked) tensors, in which case the gather is a no-op and
    #     the plain load just works on full-shape parameters.

    def _try_gather_then_load(target_module, state_dict, strict=False):
        """Load state_dict into target_module; gracefully handle the case
        where GatheredParameters fails (target has no DS-tracked params, e.g.
        if it's a deepcopy whose params were already gathered to full shape).
        """
        try:
            import deepspeed
            params = list(target_module.parameters())
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0):
                return target_module.load_state_dict(state_dict, strict=strict)
        except Exception:
            return target_module.load_state_dict(state_dict, strict=strict)

    def _clone_vace_safe(self_pipe):
        """Clone self_pipe.vace under ZeRO-3-aware gather so the deepcopy
        sees full-shape parameters."""
        try:
            import deepspeed
            src_params = list(self_pipe.vace.parameters())
            with deepspeed.zero.GatheredParameters(src_params, modifier_rank=0):
                return _clone_vace(self_pipe)
        except Exception:
            return _clone_vace(self_pipe)

    vace_real = _clone_vace_safe(self_pipe)
    if init_ckpt is not None:
        sd = load_state_dict(init_ckpt)
        missing, unexpected = _try_gather_then_load(vace_real, sd, strict=False)
        print(f"[DMD2] vace_real loaded {len(sd)} keys "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
        del sd
    for p in vace_real.parameters():
        p.requires_grad_(False)
    vace_real.eval()
    pipe_real = _SharedBackbonePipe(self_pipe, vace_real)

    vace_fake = _clone_vace_safe(self_pipe)
    if init_ckpt is not None:
        sd = load_state_dict(init_ckpt)
        missing, unexpected = _try_gather_then_load(vace_fake, sd, strict=False)
        print(f"[DMD2] vace_fake loaded {len(sd)} keys "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
        del sd
    for p in vace_fake.parameters():
        p.requires_grad_(True)
    vace_fake.train()
    pipe_fake = _SharedBackbonePipe(self_pipe, vace_fake)

    return pipe_real, pipe_fake


# ----------------------------------------------------------------------
# Logit-normal timestep sampling (matches SenseFlow / SD3 weighting)
# ----------------------------------------------------------------------


def _logit_normal_indices(num_train_timesteps: int, batch_size: int,
                          mode_scale: float = 1.29, device="cpu"):
    """Returns integer indices in [0, num_train_timesteps).

    Matches diffusers'
    ``compute_density_for_timestep_sampling(weighting_scheme='logit_normal',
    logit_mean=0, logit_std=1, mode_scale=1.29)``.
    """
    u = torch.normal(mean=0.0, std=1.0, size=(batch_size,), device=device)
    u = torch.sigmoid(u)
    # mode_scale "compresses" toward the middle; matches SD3 paper appendix
    u = (u - 0.5) * mode_scale + 0.5
    u = u.clamp(0.0, 1.0 - 1e-7)
    return (u * num_train_timesteps).long()


def _sd3_loss_weighting(sigmas: torch.Tensor):
    """diffusers' ``compute_loss_weighting_for_sd3('logit_normal', sigmas)``.

    For logit-normal scheme the weighting is exactly ``sigmas / (1 - sigmas)`` —
    we re-implement here to avoid pulling diffusers as a hard dep.
    Reference: ``diffusers/training_utils.py:compute_loss_weighting_for_sd3``.
    """
    # The diffusers implementation returns sigmas^-2 for "sigma_sqrt", and
    # for "logit_normal" simply returns 1. We follow the latter (which is what
    # SenseFlow's compute_loss_fake passes to MSE: weighting * MSE, equivalent
    # to a constant 1 on logit-normal timesteps).
    return torch.ones_like(sigmas)


# ----------------------------------------------------------------------
# Backward simulation (stochastic, matches SenseFlow trainer_flux:599-657)
# ----------------------------------------------------------------------


def _model_fn(pipe, inputs, timestep, *, with_grad: bool):
    # Belt-and-braces: ensure the pipe's vace clone is co-located with the
    # rest of the pipeline before we feed GPU tensors through it. The
    # validation offloader can leave clones on CPU after a reload if they
    # weren't registered child modules at the time. We move them once here;
    # the .to() is a no-op when the module is already on the right device.
    target_device = inputs.get("latents")
    if target_device is not None and isinstance(target_device, torch.Tensor):
        target_device = target_device.device
    else:
        target_device = pipe.device
    target_dtype = pipe.torch_dtype
    vace = getattr(pipe, "vace", None)
    if vace is not None:
        try:
            first_p = next(vace.parameters())
            if first_p.device != target_device:
                vace.to(device=target_device, dtype=target_dtype)
        except StopIteration:
            pass

    # The DiT's time_embedding weights are pipe.torch_dtype (bf16). Make sure
    # the timestep tensor we pass in is the same dtype, otherwise nn.Linear
    # raises "mat1 and mat2 must have the same dtype".
    if isinstance(timestep, torch.Tensor):
        if timestep.dtype != target_dtype or timestep.device != target_device:
            timestep = timestep.to(device=target_device, dtype=target_dtype)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        return pipe.model_fn(**models, **inputs, timestep=timestep)


def sample_backward(
    pipe,
    inputs_shared: dict,
    *,
    num_denoising_step: int = 4,
    denoising_step_list: torch.Tensor | None = None,
    target_shape=None,
):
    """Stochastic multi-step student rollout.

    Reproduces ``trainer_flux_senseflow.py:sample_backward`` (lines 599-657)
    but routed through Wan's ``pipe.model_fn``.

    Returns
    -------
    generated_image : (B, C, T, h, w) tensor — the student's predicted x_0
                       at the chosen step ``s`` (NO grad attached here; the
                       caller will rerun with grad if needed)
    return_timestep : (B,) tensor with the timestep used at step s
    selected_step   : int in [0, num_denoising_step)
    """
    if denoising_step_list is None:
        # Default: shift-5 Wan FM schedule mapped to [0, 1000]; use the same
        # 4-step inference schedule the model will actually use.
        pipe.scheduler.set_timesteps(num_denoising_step, training=False, shift=5)
        denoising_step_list = pipe.scheduler.timesteps.clone().to(pipe.device)

    if target_shape is None:
        target_shape = inputs_shared["input_latents"].shape

    device = pipe.device
    dtype = pipe.torch_dtype
    batch_size = target_shape[0]

    # Single uniform random step for this iteration (shared across all GPUs:
    # SenseFlow generates a per-rank value, we keep it simple per-iteration).
    selected_step = int(torch.randint(0, num_denoising_step, (1,)).item())

    # Pure noise initialization at sigma=1
    generated_image = torch.randn(target_shape, device=device, dtype=dtype)

    work = dict(inputs_shared)
    first_frame = work.get("first_frame_latents", None)

    # Roll forward step-by-step under no_grad.
    for j in range(selected_step):
        constant = denoising_step_list[j]
        current_sigmas = (constant / 1000.0).to(dtype)
        # *** STOCHASTIC noise injection (the DMD2 "x0-renoise" rule) ***
        cur_noise = torch.randn_like(generated_image)
        noisy = current_sigmas * cur_noise + (1.0 - current_sigmas) * generated_image

        if first_frame is not None:
            noisy[:, :, 0:1] = first_frame

        work["latents"] = noisy
        t_step = (constant.expand(batch_size) if constant.ndim == 0
                  else constant).to(dtype=dtype, device=device)
        v = _model_fn(pipe, work, t_step, with_grad=False)
        # FM "noise prediction" interpretation -> x0 estimate (matches
        # FlowMatchEulerX0Scheduler.step in scripts_flux/test_flux_senseflow.py)
        generated_image = noisy - current_sigmas * v
        if first_frame is not None:
            generated_image = torch.cat(
                [first_frame, generated_image[:, :, 1:]], dim=2
            )

    return_timestep = denoising_step_list[selected_step].expand(batch_size).to(
        device=device, dtype=dtype
    )
    return generated_image, return_timestep, selected_step, denoising_step_list


def prepare_denoising_data(
    pipe,
    inputs_shared: dict,
    *,
    num_denoising_step: int = 4,
    denoising_step_list: torch.Tensor | None = None,
    backward_simulation: bool = True,
):
    """Either rolls out the student (backward sim) or just adds noise to the
    real clean latent. Picks one OR the other for this iteration; the caller
    passes a uniform Bernoulli flag at training time (50/50 by default,
    matching SenseFlow line 797).

    Returns
    -------
    timesteps      : (B,) tensor (timestep used)
    cur_sigmas     : (B, ...) broadcastable sigma value(s)
    noisy_image    : (B, C, T, h, w) the noisy x_t fed to the student
    clean_image    : (B, C, T, h, w) the x_0 used (either student rollout or real)
    indices        : (B,) tensor of indices into ``denoising_step_list`` —
                     when ``backward_simulation=True`` all entries are equal
                     (the single shared sampled step); otherwise per-sample
                     uniform draws. ISG consumes the first entry.
    """
    if denoising_step_list is None:
        pipe.scheduler.set_timesteps(num_denoising_step, training=False, shift=5)
        denoising_step_list = pipe.scheduler.timesteps.clone().to(pipe.device)

    real_x0 = inputs_shared["input_latents"]
    batch_size = real_x0.shape[0]
    device = real_x0.device
    dtype = real_x0.dtype

    # Sample a step index for the noise schedule
    indices = torch.randint(0, num_denoising_step, (batch_size,),
                            device=device, dtype=torch.long)
    timesteps = denoising_step_list.to(device)[indices].to(dtype)

    if backward_simulation:
        clean_image, timesteps_bw, selected_step, _ = sample_backward(
            pipe, inputs_shared,
            num_denoising_step=num_denoising_step,
            denoising_step_list=denoising_step_list,
            target_shape=real_x0.shape,
        )
        # SenseFlow uses the BACKWARD-SIM timestep as the denoising timestep.
        timesteps = timesteps_bw
        # And replaces per-sample indices with the single shared selected step
        indices = torch.full(
            (batch_size,), int(selected_step),
            device=device, dtype=torch.long,
        )
    else:
        clean_image = real_x0

    cur_sigmas = (timesteps / 1000.0).to(dtype)
    while cur_sigmas.ndim < clean_image.ndim:
        cur_sigmas = cur_sigmas.unsqueeze(-1)

    noise = torch.randn_like(clean_image)
    noisy_image = cur_sigmas * noise + (1.0 - cur_sigmas) * clean_image

    return timesteps, cur_sigmas, noisy_image, clean_image, indices


# ----------------------------------------------------------------------
# DM loss (G's distribution matching) — FM form, matches SenseFlow
# ----------------------------------------------------------------------


def compute_distribution_matching_loss(
    pipe_real,
    pipe_fake,
    *,
    latents: torch.Tensor,
    inputs_shared: dict,
    inputs_nega: dict | None = None,
    cfg_range: tuple[float, float] = (1.0, 8.0),
):
    """G's distribution-matching loss (flow-match form).

    Mirrors ``trainer_flux_senseflow.py:compute_distribution_matching_loss``
    lines 1176-1279, but Wan has no guidance-embed so we do classic CFG (two
    forward passes through pipe_real: cond + uncond).

    Args
    ----
    pipe_real    : frozen teacher pipeline
    pipe_fake    : trainable critic pipeline (μ_fake)
    latents      : (B, C, T, h, w) — the generator's predicted x_0 (NOT noisy);
                    this is the value whose distribution we match to the
                    teacher's clean-image distribution. ``latents`` MUST require
                    grad if you want the DM loss to update G.
    inputs_shared: positive-cond + shared kwargs for ``pipe.model_fn``
    inputs_nega  : negative-cond fields. When non-None and cfg ≠ 1, we run
                    pipe_real twice (cond + uncond) and combine; otherwise we
                    only use cond.
    cfg_range    : per-iteration uniform sample for the teacher's CFG scale.
                    SenseFlow uses [1, 8] (random). Pass (c, c) to fix it.
    """
    original_latents = latents
    batch_size = latents.shape[0]

    with torch.no_grad():
        # ---- Sample timestep with logit-normal density ----
        num_train = pipe_real.scheduler.num_train_timesteps
        # Use the FULL (1000-step) train schedule for DM loss timestep sampling,
        # not the 4-step inference schedule.
        pipe_real.scheduler.set_timesteps(num_train, training=True)
        full_sigmas = pipe_real.scheduler.sigmas.to(latents.device)
        full_timesteps = pipe_real.scheduler.timesteps.to(latents.device)

        idx = _logit_normal_indices(num_train, batch_size, device=latents.device)
        timesteps = full_timesteps[idx].to(dtype=latents.dtype)
        sigmas = full_sigmas[idx].to(dtype=latents.dtype)
        while sigmas.ndim < latents.ndim:
            sigmas = sigmas.unsqueeze(-1)

        noise = torch.randn_like(latents)
        # FM forward: x_t = (1 - σ) x_0 + σ noise
        noisy_image = (1.0 - sigmas) * latents + sigmas * noise

        # Don't forget the first-frame freezing rule
        first_frame = inputs_shared.get("first_frame_latents", None)
        if first_frame is not None:
            noisy_image[:, :, 0:1] = first_frame

        # μ_fake forward (no grad — this is for G's loss, μ_fake's params come
        # from L_fake elsewhere)
        fake_inputs = dict(inputs_shared)
        fake_inputs["latents"] = noisy_image
        pred_fake_noise = _model_fn(pipe_fake, fake_inputs, timesteps, with_grad=False)
        pred_fake_image = (noisy_image - sigmas * pred_fake_noise)
        # Memory optimization: pred_fake_noise (the raw v-pred output of pipe_fake,
        # ~6 GB at 33f) is no longer needed once it's been turned into
        # pred_fake_image. fake_inputs likewise just holds a (B,C,T,h,w) latents
        # ref. Drop both before pipe_real's two forwards so the allocator can
        # reuse those blocks for μ_real's intermediates.
        del pred_fake_noise, fake_inputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # μ_real forward with classic CFG (Wan has no guidance-embed)
        # Memory optimization 2026-05-17: μ_real cond+uncond produces two ~6 GB
        # activation peaks (DiT 14B + VACE 14B → ~7 GB peak per forward at 33f).
        # Without explicit release, both v_real_cond and v_real_uncond stay live
        # until the end of this scope, doubling the μ_real footprint to ~14 GB
        # right when G's backward graph is also being built. Release each cond
        # block as soon as its contribution to v_real is fused, then trim
        # allocator fragments before moving on.
        real_inputs_pos = dict(inputs_shared)
        real_inputs_pos["latents"] = noisy_image
        v_real_cond = _model_fn(pipe_real, real_inputs_pos, timesteps, with_grad=False)

        c = float(torch.empty(1).uniform_(cfg_range[0], cfg_range[1]).item())
        if c != 1.0 and inputs_nega is not None:
            real_inputs_neg = dict(inputs_shared)
            for k, v in inputs_nega.items():
                real_inputs_neg[k] = v
            real_inputs_neg["latents"] = noisy_image
            v_real_uncond = _model_fn(pipe_real, real_inputs_neg, timesteps, with_grad=False)
            # Fuse cond + uncond into v_real, then drop both intermediates.
            v_real = v_real_uncond + c * (v_real_cond - v_real_uncond)
            del v_real_uncond, v_real_cond, real_inputs_neg, real_inputs_pos
        else:
            v_real = v_real_cond
            del v_real_cond, real_inputs_pos
        # Trim allocator caches now — both pipe_real forwards are done and
        # their ~14 GB of temporary buffers (attention K/V, MLP intermediates,
        # ZeRO-3 prefetched param shards) should be reclaimable immediately,
        # giving G's backward graph more headroom.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pred_real_image = (noisy_image - sigmas * v_real)
        del v_real

        # DM gradient (FM form, eq. SenseFlow line 1259-1263)
        p_real = (latents - pred_real_image)
        p_fake = (latents - pred_fake_image)
        # Drop the two ~6 GB pred_*_image intermediates as soon as their
        # contribution is captured in p_real / p_fake — both are no longer
        # needed after this point and would otherwise sit live until the
        # `with torch.no_grad()` block exits.
        del pred_real_image, pred_fake_image
        # Per-sample magnitude normalization (NOT per-element); this matches
        # SenseFlow exactly — note it's |p_real|.mean(...), not |grad|.mean(...).
        denom = torch.abs(p_real).float().mean(
            dim=tuple(range(1, p_real.ndim)), keepdim=True
        ).clamp_min(1e-8)
        grad = (p_real - p_fake).float() / denom
        grad = torch.nan_to_num(grad)
        del p_real, p_fake, denom

    # Surrogate loss: backward through ``original_latents`` deposits the
    # gradient ``grad`` exactly. (SenseFlow line 1265.)
    loss = 0.5 * F.mse_loss(
        original_latents.float(),
        (original_latents.float() - grad).detach(),
        reduction="mean",
    )

    log = {
        "dm_grad_norm": float(grad.norm().item()),
        "dm_cfg": c,
    }
    return loss, log


# ----------------------------------------------------------------------
# μ_fake critic loss (FM form, matches SenseFlow trainer_flux:1281-1358)
# ----------------------------------------------------------------------


def compute_loss_fake(
    pipe_fake,
    *,
    latents: torch.Tensor,
    inputs_shared: dict,
):
    """μ_fake's training loss: predict the FM target ``noise - x0`` on
    student-generated x_0 (passed in detached).

    Mirrors ``trainer_flux_senseflow.py:compute_loss_fake`` lines 1281-1358.
    """
    latents = latents.detach()
    batch_size = latents.shape[0]

    num_train = pipe_fake.scheduler.num_train_timesteps
    pipe_fake.scheduler.set_timesteps(num_train, training=True)
    full_sigmas = pipe_fake.scheduler.sigmas.to(latents.device)
    full_timesteps = pipe_fake.scheduler.timesteps.to(latents.device)

    idx = _logit_normal_indices(num_train, batch_size, device=latents.device)
    timesteps = full_timesteps[idx].to(dtype=latents.dtype)
    sigmas = full_sigmas[idx].to(dtype=latents.dtype)
    while sigmas.ndim < latents.ndim:
        sigmas = sigmas.unsqueeze(-1)

    noise = torch.randn_like(latents)
    noisy_image = (1.0 - sigmas) * latents + sigmas * noise

    first_frame = inputs_shared.get("first_frame_latents", None)
    if first_frame is not None:
        noisy_image[:, :, 0:1] = first_frame

    fake_inputs = dict(inputs_shared)
    fake_inputs["latents"] = noisy_image
    pred_fake_noise = _model_fn(pipe_fake, fake_inputs, timesteps, with_grad=True)

    target = noise - latents  # FM training target
    if first_frame is not None:
        pred_fake_noise = pred_fake_noise[:, :, 1:]
        target = target[:, :, 1:]

    weighting = _sd3_loss_weighting(sigmas).to(pred_fake_noise.device)
    weighting = weighting.float()
    if weighting.ndim < pred_fake_noise.ndim:
        # broadcast-compatible
        for _ in range(pred_fake_noise.ndim - weighting.ndim):
            weighting = weighting.unsqueeze(-1)

    loss_fake = ((weighting * (pred_fake_noise.float() - target.float()) ** 2)
                 .reshape(target.shape[0], -1).mean(dim=1)).mean()

    log = {"loss_fake_raw": float(loss_fake.item())}
    return loss_fake, log


# ----------------------------------------------------------------------
# Inference-side stochastic step  (matches FlowMatchEulerX0Scheduler in
# scripts_flux/test_flux_senseflow.py:13-49)
# ----------------------------------------------------------------------


@torch.no_grad()
def flow_match_step_x0(model_output, sigma, sigma_next, sample):
    """Stochastic FM step used at inference time for a DMD2-distilled
    student. The student should be evaluated under the SAME sampler
    used in training, otherwise we recreate the train/inference mismatch
    DMD2 was designed to fix.

    x0       = sample - σ * model_output
    x_prev   = (1 - σ_next) x0 + σ_next * noise
    """
    sample = sample.float()
    x0 = sample - sigma * model_output.float()
    noise = torch.randn_like(sample)
    prev = (1 - sigma_next) * x0 + sigma_next * noise
    return prev.to(model_output.dtype)


# ----------------------------------------------------------------------
# Discriminator (3D-conv on VAE latent — kept from v1, smaller and matched
# to the latent-space input we already have)
# ----------------------------------------------------------------------


class PixelDiscriminator(nn.Module):
    """Light 3D-conv head that classifies CLEAN VAE latents as real vs fake.

    SenseFlow uses a heavier DINO+CLIP perceptual discriminator on decoded
    pixels. For DMD2 (per the original paper) the standard recipe is a small
    feature head on the latent itself; we follow that to save compute.

    Input  : (B, C=16, T, h, w) Wan VAE latent
    Output : (B,) scalar logit (no sigmoid; consumer applies hinge)

    DType policy
    ------------
    The discriminator's *parameters* end up in whatever dtype
    accelerate/DeepSpeed casts the training module to (bf16 for us). The
    forward used to do ``latents.float()`` which then mismatched the bf16
    weights → "Input type (float) and bias type (c10::BFloat16)".

    Fix: align input to the parameter dtype at the entry, and emit the
    logit cast back to float32 at the exit (so downstream surrogate-loss
    arithmetic is numerically stable). This matches how SenseFlow's
    ``ProjectedDiscriminatorPlus`` handles bf16 — DINO is cast manually.
    """

    def __init__(self, in_channels: int = 16, hidden: int = 128):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv3d(c_in, c_out, 3, stride=2, padding=1),
                nn.GroupNorm(8, c_out),
                nn.SiLU(inplace=True),
            )

        self.net = nn.Sequential(
            block(in_channels, hidden),
            block(hidden, hidden * 2),
            block(hidden * 2, hidden * 2),
            block(hidden * 2, hidden * 4),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(1),
            nn.Linear(hidden * 4, 1),
        )

        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, latents):
        # Match input dtype to the module's actual weight dtype (whatever
        # accelerate cast it to). This avoids "Input type (float) and bias
        # type (c10::BFloat16)" / "(c10::Float)" mismatches regardless of
        # how the framework decides to cast the parameters.
        try:
            param_dtype = next(self.parameters()).dtype
        except StopIteration:
            param_dtype = latents.dtype
        if latents.dtype != param_dtype:
            latents = latents.to(param_dtype)
        out = self.net(latents).squeeze(-1)
        # Cast logit to float32 so the downstream hinge / averaging is
        # done in fp32 for numerical stability.
        return out.float()


class GANLoss(nn.Module):
    """Hinge-style GAN loss (matches SenseFlow's `GANLoss(gan_type='hinge')`).

    Always computes in float32 for numerical stability — the input logits are
    upcast on entry. Output stays float32; the runner mixes it with the
    float32 ``timew`` weighting and backwards through DeepSpeed's bf16-cast
    parameters fine.
    """

    def __init__(self, real_label: float = 1.0, fake_label: float = 0.0):
        super().__init__()
        self.real_label = real_label
        self.fake_label = fake_label

    def forward(self, logits, target_is_real: bool, is_disc: bool, keepdim: bool = False):
        logits = logits.float()  # always do hinge in fp32
        if is_disc:
            if target_is_real:
                loss = F.relu(1.0 - logits)
            else:
                loss = F.relu(1.0 + logits)
        else:
            # generator: maximize -logits (hinge G uses -logits.mean())
            loss = -logits
        if not keepdim:
            return loss.mean()
        return loss


# ----------------------------------------------------------------------
# SenseFlow ISG  (intra-segment guidance)
#   trainer_flux_senseflow.py lines 700-773
# ----------------------------------------------------------------------


def get_isg_guidance(
    pipe_real,
    pipe_g,
    *,
    noisy_image: torch.Tensor,
    timestep_indice,                # int, 0-d tensor, or (B,) tensor of indices
    denoising_step_list: torch.Tensor,
    generator_pred: torch.Tensor,
    inputs_shared: dict,
    cfg_range: tuple[float, float] = (1.0, 8.0),
    inputs_nega: dict | None = None,
):
    """Intra-Segment Guidance loss (Charbonnier between two student paths
    landing on the same prev-timestep).

    Mirrors ``trainer_flux_senseflow.py:get_isg_guidance`` (lines 700-773).
    Wan has no guidance-embed, so the teacher CFG is implemented as classic
    two-pass cond+uncond.

    Parameters
    ----------
    pipe_real : frozen teacher pipeline (μ_real)
    pipe_g    : the generator's pipeline (current student model)
    noisy_image : (B, C, T, h, w) — x_t fed into the student this step
    timestep_indice : index into ``denoising_step_list`` for the *current* step.
        SenseFlow expects either an int or 0-d tensor; we accept (B,) too and
        squeeze when it's constant. Values in [0, num_denoising_step).
    denoising_step_list : 1-D tensor of timesteps (e.g. 4-step inference list)
    generator_pred : student's velocity prediction at (noisy_image, timestep).
        Used to compute the "direct" path generator_x_prev = noisy + (t_prev-t)/1000 * v.
    inputs_shared / inputs_nega : the same as in compute_distribution_matching_loss.

    Returns
    -------
    isg_loss : scalar tensor
    target_x_prev, generated_x_prev : tensors (for logging only)
    """
    # Normalise timestep_indice: ISG operates on a single shared step (per
    # SenseFlow, the same one selected for backward simulation).
    if isinstance(timestep_indice, torch.Tensor):
        if timestep_indice.ndim > 0:
            timestep_indice = timestep_indice.flatten()[0]
    timestep_indice_int = int(timestep_indice)
    K = denoising_step_list.shape[0]
    timestep_indice_int = max(0, min(timestep_indice_int, K - 1))

    timestep = denoising_step_list[timestep_indice_int].to(noisy_image.device)
    if timestep_indice_int == K - 1:
        timestep_prev = torch.zeros_like(timestep)
    else:
        timestep_prev = denoising_step_list[timestep_indice_int + 1].to(noisy_image.device)

    # Sample t_mid uniformly in (t_prev+20, t-20)
    lo = int(torch.ceil(timestep_prev + 20).item())
    hi = int(torch.floor(timestep - 20).item()) + 1
    if hi <= lo:
        # Window degenerate (shouldn't happen with shift=5 4-step schedule);
        # fall back to the midpoint.
        timestep_mid_val = float((timestep + timestep_prev).item()) / 2.0
        timestep_mid = torch.tensor(timestep_mid_val, device=noisy_image.device, dtype=timestep.dtype)
    else:
        timestep_mid = torch.randint(lo, hi, (1,), device=noisy_image.device).to(timestep.dtype)
        timestep_mid = timestep_mid.squeeze()

    batch_size = noisy_image.shape[0]
    dtype = noisy_image.dtype

    # ---- Reference path (no grad): teacher rolls noisy_image -> x_mid, then
    # student rolls x_mid -> target_x_prev.
    with torch.no_grad():
        # Teacher forward at `timestep` with random CFG
        c = float(torch.empty(1).uniform_(cfg_range[0], cfg_range[1]).item())
        t_full = timestep.expand(batch_size).to(dtype=dtype)
        real_inputs_pos = dict(inputs_shared)
        real_inputs_pos["latents"] = noisy_image
        v_real_cond = _model_fn(pipe_real, real_inputs_pos, t_full, with_grad=False)
        if c != 1.0 and inputs_nega is not None:
            real_inputs_neg = dict(inputs_shared)
            for k, v in inputs_nega.items():
                real_inputs_neg[k] = v
            real_inputs_neg["latents"] = noisy_image
            v_real_uncond = _model_fn(pipe_real, real_inputs_neg, t_full, with_grad=False)
            real_score_pred = v_real_uncond + c * (v_real_cond - v_real_uncond)
            # Memory optimization: fuse cond/uncond into real_score_pred and drop
            # the ~14 GB of pipe_real intermediates before the student forward.
            del v_real_uncond, v_real_cond, real_inputs_neg, real_inputs_pos
        else:
            real_score_pred = v_real_cond
            del v_real_cond, real_inputs_pos
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Roll x_t -> x_mid using SenseFlow's eq.: x_mid = x_t + (t_mid - t)/1000 * v
        # (note: this is the "noise prediction" parameterization used in FLUX,
        # which in FM means x_t + Δσ * v where Δσ = (t_mid - t)/1000.)
        x_mid = (noisy_image + ((timestep_mid - timestep) / 1000.0) * real_score_pred).to(dtype)

        # Student forward at x_mid, t_mid (no grad — only the direct path
        # carries gradient, the reference path is treated as a target)
        t_mid_full = timestep_mid.expand(batch_size).to(dtype=dtype)
        g_inputs = dict(inputs_shared)
        g_inputs["latents"] = x_mid
        student_pred_at_mid = _model_fn(pipe_g, g_inputs, t_mid_full, with_grad=False)
        target_x_prev = (x_mid + ((timestep_prev - timestep_mid) / 1000.0) * student_pred_at_mid).to(dtype)

    # Direct path (this carries gradient through generator_pred -> G's params)
    generated_x_prev = noisy_image + ((timestep_prev - timestep) / 1000.0) * generator_pred

    # Charbonnier loss (sqrt(diff^2 + ε^2) - ε with ε=0.001)
    diff = (generated_x_prev.float() - target_x_prev.float())
    isg_loss = torch.mean(torch.sqrt(diff ** 2 + 0.001 ** 2) - 0.001)
    return isg_loss, target_x_prev, generated_x_prev


# ----------------------------------------------------------------------
# SenseFlow IDA  (implicit distribution alignment)
#   trainer_flux_senseflow.py lines 939-945
# ----------------------------------------------------------------------


@torch.no_grad()
def ida_step(g_module: nn.Module, fake_module: nn.Module, ida_w: float = 0.97):
    """Move μ_fake's parameters fractionally toward G's, every G step.

    ``param_fake = ida_w * param_fake + (1 - ida_w) * param_g`` for every
    name shared between G and μ_fake. The two modules must have identical
    state dicts (which is guaranteed because ``build_dmd2_aux_pipes`` clones
    ``self_pipe.vace`` and reloads the same init checkpoint into both).
    """
    if ida_w >= 1.0:
        return
    src = dict(g_module.named_parameters())
    for name_b, p_b in fake_module.named_parameters():
        p_a = src.get(name_b)
        if p_a is None:
            continue
        if not p_a.requires_grad:
            continue
        # In place: fake = ida_w * fake + (1 - ida_w) * g
        p_b.data.mul_(ida_w).add_(p_a.data, alpha=1.0 - ida_w)


# ----------------------------------------------------------------------
# VFM-GAN: VAE-decode + frame sampling helpers
# ----------------------------------------------------------------------


def decode_frames_for_vfm(
    vae,
    latent: torch.Tensor,
    *,
    frame_stride: int = 4,
    differentiable: bool = True,
):
    """Decode a Wan VAE latent (B, C, T, h, w) and return RGB frames in [-1, 1].

    Returns
    -------
    frames : (B*N, 3, H, W) where N is the number of sampled latent frames
             (one for each ``frame_stride`` along T, plus the last one).
    n_per_clip : int, the value of N (so the caller can reshape).

    The sampling pattern matches our project decision: "one sample every 4 frames
    (~8 frames)". For a 33-frame clip this yields ~9 frames; for a Wan
    latent with T=25 latent frames that yields ~7 RGB frames once decoded.
    """
    if latent.ndim != 5:
        raise ValueError(f"Expected (B, C, T, h, w); got shape {latent.shape}")
    T = latent.shape[2]
    frame_idx = list(range(0, T, max(1, frame_stride)))
    if (T - 1) not in frame_idx:
        frame_idx.append(T - 1)
    n_per_clip = len(frame_idx)
    sub_latent = latent[:, :, frame_idx]

    # Decode. Wan VAE expects (B, C, T, h, w) and outputs (B, 3, T*scale, H, W).
    if differentiable:
        decoded = _wan_vae_decode(vae, sub_latent)
    else:
        with torch.no_grad():
            decoded = _wan_vae_decode(vae, sub_latent)

    # decoded shape: (B, 3, T_out, H, W); we want (B*T_out, 3, H, W).
    if decoded.ndim == 5:
        B, C, T_out, H, W = decoded.shape
        # Sub-sample again so we keep one image per latent frame, ignoring
        # the temporal upsampling factor.
        if T_out >= n_per_clip:
            tstep = max(1, T_out // n_per_clip)
            sel = list(range(0, T_out, tstep))[:n_per_clip]
            decoded = decoded[:, :, sel]
        else:
            n_per_clip = T_out
        decoded = decoded.permute(0, 2, 1, 3, 4).reshape(B * decoded.shape[2], C, H, W)
    else:
        # already image-shaped (B, 3, H, W)
        n_per_clip = 1

    # Wan VAE outputs in roughly [-1, 1] already; clamp to be safe.
    decoded = decoded.clamp(-1.0, 1.0)
    return decoded, n_per_clip


def _wan_vae_decode(vae, latent: torch.Tensor) -> torch.Tensor:
    """Best-effort wrapper around the project's Wan VAE.

    The diffsynth Wan VAE exposes ``decode(latents)`` returning a tensor;
    older builds nest it under ``.sample``.
    """
    out = vae.decode(latent)
    if hasattr(out, "sample"):
        out = out.sample
    return out


def build_vfm_discriminator(
    *,
    c_dim: int = 768,
    dino_name: str = "vit_large_patch14_dinov2.lvd142m",
    hooks=(2, 5, 8, 10, 14, 19, 23),
    crop_plan: str = "none",
    p_crop: float = 0.5,
    use_checkpoint: bool = False,
    fix_res_dino: bool = True,
    useatt: bool = False,
    ret_cls: bool = False,
    conv2d: bool = True,
    downsample: int = 3,
    diffaug: bool = True,
    dino_pretrain: bool = True,
):
    """Construct the SenseFlow ProjectedDiscriminatorPlus (DINO + CLIP cmap)
    discriminator with the same hyperparameters used in
    ``trainer_flux_senseflow.py`` lines 491-516.

    Returns ``(net_d, cri_gan, clip_text_embedder)``.
    """
    from .vfmgan import (
        ProjectedDiscriminatorPlus,
        GANLoss as VFMGANLoss,
        CLIPTextEmbedder,
    )
    net_d = ProjectedDiscriminatorPlus(
        c_dim=c_dim, dino_name=dino_name, hooks=list(hooks),
        crop_plan=crop_plan, p_crop=p_crop, use_checkpoint=use_checkpoint,
        fix_res_dino=fix_res_dino, useatt=useatt, ret_cls=ret_cls,
        conv2d=conv2d, downsample=downsample, diffaug=diffaug,
        dino_pretrain=dino_pretrain,
    )
    cri = VFMGANLoss(gan_type="hinge", real_label_val=1.0, fake_label_val=0.0,
                     loss_weight=1.0)
    clip_emb = CLIPTextEmbedder(name="ViT-L/14", pretrained="openai")
    return net_d, cri, clip_emb
