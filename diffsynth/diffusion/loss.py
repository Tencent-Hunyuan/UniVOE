from .base_pipeline import BasePipeline
import torch


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    
    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
    
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


def FlowMatchSFTLossWithMaskWeighting(pipe: BasePipeline, mask_loss_weight=5.0, **inputs):
    """
    Mask-weighted flow matching SFT loss for inpainting (VACE).
    Assigns higher loss weight to occluded (mask=1, white) regions of vace_video_mask.

    Args:
        mask_loss_weight: The extra weight multiplier for masked (occluded) regions.
            Final per-pixel weight = 1.0 for unmasked regions, mask_loss_weight for masked regions.
    """
    # Extract vace_latent_mask before forwarding inputs to model_fn
    vace_latent_mask = inputs.pop("vace_latent_mask", None)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    if "first_frame_latents" in inputs:
        inputs["latents"][:, :, 0:1] = inputs["first_frame_latents"]
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    
    if "first_frame_latents" in inputs:
        noise_pred = noise_pred[:, :, 1:]
        training_target = training_target[:, :, 1:]
    
    # Compute per-element MSE (no reduction)
    mse = (noise_pred.float() - training_target.float()) ** 2

    # Build spatial weight map from vace_latent_mask
    if vace_latent_mask is not None:
        # vace_latent_mask shape: (1, 1, T', H', W'), values in [0, 1]
        # mask=1 means occluded (white region), should get higher weight
        # Align mask to mse shape: (B, C, T', H', W')
        mask = vace_latent_mask.float().to(mse.device)

        # Handle first_frame_latents case: if first frame was removed from pred/target
        if "first_frame_latents" in inputs and mask.shape[2] > mse.shape[2]:
            mask = mask[:, :, 1:]

        # Ensure spatial dimensions match (mask may differ slightly due to rounding)
        if mask.shape[2:] != mse.shape[2:]:
            mask = torch.nn.functional.interpolate(
                mask, size=mse.shape[2:], mode='nearest-exact'
            )

        # Weight: unmasked=1.0, masked=mask_loss_weight
        weight_map = 1.0 + mask * (mask_loss_weight - 1.0)
        # Broadcast weight_map (1,1,T,H,W) to mse (B,C,T,H,W)
        weighted_mse = mse * weight_map
        loss = weighted_mse.mean()
    else:
        # Fallback to uniform MSE if no mask provided
        loss = mse.mean()

    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


def FlowMatchSFTAudioVideoLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    # video
    noise = torch.randn_like(inputs["input_latents"])
    inputs["video_latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    # audio
    if inputs.get("audio_input_latents") is not None:
        audio_noise = torch.randn_like(inputs["audio_input_latents"])
        inputs["audio_latents"] = pipe.scheduler.add_noise(inputs["audio_input_latents"], audio_noise, timestep)
        training_target_audio = pipe.scheduler.training_target(inputs["audio_input_latents"], audio_noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred, noise_pred_audio = pipe.model_fn(**models, **inputs, timestep=timestep)

    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    if inputs.get("audio_input_latents") is not None:
        loss_audio = torch.nn.functional.mse_loss(noise_pred_audio.float(), training_target_audio.float())
        loss_audio = loss_audio * pipe.scheduler.training_weight(timestep)
        loss = loss + loss_audio
    return loss


def DirectDistillLoss(pipe: BasePipeline, **inputs):
    pipe.scheduler.set_timesteps(inputs["num_inference_steps"])
    pipe.scheduler.training = True
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep, progress_id=progress_id)
        inputs["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs)
    loss = torch.nn.functional.mse_loss(inputs["latents"].float(), inputs["input_latents"].float())
    return loss


def MotionAwareDPOLoss(pipe: BasePipeline, beta: float = 0.1,
                       quality_gold_mult: float = 1.0,
                       quality_silver_mult: float = 0.5,
                       motion_t_low: float = 0.4,
                       motion_t_high: float = 0.9,
                       mask_weight_scale: float = 3.0,
                       use_ref_policy: bool = False,
                       **inputs):
    """Motion-Aware Diffusion-DPO loss for VACE-injection.

    Required inputs (provided by dataset pre-processing):
        input_latents         : (B,C,T,H,W) winner target latents
        loser_input_latents   : (B,C,T,H,W) loser target latents
        latents               : Dummy, overwritten below
        <all other conditioning>: shared (same prompt, same vace_video, same refs)

    Optional:
        quality               : "gold" or "silver" (per-sample weighting)

    Key design vs. vanilla Diffusion-DPO:
      (A) Injection-aware masking: weight MSE by |input_latents - vace_video_latents|
          so DPO gradient focuses on the object region, not the unchanged BG.
      (B) Motion-biased timestep: sample t ∈ [0.4, 0.9] where motion structure
          is decided (not the noise-free detail range or pure-noise layout range).
      (C) Quality-graded weighting: gold pairs × 1.0, silver × 0.5.
      (D) Reference-policy via detach: same network, no_grad for reference fwd
          (saves 50% VRAM vs. separate frozen copy; OK for short DPO runs).
    """
    # ---- A) motion-biased timestep (shared between winner/loser branch)
    n_t = len(pipe.scheduler.timesteps)
    lo = int(motion_t_low * n_t)
    hi = max(int(motion_t_high * n_t), lo + 1)
    tid = torch.randint(lo, hi, (1,))
    timestep = pipe.scheduler.timesteps[tid].to(dtype=pipe.torch_dtype, device=pipe.device)

    win_latents_clean = inputs["input_latents"]
    los_latents_clean = inputs.pop("loser_input_latents")
    # ---- shared noise between the two branches (critical for DPO log-ratio)
    noise = torch.randn_like(win_latents_clean)

    win_noisy = pipe.scheduler.add_noise(win_latents_clean, noise, timestep)
    los_noisy = pipe.scheduler.add_noise(los_latents_clean, noise, timestep)
    win_target = pipe.scheduler.training_target(win_latents_clean, noise, timestep)
    los_target = pipe.scheduler.training_target(los_latents_clean, noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}

    # ---- forward winner branch (trainable)
    inputs_win = dict(inputs)
    inputs_win["input_latents"] = win_latents_clean
    inputs_win["latents"] = win_noisy
    win_pred = pipe.model_fn(**models, **inputs_win, timestep=timestep)

    # ---- forward loser branch (trainable, same weights)
    inputs_los = dict(inputs)
    inputs_los["input_latents"] = los_latents_clean
    inputs_los["latents"] = los_noisy
    los_pred = pipe.model_fn(**models, **inputs_los, timestep=timestep)

    # ---- reference policy via detach (no_grad forward with same weights)
    if use_ref_policy:
        with torch.no_grad():
            win_pred_ref = pipe.model_fn(**models, **inputs_win, timestep=timestep).detach()
            los_pred_ref = pipe.model_fn(**models, **inputs_los, timestep=timestep).detach()
    else:
        # Cheap baseline: treat each sample's target-matching prediction as "ref=0 advantage"
        # Equivalent to a simplified DPO variant (no ref subtraction), saves 50% VRAM.
        win_pred_ref = None
        los_pred_ref = None

    # ---- D) injection-aware mask from |win_latents - vace_latents|
    vace_lat = inputs.get("vace_video")
    if vace_lat is not None and isinstance(vace_lat, torch.Tensor) and vace_lat.shape == win_latents_clean.shape:
        diff = (win_latents_clean - vace_lat).abs().mean(dim=1, keepdim=True)  # (B,1,T,H,W)
        diff_flat = diff.view(diff.shape[0], -1)
        dmax = diff_flat.max(dim=-1, keepdim=True)[0] + 1e-6
        diff_norm = diff / dmax.view(diff.shape[0], 1, 1, 1, 1)
        mask = 1.0 + (mask_weight_scale - 1.0) * torch.clamp(diff_norm, 0, 1)
        mask = mask.detach()
    else:
        mask = torch.ones_like(win_latents_clean[:, :1])

    def _masked_mse(pred, tgt):
        mse = (pred.float() - tgt.float()) ** 2
        # mask shape (B,1,T,H,W) broadcasts across C
        return (mse * mask).mean()

    L_win = _masked_mse(win_pred, win_target)
    L_los = _masked_mse(los_pred, los_target)
    if use_ref_policy:
        L_win_ref = _masked_mse(win_pred_ref, win_target)
        L_los_ref = _masked_mse(los_pred_ref, los_target)
        advantage = (L_los - L_los_ref) - (L_win - L_win_ref)
    else:
        # Simplified DPO: advantage = L_los - L_win. Works well when ref is same as policy.
        advantage = L_los - L_win

    # ---- DPO: we want winner's loss relative to ref to be LOWER than loser's
    # loss = -log sigmoid(beta * advantage)
    dpo_loss = -torch.nn.functional.logsigmoid(beta * advantage)

    # ---- C) quality weighting
    q = inputs.get("quality", "gold")
    # dataloader may have wrapped scalar into list
    if isinstance(q, (list, tuple)):
        q = q[0] if len(q) > 0 else "gold"
    q = str(q).strip().lower()
    q_mult = quality_gold_mult if q == "gold" else quality_silver_mult
    dpo_loss = dpo_loss * q_mult

    dpo_loss = dpo_loss * pipe.scheduler.training_weight(timestep)
    return dpo_loss


def FlowGRPOLoss(pipe: BasePipeline,
                 advantage_clip: float = 2.0,
                 motion_t_low: float = 0.4,
                 motion_t_high: float = 0.9,
                 mask_weight_scale: float = 3.0,
                 **inputs):
    """Flow-GRPO advantage-weighted flow-matching loss for VACE-injection.

    Required inputs (from dataset):
        input_latents  : (B,C,T,H,W) rollout latents (encoded from generated mp4)
        advantage      : float advantage (group-normalized reward)
        <shared conditioning>: same prompt / vace_video / ref images used during rollout

    Design:
      (1) Sample motion-heavy timestep t ∈ [0.4, 0.9] (same as DPO).
      (2) x_t = (1-σ) x_0 + σ ε, target = ε - x_0.
      (3) Injection-aware mask from |input_latents - vace_latents|.
      (4) Loss = clip(A, -c, c) * masked_MSE(pred, target) * training_weight.
          - Positive advantage: descent encourages the policy to model this sample.
          - Negative advantage: ascent pushes policy away (careful with magnitude).
    """
    n_t = len(pipe.scheduler.timesteps)
    lo = int(motion_t_low * n_t)
    hi = max(int(motion_t_high * n_t), lo + 1)
    tid = torch.randint(lo, hi, (1,))
    timestep = pipe.scheduler.timesteps[tid].to(dtype=pipe.torch_dtype, device=pipe.device)

    x0 = inputs["input_latents"]
    noise = torch.randn_like(x0)
    inputs["latents"] = pipe.scheduler.add_noise(x0, noise, timestep)
    target = pipe.scheduler.training_target(x0, noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # injection-aware mask (shared pattern with DPO)
    vace_lat = inputs.get("vace_video")
    if vace_lat is not None and isinstance(vace_lat, torch.Tensor) and vace_lat.shape == x0.shape:
        diff = (x0 - vace_lat).abs().mean(dim=1, keepdim=True)
        diff_flat = diff.view(diff.shape[0], -1)
        dmax = diff_flat.max(dim=-1, keepdim=True)[0] + 1e-6
        diff_norm = diff / dmax.view(diff.shape[0], 1, 1, 1, 1)
        mask = 1.0 + (mask_weight_scale - 1.0) * torch.clamp(diff_norm, 0, 1)
        mask = mask.detach()
    else:
        mask = torch.ones_like(x0[:, :1])

    mse = (pred.float() - target.float()) ** 2
    mse = (mse * mask).mean()

    # advantage coefficient (detach - external signal, not a function of params)
    adv = inputs.get("advantage", 0.0)
    if isinstance(adv, (list, tuple)):
        adv = adv[0] if len(adv) > 0 else 0.0
    try:
        adv_f = float(adv)
    except Exception:
        adv_f = 0.0
    adv_f = max(-advantage_clip, min(advantage_clip, adv_f))

    # AW-FM: loss = adv * mse. Under backprop:
    #   adv > 0  → gradient descent ↓ MSE ↓, policy learns to generate this sample.
    #   adv < 0  → gradient descent ↑ MSE ↑, policy pushed away (small magnitude safer).
    loss = adv_f * mse * pipe.scheduler.training_weight(timestep)
    return loss


def DiffusionNFTLoss(pipe: BasePipeline,
                     nft_neg_mult: float = 1.0,
                     nft_branch_key: str = "branch",
                     motion_t_low: float = 0.4,
                     motion_t_high: float = 0.9,
                     mask_weight_scale: float = 3.0,
                     **inputs):
    """DiffusionNFT loss (Negative-aware Fine-Tuning, NVIDIA 2024).

    Rather than PPO ratios, NFT trains the policy to *mimic* positive rollouts and
    *anti-mimic* negative rollouts via a simple supervised FM objective with a
    signed reward weight. No log_prob / SDE rollout needed — any solver works.

    Required inputs (from orchestrator-generated CSV):
        input_latents : (B,C,T,H,W) rollout's clean latents (VAE-encoded generated mp4)
        branch        : "pos" or "neg" per sample
        reward        : scalar ∈ [0, 1] (optional weight; default 1.0)
        <conditioning>: same prompt / vace_video / ref images as rollout

    Design:
      - Motion-heavy timestep t ∈ [0.4, 0.9] (same as DPO / GRPO).
      - Shared FM target: training_target(x0, ε, t).
      - Injection-aware mask from |x0 - vace_latents|.
      - Positive branch: loss = r · ‖v_θ - target‖² · mask · w(t)
          → push toward this sample.
      - Negative branch: loss = −nft_neg_mult · (1-r) · ‖v_θ - target‖² · mask · w(t)
          → repel from this sample (careful magnitude via (1-r)).
    """
    n_t = len(pipe.scheduler.timesteps)
    lo = int(motion_t_low * n_t)
    hi = max(int(motion_t_high * n_t), lo + 1)
    tid = torch.randint(lo, hi, (1,))
    timestep = pipe.scheduler.timesteps[tid].to(dtype=pipe.torch_dtype, device=pipe.device)

    x0 = inputs["input_latents"]
    noise = torch.randn_like(x0)
    inputs["latents"] = pipe.scheduler.add_noise(x0, noise, timestep)
    target = pipe.scheduler.training_target(x0, noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # injection-aware mask
    vace_lat = inputs.get("vace_video")
    if vace_lat is not None and isinstance(vace_lat, torch.Tensor) and vace_lat.shape == x0.shape:
        diff = (x0 - vace_lat).abs().mean(dim=1, keepdim=True)
        diff_flat = diff.view(diff.shape[0], -1)
        dmax = diff_flat.max(dim=-1, keepdim=True)[0] + 1e-6
        diff_norm = diff / dmax.view(diff.shape[0], 1, 1, 1, 1)
        mask = 1.0 + (mask_weight_scale - 1.0) * torch.clamp(diff_norm, 0, 1)
        mask = mask.detach()
    else:
        mask = torch.ones_like(x0[:, :1])

    mse = (pred.float() - target.float()) ** 2
    mse = (mse * mask).mean()

    # branch ("pos" / "neg") + reward ∈ [0,1]
    branch = inputs.get(nft_branch_key, "pos")
    if isinstance(branch, (list, tuple)):
        branch = branch[0] if len(branch) > 0 else "pos"
    branch = str(branch).strip().lower()

    reward = inputs.get("reward", 1.0)
    if isinstance(reward, (list, tuple)):
        reward = reward[0] if len(reward) > 0 else 1.0
    try:
        r_f = float(reward)
    except Exception:
        r_f = 1.0
    r_f = max(0.0, min(1.0, r_f))

    if branch == "neg":
        # anti-mimic: (1-r) gives small magnitude for ambiguous samples, strong repel for clearly bad
        coeff = -nft_neg_mult * (1.0 - r_f)
    else:
        # mimic: high r → strong pull toward this sample
        coeff = r_f

    loss = coeff * mse * pipe.scheduler.training_weight(timestep)
    return loss


class TrajectoryImitationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.initialized = False
    
    def initialize(self, device):
        import lpips # TODO: remove it
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.initialized = True

    def fetch_trajectory(self, pipe: BasePipeline, timesteps_student, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        trajectory = [inputs_shared["latents"].clone()]

        pipe.scheduler.set_timesteps(num_inference_steps, target_timesteps=timesteps_student)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

            trajectory.append(inputs_shared["latents"].clone())
        return pipe.scheduler.timesteps, trajectory
    
    def align_trajectory(self, pipe: BasePipeline, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        loss = 0
        pipe.scheduler.set_timesteps(num_inference_steps, training=True)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            progress_id_teacher = torch.argmin((timesteps_teacher - timestep).abs())
            inputs_shared["latents"] = trajectory_teacher[progress_id_teacher]

            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )

            sigma = pipe.scheduler.sigmas[progress_id]
            sigma_ = 0 if progress_id + 1 >= len(pipe.scheduler.timesteps) else pipe.scheduler.sigmas[progress_id + 1]
            if progress_id + 1 >= len(pipe.scheduler.timesteps):
                latents_ = trajectory_teacher[-1]
            else:
                progress_id_teacher = torch.argmin((timesteps_teacher - pipe.scheduler.timesteps[progress_id + 1]).abs())
                latents_ = trajectory_teacher[progress_id_teacher]
            
            denom = sigma_ - sigma
            denom = torch.sign(denom) * torch.clamp(denom.abs(), min=1e-6)
            target = (latents_ - inputs_shared["latents"]) / denom
            loss = loss + torch.nn.functional.mse_loss(noise_pred.float(), target.float()) * pipe.scheduler.training_weight(timestep)
        return loss
    
    def compute_regularization(self, pipe: BasePipeline, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        inputs_shared["latents"] = trajectory_teacher[0]
        pipe.scheduler.set_timesteps(num_inference_steps)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

        image_pred = pipe.vae_decoder(inputs_shared["latents"])
        image_real = pipe.vae_decoder(trajectory_teacher[-1])
        loss = self.loss_fn(image_pred.float(), image_real.float())
        return loss

    def forward(self, pipe: BasePipeline, inputs_shared, inputs_posi, inputs_nega):
        if not self.initialized:
            self.initialize(pipe.device)
        with torch.no_grad():
            pipe.scheduler.set_timesteps(8)
            timesteps_teacher, trajectory_teacher = self.fetch_trajectory(inputs_shared["teacher"], pipe.scheduler.timesteps, inputs_shared, inputs_posi, inputs_nega, 50, 2)
            timesteps_teacher = timesteps_teacher.to(dtype=pipe.torch_dtype, device=pipe.device)
        loss_1 = self.align_trajectory(pipe, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss_2 = self.compute_regularization(pipe, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss = loss_1 + loss_2
        return loss


def StrictDiffusionNFTLoss(pipe: BasePipeline,
                           pipe_ref=None,
                           nft_neg_mult: float = 1.0,
                           nft_branch_key: str = "branch",
                           motion_t_low: float = 0.0,
                           motion_t_high: float = 1.0,
                           mask_weight_scale: float = 3.0,
                           nft_beta_interp: float = 0.1,
                           nft_adv_clip_max: float = 5.0,
                           **inputs):
    """Strict DiffusionNFT loss — official x0-space adaptive-weighted formulation.

    Implementation faithfully mirrors NVIDIA's reference repo
    `DiffusionNFT/scripts/train_nft_sd3.py:872-960`. Compared with the simpler
    v-space anchored loss (`v*_neg = 2 v_old - v*`), the official formulation:

      1) Operates in the **x_0 space** (not v space). Predictions are converted
         via the rectified-flow inversion `x0_pred = xt - sigma * v`.
      2) **Both** positive and negative branches use `v_old`. Specifically:
            v_pos = beta * v_theta + (1 - beta) * v_old
            v_neg = (1 + beta) * v_old - beta * v_theta
         giving:
            x0_pred_pos = xt - sigma * v_pos
            x0_pred_neg = xt - sigma * v_neg
      3) Per-sample **adaptive weighting**:
            w_pos = mean|x0_pred_pos - x_0|.clip(1e-5).detach()
            w_neg = mean|x0_pred_neg - x_0|.clip(1e-5).detach()
            L_pos = ((x0_pred_pos - x_0)^2 / w_pos).mean(spatial)
            L_neg = ((x0_pred_neg - x_0)^2 / w_neg).mean(spatial)
      4) Reward map: `r = clamp((adv / adv_clip_max)/2 + 0.5, 0, 1) in [0,1]`.
         Each sample contributes BOTH branches simultaneously (no hard
         pos/neg split):
            policy_loss = (r * L_pos / beta + (1-r) * L_neg / beta) * adv_clip_max
      5) `pipe_ref` here serves as `theta_old` (paper's frozen-during-iter
         policy). The bash driver EMA-updates pipe_ref's ckpt between outer
         iters: theta_old <- decay*theta_old + (1-decay)*theta_new.

    Differences from official (documented):
      - We omit the KL-to-base-pretrained term (beta_kl * ||v_theta - v_base||^2).
        VACE is full-param trained, so we cannot use the LoRA-disable trick to
        reach base. Adding a 3rd model copy at 14B is borderline OOM. The KL
        weight (0.0001) is small relative to policy_loss anyway.
      - We retain the injection-region mask M (our task-specific prior). The
        official formula uses M=1 uniformly.

    Required inputs (CSV row, plumbed by train.py dataloader):
        input_latents : (B,C,T,H,W) rollout's clean latents
        advantage     : float, raw advantage (NOT pre-normalized r in [0,1])
        <conditioning>: same prompt / vace_video / inject_reference_image
                        used to produce the rollout.
    """
    assert pipe_ref is not None, "StrictDiffusionNFTLoss requires pipe_ref."

    # Sample timestep uniformly over the inference grid (matches official:
    # they iterate over all sampling timesteps; we randomly pick one per step).
    n_t = len(pipe.scheduler.timesteps)
    lo = int(motion_t_low * n_t)
    hi = max(int(motion_t_high * n_t), lo + 1)
    tid = torch.randint(lo, hi, (1,))
    timestep = pipe.scheduler.timesteps[tid].to(dtype=pipe.torch_dtype, device=pipe.device)

    # Resolve sigma for the chosen timestep (rectified-flow noise level).
    sched = pipe.scheduler
    timestep_id = torch.argmin((sched.timesteps - timestep.cpu()).abs())
    sigma = sched.sigmas[timestep_id].to(device=pipe.device, dtype=torch.float32)

    x0 = inputs["input_latents"]
    noise = torch.randn_like(x0)
    inputs["latents"] = sched.add_noise(x0, noise, timestep)
    xt = inputs["latents"]

    # forward #1: trainable policy (theta) — uses pipe.dit's "default" LoRA
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    v_theta = pipe.model_fn(**models, **inputs, timestep=timestep)

    # forward #2: theta_old (EMA-tracked frozen reference). Under shared-backbone
    # mode (the only supported mode now), pipe_ref aliases pipe's dit/vae/t5
    # but owns its own frozen vace. We switch the SHARED dit's active PEFT
    # adapter from "default" (policy) to "ref" (frozen reference LoRA) for
    # this forward, then restore. The forward is in no_grad so the adapter
    # switch incurs zero gradient bookkeeping cost.
    def _switch_lora_adapter(model, adapter_name):
        """Set active PEFT adapter on every LoraLayer in `model`. Idempotent;
        no-op when the model has no LoRA. Works on the unwrapped nn.Module
        regardless of DDP/DeepSpeed wrapper layers (we recurse via .modules())."""
        # Unwrap one level if DDP/DeepSpeed-wrapped
        m = model
        while hasattr(m, "module") and not hasattr(m, "set_adapter"):
            m = m.module
        if hasattr(m, "set_adapter"):
            try:
                m.set_adapter(adapter_name)
                return True
            except Exception:
                pass
        # Fallback: walk every submodule and call set_adapter on LoraLayer-like
        switched = False
        for sub in m.modules():
            if hasattr(sub, "set_adapter") and hasattr(sub, "active_adapter"):
                try:
                    sub.set_adapter(adapter_name)
                    switched = True
                except Exception:
                    pass
        return switched

    with torch.no_grad():
        ref_adapter_active = _switch_lora_adapter(pipe.dit, "ref")
        try:
            ref_models = {name: getattr(pipe_ref, name) for name in pipe_ref.in_iteration_models}
            v_old = pipe_ref.model_fn(**ref_models, **inputs, timestep=timestep).detach()
        finally:
            if ref_adapter_active:
                _switch_lora_adapter(pipe.dit, "default")

    beta = float(nft_beta_interp)
    adv_clip_max = float(nft_adv_clip_max)

    # Build positive / negative velocity predictions (official formulas)
    v_pos = beta * v_theta + (1.0 - beta) * v_old
    v_neg = (1.0 + beta) * v_old - beta * v_theta

    # Convert to x_0 space via rectified-flow inversion: x_0 = xt - sigma * v.
    sigma_b = sigma.view(*([1] * x0.dim()))
    x0_pred_pos = xt.float() - sigma_b * v_pos.float()
    x0_pred_neg = xt.float() - sigma_b * v_neg.float()

    # Per-sample adaptive weighting (detached, official's "weight_factor")
    spatial_dims = tuple(range(1, x0.dim()))
    with torch.no_grad():
        w_pos = (x0_pred_pos - x0.float()).abs().mean(
            dim=spatial_dims, keepdim=True).clamp(min=1e-5)
        w_neg = (x0_pred_neg - x0.float()).abs().mean(
            dim=spatial_dims, keepdim=True).clamp(min=1e-5)

    # Injection-aware mask (our task prior; M=1 in official).
    vace_lat = inputs.get("vace_video")
    if vace_lat is not None and isinstance(vace_lat, torch.Tensor) and vace_lat.shape == x0.shape:
        diff = (x0 - vace_lat).abs().mean(dim=1, keepdim=True)
        diff_flat = diff.view(diff.shape[0], -1)
        dmax = diff_flat.max(dim=-1, keepdim=True)[0] + 1e-6
        diff_norm = diff / dmax.view(diff.shape[0], 1, 1, 1, 1)
        mask = 1.0 + (mask_weight_scale - 1.0) * torch.clamp(diff_norm, 0, 1)
        mask = mask.detach().float()
    else:
        mask = torch.ones_like(x0[:, :1]).float()

    # Per-sample x_0-space MSE with adaptive weighting and injection mask.
    L_pos = (((x0_pred_pos - x0.float()) ** 2) * mask / w_pos).mean(dim=spatial_dims)
    L_neg = (((x0_pred_neg - x0.float()) ** 2) * mask / w_neg).mean(dim=spatial_dims)

    # Map raw advantage -> r in [0,1] via clamp + linear (official).
    advantage = inputs.get("advantage", 0.0)
    if isinstance(advantage, (list, tuple)):
        advantage = advantage[0] if len(advantage) > 0 else 0.0
    if isinstance(advantage, torch.Tensor):
        adv_t = advantage.float().to(L_pos.device).view(-1)
    else:
        adv_t = torch.tensor([float(advantage)], device=L_pos.device, dtype=torch.float32)
    if adv_t.numel() < L_pos.shape[0]:
        adv_t = adv_t.expand(L_pos.shape[0])
    adv_clipped = torch.clamp(adv_t, -adv_clip_max, adv_clip_max)
    r = torch.clamp(adv_clipped / adv_clip_max / 2.0 + 0.5, 0.0, 1.0)

    # Combine: every sample contributes both branches (no hard split).
    # nft_neg_mult kept as a knob to up-weight the negative branch if desired.
    policy_loss_per = (
        r * L_pos / beta
        + (1.0 - r) * float(nft_neg_mult) * L_neg / beta
    ) * adv_clip_max
    loss = policy_loss_per.mean() * sched.training_weight(timestep)
    return loss

