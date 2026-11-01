"""DMD2 (FM) training runner with TTUR + GAN, mirroring SenseFlow's
``trainer_flux_senseflow.py:train()`` (lines 775-967).

Three optimizers per iteration:
  - opt_g       : student G (vace), updates every GD steps   (GD=5)
  - opt_guidance: μ_fake (vace), updates every step
  - opt_d       : pixel/latent discriminator, updates every step

50% of iterations use backward-simulation (rollout the student); the other
50% use the real dataset's clean latent and just add noise. This matches
SenseFlow line 797 (``self.backward_simulation = torch.rand(1).item() > 0.5``).
"""
from __future__ import annotations

import math
import os
import torch
from tqdm import tqdm
from accelerate import Accelerator
from torch.utils.data import DataLoader

from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from .runner import initialize_deepspeed_gradient_checkpointing
from .dmd2 import (
    compute_distribution_matching_loss,
    compute_loss_fake,
    prepare_denoising_data,
    PixelDiscriminator,
    GANLoss,
    ida_step,
)


def _make_warmup_constant_lr(warmup_steps: int, lr_min: float, lr_max: float):
    """Lambda matching SenseFlow's ``LambdaWarmUpConstantScheduler``."""
    span = lr_max - lr_min
    def fn(step):
        if step < warmup_steps:
            return (lr_min + span * (step / max(warmup_steps, 1))) / lr_max
        return 1.0
    return fn


def launch_dmd2_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    args=None,
):
    g_lr   = getattr(args, "dmd2_g_lr",     1e-5)
    d_lr   = getattr(args, "dmd2_d_lr",     1e-5)
    guidance_lr = getattr(args, "dmd2_guidance_lr", 1e-5)
    lr_min = getattr(args, "dmd2_lr_min",   5e-6)
    warmup = getattr(args, "dmd2_warmup_steps", 500)
    weight_decay = 0.0
    num_workers = args.dataset_num_workers
    save_steps = args.save_steps
    num_epochs = args.num_epochs

    GD = getattr(args, "dmd2_dfake_gen_ratio", 5)
    backward_sim_prob = getattr(args, "dmd2_backward_sim_prob", 0.5)
    cfg_low  = getattr(args, "dmd2_cfg_low",  1.0)
    cfg_high = getattr(args, "dmd2_cfg_high", 8.0)
    gan_weight = getattr(args, "dmd2_gan_weight", 2.0)
    grad_clip  = getattr(args, "dmd2_max_grad_norm", 1.0)
    num_denoising_step = getattr(args, "dmd2_num_steps", 4)
    log_interval = 10
    use_ida    = bool(getattr(args, "dmd2_use_ida", False))
    ida_w      = float(getattr(args, "dmd2_ida_w", 0.97))
    use_isg    = bool(getattr(args, "dmd2_use_isg", False))
    isg_weight = float(getattr(args, "dmd2_isg_weight", 1.0))

    # Wire validation knobs (so initial / periodic eval on the few-step student
    # uses the matching inference recipe).
    if getattr(args, "validate_steps", None) is not None:
        model_logger.validate_steps = args.validate_steps
        model_logger.validate_seed = getattr(args, "validate_seed", 42)
        model_logger.validate_num_inference_steps = getattr(
            args, "validate_num_inference_steps", num_denoising_step
        )
        model_logger.validate_metadata_path = (
            getattr(args, "validate_metadata_path", None)
            or getattr(args, "dataset_metadata_path", None)
        )
        model_logger.validate_dataset_base_path = (
            getattr(args, "validate_dataset_base_path", None)
            or getattr(args, "dataset_base_path", None)
        )
        model_logger.validate_model_id_with_origin_paths = getattr(
            args, "model_id_with_origin_paths", None
        )
        model_logger.validate_tokenizer_path = getattr(args, "tokenizer_path", None)
        model_logger.validate_height = getattr(args, "height", 480)
        model_logger.validate_width = getattr(args, "width", 832)
        model_logger.validate_num_frames = (
            getattr(args, "validate_num_frames", None)
            or getattr(args, "num_frames", 25)
        )
    model_logger.pretrained_checkpoint = getattr(args, "pretrained_checkpoint", None)
    model_logger.pretrained_checkpoint_target = getattr(args, "pretrained_checkpoint_target", None)

    # ------------------ Single optimizer with 3 param groups ------------------
    # DeepSpeed ZeRO-2 wraps a single optimizer and assumes ONE backward() per
    # iter to populate its grad buckets. Calling backward() three times (one
    # per loss) corrupts the bucket index → "IndexError: list index out of
    # range" inside reduce_ipg_grads. So we use one combined optimizer with
    # per-group LRs and a SINGLE backward over the summed loss.
    g_params = [p for p in model.pipe.vace.parameters() if p.requires_grad]
    fake_params = [p for p in model.pipe_fake.vace.parameters() if p.requires_grad]
    d_params = list(model.dmd2_discriminator.parameters()) if model.dmd2_discriminator is not None else []

    if accelerator.is_main_process:
        n_g = sum(p.numel() for p in g_params)
        n_f = sum(p.numel() for p in fake_params)
        n_d = sum(p.numel() for p in d_params)
        print(f"[DMD2] G params       : {n_g:,} ({n_g/1e6:.1f}M)")
        print(f"[DMD2] μ_fake params  : {n_f:,} ({n_f/1e6:.1f}M)")
        print(f"[DMD2] Discrim params : {n_d:,} ({n_d/1e6:.1f}M)")

    # Same betas as SenseFlow (0.9, 0.999) — single AdamW with three groups.
    # We keep group indices stable so the LR schedule lambda can address them
    # by ``group_idx``: 0=G, 1=μ_fake, 2=D.
    param_groups = [
        {"params": g_params,    "lr": g_lr,        "name": "g"},
        {"params": fake_params, "lr": guidance_lr, "name": "guidance"},
    ]
    if d_params:
        param_groups.append({"params": d_params, "lr": d_lr, "name": "d"})
    opt_combined = torch.optim.AdamW(
        param_groups, weight_decay=weight_decay, betas=(0.9, 0.999), eps=1e-8,
    )

    # Per-group warmup-then-constant lambda. Returned multiplier is relative
    # to the group's base LR (set in the param group above).
    g_lambda = _make_warmup_constant_lr(warmup, lr_min, g_lr)
    f_lambda = _make_warmup_constant_lr(warmup, lr_min, guidance_lr)
    d_lambda = _make_warmup_constant_lr(warmup, lr_min, d_lr) if d_params else None
    lr_lambdas = [g_lambda, f_lambda] + ([d_lambda] if d_lambda else [])
    sched_combined = torch.optim.lr_scheduler.LambdaLR(opt_combined, lr_lambdas)

    # ------------------ DataLoader ------------------
    dataloader = DataLoader(
        dataset, shuffle=True, drop_last=False,
        collate_fn=lambda x: x[0], num_workers=num_workers,
    )
    model.to(device=accelerator.device)
    # Single optimizer + scheduler — DeepSpeed ZeRO-2 only supports one of
    # each. accelerator.prepare returns them in the same order.
    model, opt_combined, dataloader, sched_combined = accelerator.prepare(
        model, opt_combined, dataloader, sched_combined
    )
    initialize_deepspeed_gradient_checkpointing(accelerator)

    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * num_epochs
    if accelerator.is_main_process:
        print(f"\n{'='*60}")
        print(f"  DMD2 (FM) distillation started")
        print(f"  World size       : {accelerator.num_processes}")
        print(f"  Epochs            : {num_epochs}")
        print(f"  Steps/epoch       : {steps_per_epoch}")
        print(f"  Total steps       : {total_steps}")
        print(f"  GD (TTUR)         : {GD}")
        print(f"  G LR  / μ_fake LR / D LR : {g_lr} / {guidance_lr} / {d_lr}")
        print(f"  Warmup / lr_min   : {warmup} / {lr_min}")
        print(f"  CFG range         : [{cfg_low}, {cfg_high}]")
        print(f"  GAN weight        : {gan_weight}")
        print(f"  Backward sim prob : {backward_sim_prob}")
        print(f"  Grad clip         : {grad_clip}")
        print(f"{'='*60}\n")

    global_step = 0
    g_updates = 0
    running = {"loss_dm": 0.0, "loss_fake": 0.0, "l_g_gan": 0.0,
               "l_d_real": 0.0, "l_d_fake": 0.0}

    # Initial validation (reuse the same dance the SFT runner uses).
    if model_logger.validate_steps is not None:
        if accelerator.is_main_process:
            print(f">>> DMD2 Validation: every {model_logger.validate_steps} steps "
                  f"@ {model_logger.validate_num_inference_steps} inference steps")
            print(f">>> Running initial validation (step 0) ...")
        model_logger.save_model(accelerator, model, "step-0.safetensors")
        model_logger._offload_training_to_cpu(accelerator, model)
        accelerator.wait_for_everyone()
        # ALL ranks: shutdown ZeRO-3 monkey-patch BEFORE rank 0 builds the
        # validation pipe. Required for sane validation speed; see
        # ModelLogger._zero3_shutdown_all_ranks docstring for why.
        _zero_restore_handle = model_logger._zero3_shutdown_all_ranks()
        if accelerator.is_main_process:
            ckpt_path = os.path.join(model_logger.output_path, "step-0.safetensors")
            try:
                model_logger.run_validation(ckpt_path=ckpt_path, global_step=0)
            except Exception as e:
                print(f"  [Validation] WARN: initial validation failed: {e}")
                import traceback; traceback.print_exc()
                import gc; gc.collect(); torch.cuda.empty_cache()
        accelerator.wait_for_everyone()
        # ALL ranks restore ZeRO-3 monkey-patch BEFORE the training model
        # reloads, so partitioning resumes correctly.
        model_logger._zero3_restore_all_ranks(_zero_restore_handle)
        model_logger._reload_training_to_gpu(accelerator, model)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            print(">>> Initial validation done.\n")

    # ------------------ Training loop ------------------
    for epoch_id in range(num_epochs):
        accelerator.wait_for_everyone()
        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch_id)
        elif hasattr(dataloader, "batch_sampler") and hasattr(getattr(dataloader.batch_sampler, "sampler", None), "set_epoch"):
            dataloader.batch_sampler.sampler.set_epoch(epoch_id)

        progress_bar = tqdm(
            dataloader, desc=f"Epoch {epoch_id+1}/{num_epochs}",
            disable=not accelerator.is_main_process, dynamic_ncols=True,
        )

        for data in progress_bar:
            with accelerator.accumulate(model):
                # -------- Tell the model what to do this iteration --------
                update_g = (global_step % GD == 0)
                # ---- Post-validation OOM guard --------------------------
                # The iter immediately after a validation step (i.e. the iter
                # whose `global_step` is a multiple of `validate_steps`) is the
                # one most prone to OOM: validation just returned the training
                # model from CPU, leaving the allocator with ~5-10 GB of
                # fragmented cached blocks; if THIS iter then rolls a
                # backward_sim=True (4-step student rollout, ~+12 GB peak),
                # peak memory blows past 80 GB and ranks crash with
                # CUDA_OOM. We can't shrink the fragments, but we can ensure
                # the post-validation iter is always the cheap forward path
                # (clean latent + single noise step, ~-12 GB cheaper).
                # All other iters keep the full DMD2 paper recipe (prob=0.5).
                post_val = (
                    getattr(args, "validate_steps", None) is not None
                    and global_step > 0
                    and global_step % args.validate_steps == 0
                )
                if post_val:
                    backward_sim = False
                else:
                    backward_sim = (torch.rand(1).item() < backward_sim_prob)
                # Pass via closure into model.forward via a dict
                model._dmd2_iter_flags = {
                    "update_g": update_g,
                    "backward_sim": backward_sim,
                    "cfg_low": cfg_low,
                    "cfg_high": cfg_high,
                    "num_denoising_step": num_denoising_step,
                    "gan_weight": gan_weight,
                    "use_isg": use_isg,
                    "isg_weight": isg_weight,
                }
                # Also set on the unwrapped module so the inner forward() —
                # which is what reads `self._dmd2_iter_flags` — actually sees
                # the per-iter values rather than its hard-coded defaults.
                _inner = accelerator.unwrap_model(model)
                _inner._dmd2_iter_flags = model._dmd2_iter_flags
                # Returns: dict of named losses + tensors needed by D update
                losses = model(data) if not dataset.load_from_cache else model({}, inputs=data)
                if not isinstance(losses, dict):
                    raise RuntimeError(
                        f"DMD2 runner expects model.forward to return dict; got {type(losses)}"
                    )

                loss_dm   = losses["loss_dm"]              # 0 if not update_g
                loss_fake = losses["loss_fake"]
                l_g_gan   = losses["l_g_gan"]              # 0 if no D
                l_d_real  = losses["l_d_real"]
                l_d_fake  = losses["l_d_fake"]
                timew     = losses["timew"]                # (B,) (1-σ)^2
                loss_isg  = losses.get("loss_isg")         # may be None / 0

                # ---- Combined-optimizer step (DeepSpeed-friendly) -------------
                # All three losses are summed into ONE scalar so DeepSpeed's
                # ZeRO-2 grad bucket plumbing sees exactly one backward(). The
                # per-network LR schedules already live in opt_combined's
                # param groups (g/guidance/d).
                #
                # The sum is set up so that:
                #   * Generator: only contributes when update_g (TTUR GD=5)
                #   * μ_fake critic: every iter via loss_fake
                #   * Discriminator: every iter via timew*(l_d_real + l_d_fake)
                # `accelerator.backward` does the right thing even when some
                # branches don't carry grad — DeepSpeed just gets zeros.
                opt_combined.zero_grad(set_to_none=True)

                if update_g and g_params:
                    gen_loss = loss_dm + (timew * l_g_gan).mean() * gan_weight
                    if loss_isg is not None and use_isg:
                        gen_loss = gen_loss + isg_weight * loss_isg
                else:
                    # G's params should not get grads this iter; multiplying
                    # everything by 0 keeps the autograd graph valid but
                    # contributes nothing to the gradient buckets.
                    gen_loss = (loss_dm + (timew * l_g_gan).mean() * gan_weight) * 0.0

                d_loss = torch.zeros((), device=loss_fake.device, dtype=loss_fake.dtype)
                if d_params:
                    d_loss = (timew * l_d_real).mean() + (timew * l_d_fake).mean()

                total_loss = gen_loss + loss_fake + d_loss
                accelerator.backward(total_loss)

                # Per-group grad clipping (we still want G/μ_fake/D each clipped
                # to the same SenseFlow-style 1.0 norm).
                accelerator.clip_grad_norm_(g_params,    grad_clip)
                accelerator.clip_grad_norm_(fake_params, grad_clip)
                if d_params:
                    accelerator.clip_grad_norm_(d_params, grad_clip)

                opt_combined.step()
                sched_combined.step()
                if update_g and g_params:
                    g_updates += 1

                    # ---- IDA EMA: G -> μ_fake (matches SenseFlow line 939-945) ----
                    # Runs AFTER the optimizer step so we EMA from the freshly
                    # updated G into μ_fake. The EMA itself is no_grad and
                    # doesn't interfere with DeepSpeed's bucket book-keeping.
                    if use_ida and ida_w < 1.0:
                        m_unwrapped = accelerator.unwrap_model(model)
                        if hasattr(m_unwrapped, "pipe") and hasattr(m_unwrapped, "pipe_fake") \
                                and getattr(m_unwrapped, "pipe_fake", None) is not None:
                            ida_step(
                                m_unwrapped.pipe.vace,
                                m_unwrapped.pipe_fake.vace,
                                ida_w=ida_w,
                            )

            # ----------------------------------------------------------
            # IMPORTANT: validation must NOT live inside the
            # `accelerator.accumulate(model)` block above. ZeRO-3 maintains
            # per-step parameter fetch/release state inside that context;
            # leaving it open while only rank-0 runs a 30-second inference
            # (other ranks parked at wait_for_everyone) corrupts the next
            # forward's parameter gather and triggers an ALLREDUCE timeout
            # ~10 minutes later. Running on_step_end OUTSIDE the accumulate
            # block (i.e. after the optimizer step has fully closed) lets
            # ZeRO-3 release everything cleanly before validation, and the
            # subsequent reload starts a fresh fetch cycle.
            #
            # hybrid/inject_v2 (which use ZeRO-2) tolerated this layout
            # because ZeRO-2 doesn't partition parameters, only grads and
            # optimizer state. With ZeRO-3 it MUST be hoisted out.
            model_logger.on_step_end(accelerator, model, save_steps, loss=loss_fake)

            global_step += 1

            # ---- Bookkeeping / progress bar ----
            for k, v in [
                ("loss_dm", loss_dm), ("loss_fake", loss_fake),
                ("l_g_gan", l_g_gan), ("l_d_real", l_d_real),
                ("l_d_fake", l_d_fake),
            ]:
                running[k] += float(v.item()) if hasattr(v, "item") else float(v)

            if accelerator.is_main_process:
                progress_bar.set_postfix({
                    "dm":   f"{loss_dm.item():.3f}" if update_g else "-",
                    "fake": f"{loss_fake.item():.3f}",
                    "gan":  f"{l_d_fake.item():.3f}/{l_d_real.item():.3f}",
                    "g_upd": g_updates, "step": f"{global_step}/{total_steps}",
                })
                if global_step % log_interval == 0:
                    avg = {k: v / log_interval for k, v in running.items()}
                    tqdm.write(
                        f"[Epoch {epoch_id+1}] step {global_step}/{total_steps} | "
                        f"dm={avg['loss_dm']:.4f}  fake={avg['loss_fake']:.4f}  "
                        f"l_g_gan={avg['l_g_gan']:.4f}  "
                        f"l_d_real={avg['l_d_real']:.4f}  l_d_fake={avg['l_d_fake']:.4f} | "
                        f"g_updates={g_updates}"
                    )
                    running = {k: 0.0 for k in running}

        accelerator.wait_for_everyone()
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)
