import os, csv, random, torch, gc, numpy as np
from PIL import Image
from accelerate import Accelerator
from diffsynth.utils.data import crop_and_resize


class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x, trainable_models=None,
                 dmd2_save_aux: bool = True):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        # trainable_models: comma-separated model names, e.g. "vace,masked_shortcut"
        self.trainable_models = trainable_models
        self.num_steps = 0
        # validation config (set by runner before training)
        self.validate_steps = None
        self.validate_seed = 42
        self.validate_num_inference_steps = 50
        self.validate_sigma_shift = None
        self.validate_metadata_path = None
        self.validate_dataset_base_path = None
        self.validate_model_id_with_origin_paths = None
        self.validate_tokenizer_path = None
        self.validate_height = 480
        self.validate_width = 832
        self.validate_num_frames = 25
        # pretrained checkpoint info: used by validation to load frozen but finetuned
        # models (e.g. finetuned VACE when only training masked_shortcut)
        self.pretrained_checkpoint = None
        self.pretrained_checkpoint_target = None
        # ---- DMD2 aux-state save toggle ---------------------------------
        # When True (default for task=dmd2), each save_model() call also
        # writes a sibling file `step-<N>_dmd2aux.safetensors` containing the
        # μ_fake critic + Discriminator state. This lets a later run resume
        # the FULL adversarial dynamics (G + μ_fake + D) instead of having
        # to rebuild μ_fake/D from init_ckpt + random — which causes a
        # 100-200 step "re-alignment" period where loss_dm spikes and G can
        # temporarily regress.
        # The main checkpoint (G's vace) is unchanged so that downstream
        # inference scripts that load only G keep working.
        self.dmd2_save_aux = dmd2_save_aux

        # ---- Validation pipeline cache ----------------------------------
        # Building the validation pipeline is expensive: it re-reads ~30 GB
        # of weights from shared storage every time
        # (DiT 7-shard ~14B + VAE + T5). Under ZeRO-3 the cost is identical
        # to ZeRO-2 (the validation pipe is freshly built independent of
        # training partitions), but the absolute time is 3-5 minutes per
        # validation. We cache the built pipe on CPU between validations
        # and only re-load the trainable weights (~6 GB VACE) and the
        # frozen-but-finetuned pretrained weights (loaded once and kept).
        # CPU-RAM cost: ~30 GB constant residency.
        self._validation_pipe_cache = None
        self._validation_pretrained_loaded = False


    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        self.num_steps += 1
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        # validation: save + infer every validate_steps
        if self.validate_steps is not None and self.num_steps % self.validate_steps == 0:
            ckpt_name = f"step-{self.num_steps}.safetensors"
            ckpt_path = os.path.join(self.output_path, ckpt_name)
            # save checkpoint first (if not already saved by save_steps)
            if not (save_steps is not None and self.num_steps % save_steps == 0):
                self.save_model(accelerator, model, ckpt_name)
            # ---- ALL ranks offload training model to CPU ----
            self._offload_training_to_cpu(accelerator, model)
            accelerator.wait_for_everyone()
            # ---- ALL ranks: shutdown ZeRO-3 monkey-patch BEFORE rank 0 builds
            # the validation pipe. If only rank 0 calls shutdown, ranks 1-N
            # still respond to per-module broadcast collectives and the build
            # crawls (or hangs at NCCL ALLREDUCE). All ranks must shutdown
            # together so the validation pipe build is purely local on rank 0.
            _zero_restore_handle = self._zero3_shutdown_all_ranks()
            # ---- Only main process runs inference ----
            if accelerator.is_main_process:
                try:
                    self.run_validation(ckpt_path, self.num_steps)
                except Exception as e:
                    # Catch all errors during validation to prevent crashing
                    # other ranks that are waiting at the barrier below.
                    print(f"  [Validation] ERROR during validation at step {self.num_steps}: {e}")
                    import traceback
                    traceback.print_exc()
                    # Force cleanup GPU memory even on error
                    gc.collect()
                    torch.cuda.empty_cache()
            # ---- ALL ranks reload training model back to GPU ----
            accelerator.wait_for_everyone()
            # Restore ZeRO-3 monkey-patch on ALL ranks BEFORE reload, so the
            # training model goes back into a properly partitioned state.
            self._zero3_restore_all_ranks(_zero_restore_handle)
            self._reload_training_to_gpu(accelerator, model)
            accelerator.wait_for_everyone()


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        self.save_model(accelerator, model, f"epoch-{epoch_id}.safetensors")


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        state_dict = accelerator.get_state_dict(model)
        if accelerator.is_main_process:
            # Export only trainable parameters (no prefix removal yet)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=None)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)

            # Check if we need to split-save for multiple trainable models
            model_names = [n.strip() for n in self.trainable_models.split(",")] if self.trainable_models else []
            if len(model_names) > 1:
                # Multi-model: split by prefix "pipe.<model>." and save separately
                base_name, ext = os.path.splitext(file_name)
                for model_name in model_names:
                    prefix = f"pipe.{model_name}."
                    sub_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
                    if len(sub_dict) == 0:
                        print(f"  [Save] Warning: no keys with prefix '{prefix}', skipping {model_name}.")
                        continue
                    sub_path = os.path.join(self.output_path, f"{base_name}_{model_name}{ext}")
                    accelerator.save(sub_dict, sub_path, safe_serialization=True)
                    print(f"  [Save] Saved {len(sub_dict)} keys -> {sub_path}")
            else:
                # Single model: apply remove_prefix as before
                if self.remove_prefix_in_ckpt:
                    state_dict = {k[len(self.remove_prefix_in_ckpt):] if k.startswith(self.remove_prefix_in_ckpt) else k: v
                                  for k, v in state_dict.items()}
                path = os.path.join(self.output_path, file_name)
                accelerator.save(state_dict, path, safe_serialization=True)

        # ---- DMD2 aux save (μ_fake critic + Discriminator) -------------
        # Saves a sibling file `<base>_dmd2aux.safetensors` so a future run
        # can resume the full G+μ_fake+D dynamics. We save unconditionally
        # if the unwrapped model exposes the dmd2 submodules (regardless of
        # whether ZeRO-3's get_state_dict captured them above), because
        # ``accelerator.get_state_dict`` has historically dropped non-DiT
        # children under ZeRO-3 — leading to "G saved but D lost".
        # Bypassing accelerator.get_state_dict and reading the unwrapped
        # module's parameters directly is the most reliable path.
        if self.dmd2_save_aux:
            self._save_dmd2_aux(accelerator, model, file_name)


    def _save_dmd2_aux(self, accelerator: Accelerator, model: torch.nn.Module, file_name: str):
        """Save μ_fake critic + Discriminator state to a sibling file.

        Filename: `<base>_dmd2aux.safetensors` next to the main ckpt.
        Format:
            mu_fake.<vace_param_name>      ← from model.pipe_fake.vace
            discriminator.<param_name>     ← from model.dmd2_discriminator
        Resume side reads these prefixes back into the corresponding
        submodules (see train.py's resume_from_checkpoint path).
        """
        try:
            unwrapped = accelerator.unwrap_model(model)
        except Exception as e:
            if accelerator.is_main_process:
                print(f"  [DMD2-aux] WARN: unwrap_model failed ({e}); skipping aux save.")
            return

        has_fake = (
            hasattr(unwrapped, "pipe_fake")
            and getattr(unwrapped, "pipe_fake", None) is not None
            and getattr(unwrapped.pipe_fake, "vace", None) is not None
        )
        has_disc = (
            getattr(unwrapped, "dmd2_discriminator", None) is not None
        )
        if not (has_fake or has_disc):
            return  # task != dmd2 → nothing to save

        # Under ZeRO-3 the parameters are partitioned. The standard way to
        # gather them on rank-0 is via deepspeed's GatheredParameters. If
        # deepspeed isn't loaded (single-node test), the parameters live on
        # every rank already, so a plain .data.detach().cpu() is correct.
        try:
            from deepspeed.runtime.zero.partition_parameters import GatheredParameters  # noqa: F401
            zero3 = True
        except Exception:
            zero3 = False

        aux_dict = {}

        def _gather_params(module, prefix):
            params = list(module.named_parameters())
            if zero3:
                from deepspeed.runtime.zero.partition_parameters import GatheredParameters
                # Gather *all* params at once on rank-0; modifies=False so
                # nothing is written back, and we read .data after the ctx
                with GatheredParameters([p for _, p in params], modifier_rank=0):
                    if accelerator.is_main_process:
                        for n, p in params:
                            aux_dict[f"{prefix}.{n}"] = p.data.detach().cpu().clone()
            else:
                if accelerator.is_main_process:
                    for n, p in params:
                        aux_dict[f"{prefix}.{n}"] = p.data.detach().cpu().clone()

        if has_fake:
            _gather_params(unwrapped.pipe_fake.vace, "mu_fake")
        if has_disc:
            _gather_params(unwrapped.dmd2_discriminator, "discriminator")

        accelerator.wait_for_everyone()

        if accelerator.is_main_process and len(aux_dict) > 0:
            base_name, ext = os.path.splitext(file_name)
            aux_name = f"{base_name}_dmd2aux{ext}"
            aux_path = os.path.join(self.output_path, aux_name)
            try:
                accelerator.save(aux_dict, aux_path, safe_serialization=True)
                size_mb = sum(t.numel() * t.element_size() for t in aux_dict.values()) / 1024**2
                print(f"  [DMD2-aux] Saved {len(aux_dict)} keys ({size_mb:.1f} MB) -> {aux_path}")
            except Exception as e:
                print(f"  [DMD2-aux] WARN: save failed ({e}); aux not written.")


    # ========================================================================
    #  GPU memory offload helpers — move training state to/from CPU
    # ========================================================================

    def _zero3_shutdown_all_ranks(self):
        """Disable the deepspeed.zero.Init monkey-patch on the local rank.

        MUST be called on EVERY rank in lock-step (between two
        wait_for_everyone barriers). Why: zero.Init globally wraps
        nn.Module's __init__ + __getattr__ to coordinate parameter
        partition across all DP ranks; if rank 0 builds a fresh pipeline
        with this wrap active, every nn.Linear creation triggers a
        broadcast collective with all other ranks — turning a 30 GB local
        load into a 30-min cross-cluster sync. This call removes the
        wrap on the calling rank; together with the all-rank invocation,
        the pipeline build becomes purely local on rank 0.

        Returns the cleanup callable that the caller MUST invoke after
        validation completes (it restores zero.Init for training to
        continue). Returns None if deepspeed isn't being used or the
        API is unavailable (older DS versions).

        Implementation note: we use Accelerator's
        ``deepspeed_plugin.zero3_init_context_manager(enable=False)``
        rather than the lower-level deepspeed API
        ``shutdown_init_context()``, because the latter is a no-op when
        ``top_level_context`` is None (which is the case in HfDeepSpeed
        flow — the wrap is patched globally but stored in HfDeepSpeed's
        weakref, not in DS's top_level_context global). The Accelerator
        API correctly tears down the HfDeepSpeed weakref, which actually
        removes the patch on every nn.Module __init__.
        """
        try:
            from accelerate import Accelerator
            # Get the live AcceleratorState (singleton)
            acc = Accelerator()
            ds_plugin = getattr(acc.state, "deepspeed_plugin", None)
            if ds_plugin is None or not getattr(ds_plugin, "is_zero3_init_enabled", lambda: False)():
                # zero3 init was already disabled or no DS — nothing to do.
                return None
            ctx = ds_plugin.zero3_init_context_manager(enable=False)
            ctx.__enter__()
            # Return a closure the caller can invoke to restore.
            return lambda: ctx.__exit__(None, None, None)
        except Exception as e:
            print(f"  [Validation] WARN: zero3 shutdown failed: {e}")
            return None

    def _zero3_restore_all_ranks(self, restore_handle):
        """Re-enable the deepspeed.zero.Init monkey-patch on the local rank.

        Pass back the handle returned by ``_zero3_shutdown_all_ranks``;
        if it's None, this is a no-op.
        """
        if restore_handle is None:
            return
        try:
            restore_handle()
        except Exception as e:
            print(f"  [Validation] WARN: zero3 restore failed: {e}")

    def _offload_training_to_cpu(self, accelerator, model):
        """Move the training model entirely to CPU so the validation pipeline
        can use the full GPU memory. Called on ALL ranks.

        ROLLBACK 2026-05-18 (SIGSEGV @ step 201): the previous version had a
        DeepSpeed-specific branch that walked `base_opt.state` and rewrote
        each entry as `state_vals[k] = v.cpu()` then back as `.to(device)` on
        reload. That broke `DeepSpeedZeroOptimizer`'s internal lists
        (bit_16_groups / fp32_groups / averaged_gradients) which hold
        references into optimizer state tensors — so after the 2nd validation
        cycle those internal lists pointed to freed GPU memory, and the next
        backward() segfaulted across all 64 ranks (deterministic at step 201
        with VALIDATE_STEPS=200).
        Going back to the hybrid-era simple path that just `.to(device)`s
        the unwrapped module. Optimizer state stays on GPU during validation
        (~6-8 GB), which `train_vace_hybrid.sh` proved is fine."""
        if accelerator.is_main_process:
            print("  [Validation] Offloading training model to CPU ...")

        accelerator.unwrap_model(model).to("cpu")

        # Force-free every CUDA tensor still lingering
        gc.collect()
        torch.cuda.empty_cache()

        # Report remaining GPU memory (main process only)
        if accelerator.is_main_process and torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            print(f"  [Validation] GPU memory after offload: "
                  f"{free / 1024**3:.2f} GiB free / {total / 1024**3:.2f} GiB total")

    def _reload_training_to_gpu(self, accelerator, model):
        """Move the training model back to GPU after validation.
        Called on ALL ranks.

        ROLLBACK 2026-05-18: same reason as `_offload_training_to_cpu`.
        Just `.to(device)` the unwrapped module. DO NOT touch optimizer state
        — DeepSpeed's `DeepSpeedZeroOptimizer` manages its own buckets and
        any external rewriting via `state_vals[k] = v.to(device)` corrupts
        its internal references."""
        if accelerator.is_main_process:
            print("  [Validation] Reloading training model to GPU ...")
        device = accelerator.device

        # ---- Pre-reload cleanup ----
        # Validation just ran a DiT + VAE inference cycle that left ~6-12 GB
        # of cached allocator fragments on rank-0 (and ~4 GB on the other
        # ranks from their idling kernels). If we skip this empty_cache and
        # go straight into model.to(device), the new training tensors get
        # allocated alongside the old fragments and we OOM at the very next
        # backward — which is exactly what crashed step-150 the first time.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        accelerator.unwrap_model(model).to(device)

        # ---- Post-reload cleanup ----
        # After moving everything back, run another empty_cache to release
        # the temporary allocator fragments left by the CPU→GPU copies
        # themselves. Synchronize first so all H2D copies are actually
        # complete before we ask the allocator to recycle.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        if accelerator.is_main_process:
            free, total = torch.cuda.mem_get_info(0) if torch.cuda.is_available() else (0, 0)
            print(f"  [Validation] Training model reloaded to GPU. "
                  f"GPU mem free: {free / 1024**3:.2f} GiB / {total / 1024**3:.2f} GiB")

    # ========================================================================

    def run_validation(self, ckpt_path, global_step):
        """Run a single validation inference on main process.
        
        Assumes the training model has already been offloaded to CPU by the
        caller (on_step_end / initial validation in runner).  Picks a random
        sample from the validation set, runs inference, and saves a side-by-side
        comparison video:
        [vace_video_mask | vace_reference_image (static) | model output]
        
        Args:
            ckpt_path: Path to the checkpoint file to load fine-tuned weights from.
            global_step: Current training step number.
        
        Exceptions are NOT caught here — they propagate to on_step_end which
        catches them and ensures other ranks are not left hanging.
        """
        print(f"\n{'='*60}")
        print(f"  [Validation] Starting — step {global_step}")
        if ckpt_path:
            print(f"  Checkpoint: {ckpt_path}")
        print(f"{'='*60}")

        if self.validate_metadata_path is None:
            print("  [Validation] Skipped: metadata path not configured.")
            return

        self._run_validation_impl(ckpt_path, global_step)

        print(f"  [Validation] Done for step {global_step}\n")


    def _detect_and_inject_lora(self, model, state_dict, model_name):
        """Auto-detect LoRA keys in state_dict and inject adapters before loading.

        If the state dict contains lora_A/lora_B keys, this infers the LoRA rank
        and target modules from the key names/shapes, injects peft LoRA adapters
        into the model, and remaps the state dict keys to the peft format
        (lora_A.weight -> lora_A.default.weight).

        Returns:
            (model, mapped_state_dict) -- model with LoRA injected if needed,
            state dict with keys mapped to peft format.
        """
        from peft import LoraConfig, inject_adapter_in_model

        # Check if state dict contains LoRA keys
        lora_keys = [k for k in state_dict.keys() if "lora_A" in k or "lora_B" in k]
        if not lora_keys:
            return model, state_dict

        # Infer rank from first lora_A weight tensor
        rank = None
        for k, v in state_dict.items():
            if "lora_A" in k and "weight" in k:
                rank = v.shape[0]
                break
        if rank is None:
            print(f"  [Validation] Warning: found LoRA keys in {model_name} but could not "
                  f"infer rank; skipping LoRA injection.")
            return model, state_dict

        # Infer target modules from key names.
        # Key pattern examples:
        #   blocks.0.self_attn.q.lora_A.default.weight  -> short name "q"
        #   blocks.0.ffn.0.lora_A.weight                -> short name "ffn.0"
        target_modules = set()
        for k in lora_keys:
            parts = k.split(".")
            for i, part in enumerate(parts):
                if part in ("lora_A", "lora_B"):
                    # Module path is everything before lora_A/lora_B
                    path_parts = parts[:i]
                    # Extract short name: walk backwards, include trailing numeric segments
                    short_parts = []
                    for pp in reversed(path_parts):
                        short_parts.insert(0, pp)
                        if not pp.isdigit():
                            break
                    short_name = ".".join(short_parts)
                    target_modules.add(short_name)
                    break

        target_modules = sorted(list(target_modules))
        print(f"  [Validation] Detected LoRA in {model_name}: rank={rank}, "
              f"target_modules={target_modules}")

        # Inject LoRA adapters into model
        lora_config = LoraConfig(r=rank, lora_alpha=rank, target_modules=target_modules)
        model = inject_adapter_in_model(lora_config, model)

        # Map state dict keys: lora_A.weight -> lora_A.default.weight (peft format)
        mapped_state_dict = {}
        for key, value in state_dict.items():
            if "lora_A.weight" in key and "lora_A.default.weight" not in key:
                new_key = key.replace("lora_A.weight", "lora_A.default.weight")
                mapped_state_dict[new_key] = value
            elif "lora_B.weight" in key and "lora_B.default.weight" not in key:
                new_key = key.replace("lora_B.weight", "lora_B.default.weight")
                mapped_state_dict[new_key] = value
            else:
                mapped_state_dict[key] = value

        return model, mapped_state_dict


    def _run_validation_impl(self, ckpt_path, global_step):
        from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
        from diffsynth.utils.data import save_video, VideoData, LowMemoryVideo
        from diffsynth.core import load_state_dict

        # ---- 1. Pick a random validation sample from entire validation set ----
        rows = []
        with open(self.validate_metadata_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)

        sample = random.choice(rows)
        base = self.validate_dataset_base_path
        prompt = sample["prompt"]
        gt_video_path = os.path.join(base, sample["video"])
        vace_video_path = os.path.join(base, sample["vace_video"])

        # vace_video_mask optional: the inject task does not use a mask (the pipeline auto-fills all 1s).
        # This column may be absent in the csv, or left empty.
        _vmask = sample.get("vace_video_mask", "")
        vace_mask_path = os.path.join(base, _vmask) if _vmask else None

        # reference image column-name compatibility: prefer vace_reference_image; if absent or empty,
        # fall back to the inject task's alias column inject_reference_image.
        # Note: for no-reference-image training tasks, these columns may be empty
        _vref = sample.get("vace_reference_image", "") or sample.get("inject_reference_image", "")
        vace_ref_path = os.path.join(base, _vref) if _vref else None

        print(f"  [Validation] Sample: {sample.get('video', 'N/A')}")
        print(f"  [Validation] Prompt: {prompt[:80]}...")

        height = self.validate_height
        width = self.validate_width
        num_frames = self.validate_num_frames

        # ---- 2. Load validation pipeline on cuda:0 ----
        # Parse model configs the same way training does
        model_configs = []
        if self.validate_model_id_with_origin_paths is not None:
            for item in self.validate_model_id_with_origin_paths.split(","):
                split_id = item.rfind(":")
                model_id = item[:split_id]
                origin_file_pattern = item[split_id + 1:]
                model_configs.append(ModelConfig(model_id=model_id, origin_file_pattern=origin_file_pattern))

        tokenizer_config = (
            ModelConfig(self.validate_tokenizer_path)
            if self.validate_tokenizer_path is not None
            else ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
        )

        pipe = None
        try:
            # ---- Validation pipe build OR resurrect from cache ----
            # First call: do the full WanVideoPipeline.from_pretrained which
            # reads ~30 GB of weights from shared storage. Subsequent calls
            # take the cached pipe off CPU and move it back to cuda — saving
            # the 3-5 min reload at the cost of ~30 GB constant CPU RAM.
            #
            # NOTE: zero.Init shutdown is now done by the caller (on_step_end
            # / dmd2_runner initial validation block) on ALL ranks together,
            # so we don't shutdown here. If this method is ever called from
            # a context where the caller didn't shutdown, the build will be
            # slow but functional.
            if self._validation_pipe_cache is not None:
                print(f"  [Validation] Reusing cached validation pipe (skipping 30 GB re-load)")
                pipe = self._validation_pipe_cache
                # Move every nn.Module child back to GPU.
                for module_name in dir(pipe):
                    m = getattr(pipe, module_name, None)
                    if isinstance(m, torch.nn.Module):
                        try:
                            m.to(device="cuda", dtype=torch.bfloat16)
                        except Exception:
                            pass
            else:
                pipe = WanVideoPipeline.from_pretrained(
                    torch_dtype=torch.bfloat16,
                    device="cuda",
                    model_configs=model_configs,
                    tokenizer_config=tokenizer_config,
                    redirect_common_files=False,
                )

            # ---- 3a. Load pretrained checkpoint for frozen (non-trainable) models ----
            # e.g., when only training masked_shortcut, we still need the finetuned VACE weights
            # CACHE: these weights are frozen across the whole training run, so
            # we only need to load them ONCE — on the first validation. On
            # subsequent calls the cached pipe still has them in memory.
            if self.pretrained_checkpoint is not None and not self._validation_pretrained_loaded:
                ckpt_list = [p.strip() for p in self.pretrained_checkpoint.split(",") if p.strip()]
                if self.pretrained_checkpoint_target is not None:
                    target_list = [t.strip() for t in self.pretrained_checkpoint_target.split(",") if t.strip()]
                else:
                    target_list = []
                model_names = [n.strip() for n in self.trainable_models.split(",")] if self.trainable_models else []
                for pc_path, pc_target in zip(ckpt_list, target_list):
                    # Skip if this target is already trainable (will be loaded from ckpt_path below)
                    if pc_target in model_names:
                        continue
                    if not os.path.exists(pc_path):
                        print(f"  [Validation] Warning: pretrained checkpoint not found: {pc_path}, skipping.")
                        continue
                    if not hasattr(pipe, pc_target) or getattr(pipe, pc_target) is None:
                        print(f"  [Validation] Warning: pipe.{pc_target} not available, skipping pretrained load.")
                        continue
                    print(f"  [Validation] Loading pretrained (frozen) {pc_target} from {pc_path}")
                    pretrained_sd = load_state_dict(pc_path)
                    target_model = getattr(pipe, pc_target)
                    missing, unexpected = target_model.load_state_dict(pretrained_sd, strict=False)
                    print(f"  [Validation] Loaded {len(pretrained_sd)} keys into pipe.{pc_target}")
                    if missing:
                        print(f"  [Validation] Warning: {len(missing)} missing keys in {pc_target}")
                    if unexpected:
                        print(f"  [Validation] Warning: {len(unexpected)} unexpected keys in {pc_target}")
                    del pretrained_sd
                self._validation_pretrained_loaded = True
            elif self.pretrained_checkpoint is not None:
                print(f"  [Validation] Frozen pretrained weights already cached (loaded on first validation)")

            # ---- 3b. Load trainable model weights from checkpoint ----
            model_names = [n.strip() for n in self.trainable_models.split(",")] if self.trainable_models else []
            base_name, ext = os.path.splitext(ckpt_path)

            if len(model_names) > 1:
                # Multi-model split save: load each model's file separately
                for model_name in model_names:
                    split_path = f"{base_name}_{model_name}{ext}"
                    if not os.path.exists(split_path):
                        print(f"  [Validation] Warning: {split_path} not found, skipping {model_name}.")
                        continue
                    print(f"  [Validation] Loading {model_name} from {split_path}")
                    sub_state_dict = load_state_dict(split_path)

                    if model_name == "masked_shortcut" and pipe.masked_shortcut is None:
                        # Initialize MaskedVideoShortcutModel for inference
                        from diffsynth.models.wan_video_masked_shortcut import MaskedVideoShortcutModel
                        dit = pipe.dit
                        pipe.masked_shortcut = MaskedVideoShortcutModel(
                            inject_block_0=len(dit.blocks) // 2 - 1,
                            inject_block_1=len(dit.blocks) - 1,
                            patch_size=(1, 2, 2),
                            has_image_input=dit.has_image_input,
                            dim=dit.dim,
                            num_heads=dit.blocks[0].num_heads,
                            ffn_dim=dit.blocks[0].ffn_dim,
                        ).to(dtype=torch.bfloat16, device="cuda")
                        print(f"  [Validation] Initialized MaskedVideoShortcutModel for inference")

                    target = getattr(pipe, model_name, None)
                    if target is None:
                        print(f"  [Validation] Warning: pipe.{model_name} not available, skipping.")
                        continue
                    # Detect and inject LoRA adapters if checkpoint contains LoRA keys
                    target, sub_state_dict = self._detect_and_inject_lora(target, sub_state_dict, model_name)
                    setattr(pipe, model_name, target)
                    missing, unexpected = target.load_state_dict(sub_state_dict, strict=False)
                    print(f"  [Validation] Loaded {len(sub_state_dict)} keys into pipe.{model_name}")
                    if missing:
                        print(f"  [Validation] Warning: {len(missing)} missing keys in {model_name}")
                    if unexpected:
                        print(f"  [Validation] Warning: {len(unexpected)} unexpected keys in {model_name}")
                    del sub_state_dict
            else:
                # Single trainable model
                model_name = model_names[0] if model_names else "vace"

                # Initialize MaskedVideoShortcutModel if needed
                if model_name == "masked_shortcut" and pipe.masked_shortcut is None:
                    from diffsynth.models.wan_video_masked_shortcut import MaskedVideoShortcutModel
                    dit = pipe.dit
                    pipe.masked_shortcut = MaskedVideoShortcutModel(
                        inject_block_0=len(dit.blocks) // 2 - 1,
                        inject_block_1=len(dit.blocks) - 1,
                        patch_size=(1, 2, 2),
                        has_image_input=dit.has_image_input,
                        dim=dit.dim,
                        num_heads=dit.blocks[0].num_heads,
                        ffn_dim=dit.blocks[0].ffn_dim,
                    ).to(dtype=torch.bfloat16, device="cuda")
                    print(f"  [Validation] Initialized MaskedVideoShortcutModel for inference")

                target = getattr(pipe, model_name, None)
                if target is None:
                    print(f"  [Validation] Warning: pipe.{model_name} not available, skipping checkpoint load.")
                else:
                    print(f"  [Validation] Loading fine-tuned {model_name} from {ckpt_path}")
                    state_dict = load_state_dict(ckpt_path)
                    # Detect and inject LoRA adapters if checkpoint contains LoRA keys
                    target, state_dict = self._detect_and_inject_lora(target, state_dict, model_name)
                    setattr(pipe, model_name, target)
                    missing, unexpected = target.load_state_dict(state_dict, strict=False)
                    print(f"  [Validation] Loaded {len(state_dict)} keys into pipe.{model_name}")
                    if missing:
                        print(f"  [Validation] Warning: {len(missing)} missing keys in {model_name}")
                    if unexpected:
                        print(f"  [Validation] Warning: {len(unexpected)} unexpected keys in {model_name}")
                    del state_dict

            # ---- 4. Load validation data ----
            # Load GT video (ground truth for comparison)
            gt_video_data = VideoData(video_file=gt_video_path, height=height, width=width)
            gt_video_frames = gt_video_data.raw_data()[:num_frames]

            # Load vace_video (masked input video as control)
            vace_video_data = VideoData(video_file=vace_video_path, height=height, width=width)
            vace_video_frames = vace_video_data.raw_data()[:num_frames]

            # Load vace_video_mask (optional — inject task uses implicit full-1 mask)
            if vace_mask_path is not None:
                vace_mask_data = VideoData(video_file=vace_mask_path, height=height, width=width)
                vace_mask_frames = vace_mask_data.raw_data()[:num_frames]
            else:
                vace_mask_frames = None

            # Use the actual shortest loaded frame count, to avoid errors when a video has fewer than num_frames
            _lens = [len(gt_video_frames), len(vace_video_frames)]
            if vace_mask_frames is not None:
                _lens.append(len(vace_mask_frames))
            actual_frames = min(_lens)
            # Align to time_division: actual_frames % 4 == 1
            while actual_frames > 1 and actual_frames % 4 != 1:
                actual_frames -= 1
            gt_video_frames = gt_video_frames[:actual_frames]
            vace_video_frames = vace_video_frames[:actual_frames]
            if vace_mask_frames is not None:
                vace_mask_frames = vace_mask_frames[:actual_frames]
            num_frames = actual_frames
            print(f"  [Validation] actual num_frames = {num_frames}")

            if num_frames < 5:
                print(f"  [Validation] Skipped: too few frames ({num_frames}), need at least 5.")
                return

            # Load vace_reference_image — use crop_and_resize to be consistent with
            # the training data pipeline (ImageCropAndResize: scale + center crop).
            # For no-reference-image tasks, vace_ref_path may be None
            if vace_ref_path is not None:
                vace_ref_image = Image.open(vace_ref_path).convert("RGB")
                vace_ref_image = crop_and_resize(vace_ref_image, height, width)
            else:
                vace_ref_image = None

            # ---- 5. Run inference (with torch.no_grad to save memory) ----
            print(f"  [Validation] Running inference ({self.validate_num_inference_steps} steps, "
                  f"{num_frames} frames) ...")
            with torch.no_grad():
                pipe_kwargs = dict(
                    prompt=prompt,
                    negative_prompt="Vivid tones, overexposed, static, blurry indistinct details, subtitles, style, artwork, painting, still picture, overall grayish, worst quality, low quality, JPEG compression artifacts, ugly, mutilated, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, motionless still frame, cluttered background, three legs, many people in the background, walking backwards",
                    vace_video=vace_video_frames,
                    seed=self.validate_seed,
                    tiled=True,
                    height=height,
                    width=width,
                    num_frames=num_frames,
                    num_inference_steps=self.validate_num_inference_steps,
                )
                if getattr(self, "validate_sigma_shift", None) is not None:
                    pipe_kwargs["sigma_shift"] = float(self.validate_sigma_shift)
                if vace_ref_image is not None:
                    pipe_kwargs["vace_reference_image"] = vace_ref_image
                if vace_mask_frames is not None:
                    pipe_kwargs["vace_video_mask"] = vace_mask_frames
                output_frames = pipe(**pipe_kwargs)

                # ---- 6. Build side-by-side comparison video ----
                # Dynamically adjust the collage layout depending on whether a reference image is present
                if vace_ref_image is not None:
                    # [vace_video | vace_reference_image (static) | model_output]
                    n_cols = 3
                    t = len(output_frames)
                    concat_frames = []
                    for i in range(t):
                        panels = []

                        # vace_video (masked input video)
                        vid_frame = vace_video_frames[i] if i < len(vace_video_frames) else vace_video_frames[-1]
                        if not isinstance(vid_frame, Image.Image):
                            vid_frame = Image.fromarray(np.array(vid_frame))
                        panels.append(vid_frame.resize((width, height)))

                        # vace_reference_image (static)
                        panels.append(vace_ref_image)

                        # model output
                        out_frame = output_frames[i]
                        if not isinstance(out_frame, Image.Image):
                            out_frame = Image.fromarray(np.array(out_frame))
                        panels.append(out_frame.resize((width, height)))

                        concat = Image.new("RGB", (width * n_cols, height))
                        for j, panel in enumerate(panels):
                            concat.paste(panel, (width * j, 0))
                        concat_frames.append(concat)
                else:
                    # [vace_video | model_output] (no-reference-image task)
                    n_cols = 2
                    t = len(output_frames)
                    concat_frames = []
                    for i in range(t):
                        panels = []

                        # vace_video (masked input video)
                        vid_frame = vace_video_frames[i] if i < len(vace_video_frames) else vace_video_frames[-1]
                        if not isinstance(vid_frame, Image.Image):
                            vid_frame = Image.fromarray(np.array(vid_frame))
                        panels.append(vid_frame.resize((width, height)))

                        # model output
                        out_frame = output_frames[i]
                        if not isinstance(out_frame, Image.Image):
                            out_frame = Image.fromarray(np.array(out_frame))
                        panels.append(out_frame.resize((width, height)))

                        concat = Image.new("RGB", (width * n_cols, height))
                        for j, panel in enumerate(panels):
                            concat.paste(panel, (width * j, 0))
                        concat_frames.append(concat)

            # Save comparison video
            val_dir = os.path.join(self.output_path, "validation")
            os.makedirs(val_dir, exist_ok=True)
            val_video_path = os.path.join(val_dir, f"val_step-{global_step}.mp4")
            save_video(concat_frames, val_video_path, fps=15, quality=5)
            print(f"  [Validation] Saved comparison video to {val_video_path}")

            del output_frames, concat_frames

        finally:
            # ---- 7. Cleanup pipeline to free GPU memory ----
            # ROLLBACK 2026-05-17 (SIGSEGV): the previous "cache pipe & reuse"
            # path crashed on the 2nd validation. Symptom: all 64 ranks SIGSEGV
            # at step 3 forward, root cause rank 2. Mechanism: cached pipe held
            # references into CPU buffers that the offload→reload cycle freed,
            # so the 2nd reuse dereferenced freed memory inside a C-level
            # forward (no Python traceback). Trade-off accepted: 3-5 min extra
            # per validation in exchange for stability. Revisit only when the
            # caching path is rebuilt with a deep-copy of frozen submodules
            # (DiT/VAE/T5) and a fresh-build of the trainable VACE every call.
            if pipe is not None:
                try:
                    for module_name in dir(pipe):
                        m = getattr(pipe, module_name, None)
                        if isinstance(m, torch.nn.Module):
                            try:
                                m.to("cpu")
                            except Exception:
                                pass
                except Exception:
                    pass
                del pipe
            self._validation_pipe_cache = None
            self._validation_pretrained_loaded = False
            gc.collect()
            torch.cuda.empty_cache()
