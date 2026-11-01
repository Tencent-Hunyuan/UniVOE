import os, torch, warnings
from tqdm import tqdm
from accelerate import Accelerator
from torch.utils.data import DataLoader
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger

# Accelerate's scheduler.py tries to suppress the "lr_scheduler.step() before
# optimizer.step()" warning via:
#   warnings.filterwarnings("ignore", ..., module="torch.optim.lr_scheduler")
# but PyTorch 2.x changed stacklevel from 1→2, making Python attribute the
# warning to the CALLER's module (accelerate.scheduler) instead of the module
# where warn() lives (torch.optim.lr_scheduler). So the filter misses it.
#
# In DeepSpeed mode, optimizer.step() in the training loop is a no-op (real
# step happens inside engine.backward+step), so the _opt_called flag is never
# set by PyTorch's monkey-patch → false positive on the first scheduler.step().
#
# Fix: filter by message content, which is version-independent.
warnings.filterwarnings(
    "ignore",
    message=r"Detected call of `lr_scheduler\.step\(\)` before `optimizer\.step\(\)`",
    category=UserWarning,
)


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        # Configure validation in model_logger
        if getattr(args, "validate_steps", None) is not None:
            model_logger.validate_steps = args.validate_steps
            model_logger.validate_seed = getattr(args, "validate_seed", 42)
            model_logger.validate_num_inference_steps = getattr(args, "validate_num_inference_steps", 50)
            # Optional validation sigma_shift override (used by 4-step naive finetune
            # so the validation pipeline matches the σ schedule the model was trained on).
            _vss = getattr(args, "validate_sigma_shift", None)
            if _vss is not None:
                model_logger.validate_sigma_shift = float(_vss)
            # Use a dedicated validation set path; if unspecified, fall back to the training set
            model_logger.validate_metadata_path = getattr(args, "validate_metadata_path", None) or getattr(args, "dataset_metadata_path", None)
            model_logger.validate_dataset_base_path = getattr(args, "validate_dataset_base_path", None) or getattr(args, "dataset_base_path", None)
            model_logger.validate_model_id_with_origin_paths = getattr(args, "model_id_with_origin_paths", None)
            model_logger.validate_tokenizer_path = getattr(args, "tokenizer_path", None)
            model_logger.validate_height = getattr(args, "height", 480)
            model_logger.validate_width = getattr(args, "width", 832)
            model_logger.validate_num_frames = getattr(args, "validate_num_frames", None) or getattr(args, "num_frames", 25)
        # Pass pretrained checkpoint info for validation to load frozen but finetuned models
        model_logger.pretrained_checkpoint = getattr(args, "pretrained_checkpoint", None)
        model_logger.pretrained_checkpoint_target = getattr(args, "pretrained_checkpoint_target", None)
    
    # ---- Optimizer: support per-model learning rates (LoRA vs base) ----
    lora_learning_rate = getattr(args, "lora_learning_rate", None) if args is not None else None
    if lora_learning_rate is not None:
        # Split trainable params into LoRA vs non-LoRA groups
        lora_params = []
        base_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_A" in name or "lora_B" in name:
                lora_params.append(param)
            else:
                base_params.append(param)
        param_groups = [
            {"params": base_params, "lr": learning_rate},
            {"params": lora_params, "lr": lora_learning_rate},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
        if accelerator.is_main_process:
            print(f"  Optimizer param groups: base ({len(base_params)} params, lr={learning_rate}) "
                  f"+ LoRA ({len(lora_params)} params, lr={lora_learning_rate})")
    else:
        optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    raw_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)

    # ---- DataLoader: let accelerator.prepare() automatically wrap DistributedSampler ----
    # Note: do NOT manually create a DistributedSampler, otherwise accelerator.prepare() will
    # wrap another layer on top, causing double sharding (data volume shrinks by world_size times)
    dataloader = DataLoader(
        dataset,
        shuffle=True,
        drop_last=False,   # False: DistributedSampler uses ceil instead of floor, avoids 0 steps when dataset<world_size
        collate_fn=lambda x: x[0],
        num_workers=num_workers,
    )
    model.to(device=accelerator.device)
    # IMPORTANT: do NOT pass `raw_scheduler` to accelerator.prepare(). The
    # default AcceleratedScheduler wrapper calls `scheduler.step()` once per
    # data-parallel rank inside its own .step() (i.e. `num_processes=64` calls
    # per training iter in our setup). Starting from the 2nd inner call,
    # `optimizer._opt_called` is False (we only call optimizer.step() once per
    # iter at line below), and PyTorch 2.x emits a UserWarning per call —
    # producing 64 ranks × 63 inner calls × N steps = log-flooding noise.
    #
    # Workaround: prepare model/optimizer/dataloader normally, then manually
    # wrap the raw scheduler with `step_with_optimizer=False`. That branch
    # (accelerate.scheduler.AcceleratedScheduler line 55-58) calls the
    # underlying scheduler.step() exactly ONCE per .step() invocation —
    # functionally identical to the previous behavior for ConstantLR (LR is
    # constant anyway; the inner loop was a no-op semantically) but without
    # the warning storm.
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    from accelerate.scheduler import AcceleratedScheduler
    scheduler = AcceleratedScheduler(
        raw_scheduler, [optimizer], step_with_optimizer=False,
    )
    initialize_deepspeed_gradient_checkpointing(accelerator)

    # ---- Print training info ----
    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * num_epochs
    if accelerator.is_main_process:
        print(f"\n{'='*60}")
        print(f"  Training started")
        print(f"  World size      : {accelerator.num_processes}")
        print(f"  Epochs           : {num_epochs}")
        print(f"  Steps per epoch  : {steps_per_epoch}")
        print(f"  Total steps      : {total_steps}")
        print(f"  Learning rate    : {learning_rate}")
        if lora_learning_rate is not None:
            print(f"  LoRA learning rate: {lora_learning_rate}")
        print(f"  Gradient accum   : {accelerator.gradient_accumulation_steps}")
        print(f"  Effective batch  : {accelerator.num_processes * accelerator.gradient_accumulation_steps}")
        print(f"{'='*60}\n")

    global_step = 0
    running_loss = 0.0
    log_interval = 10  # summarize the average loss every 10 steps

    # ---- Run an initial validation once before training starts ----
    # Unified strategy: first save the current model weights as step-0, then use exactly the same
    # logic as periodic validation to load the step-0 weights for validation. This way, no matter
    # how many layers of weight loading the training model has gone through
    # (pretrained_checkpoint, resume_from_checkpoint), validation can always get the correct weights.
    if model_logger.validate_steps is not None:
        if accelerator.is_main_process:
            print(f"\n>>> Validation enabled: will run every {model_logger.validate_steps} steps.")
            print(f">>> Running initial validation (step 0) ...")
        # Save step-0 weights first (all ranks participate, because get_state_dict needs collective communication)
        model_logger.save_model(accelerator, model, "step-0.safetensors")
        # All ranks offload the training model to CPU, freeing GPU memory for the inference pipeline
        model_logger._offload_training_to_cpu(accelerator, model)
        accelerator.wait_for_everyone()
        # Only the main process runs inference (using the same non-baseline logic as periodic validation)
        if accelerator.is_main_process:
            ckpt_path = os.path.join(model_logger.output_path, "step-0.safetensors")
            try:
                model_logger.run_validation(ckpt_path=ckpt_path, global_step=0)
            except Exception as e:
                print(f"  [Validation] WARNING: Initial validation failed: {e}")
                import traceback
                traceback.print_exc()
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                print(f"  [Validation] Training will continue despite validation failure.")
        # All ranks reload the training model back to GPU
        accelerator.wait_for_everyone()
        model_logger._reload_training_to_gpu(accelerator, model)
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            print(f">>> Initial validation (step 0) complete.\n")

    for epoch_id in range(num_epochs):
        # ---- Key: at the start of each epoch, synchronize all ranks + update the sampler's epoch ----
        # set_epoch() ensures different epochs have different shuffle orders;
        # wait_for_everyone() ensures all ranks enter the new epoch in sync, preventing
        # any rank from getting ahead/behind and causing NCCL collective communication misalignment.
        accelerator.wait_for_everyone()
        if hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch_id)
        elif hasattr(dataloader, "batch_sampler") and hasattr(getattr(dataloader.batch_sampler, "sampler", None), "set_epoch"):
            dataloader.batch_sampler.sampler.set_epoch(epoch_id)

        # Only show the progress bar on the main process, to avoid multi-process log clutter
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {epoch_id+1}/{num_epochs}",
            disable=not accelerator.is_main_process,
            dynamic_ncols=True,
        )
        epoch_loss = 0.0
        epoch_steps = 0

        for data in progress_bar:
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                try:
                    if dataset.load_from_cache:
                        loss = model({}, inputs=data)
                    else:
                        loss = model(data)
                except Exception as e:
                    # A single sample caused the model forward to fail (e.g., corrupt
                    # tensor, shape mismatch from a bad file that slipped past the
                    # DataLoader retry). Log the error and skip this iteration rather
                    # than crashing the entire multi-node training.
                    if accelerator.is_main_process:
                        import traceback
                        tqdm.write(
                            f"[WARNING] Skipping step {global_step+1}: model forward failed: "
                            f"{type(e).__name__}: {e}"
                        )
                        traceback.print_exc()
                    # Must still step scheduler/optimizer to keep all ranks in sync
                    scheduler.step()
                    global_step += 1
                    epoch_steps += 1
                    continue
                accelerator.backward(loss)
                optimizer.step()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                scheduler.step()

            global_step += 1
            epoch_steps += 1
            loss_val = loss.item() if hasattr(loss, 'item') else float(loss)
            epoch_loss += loss_val
            running_loss += loss_val

            # Update the progress bar display
            if accelerator.is_main_process:
                postfix = {
                    "loss": f"{loss_val:.4f}",
                    "avg_loss": f"{epoch_loss / epoch_steps:.4f}",
                    "step": f"{global_step}/{total_steps}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                }
                progress_bar.set_postfix(postfix)

                # Print one line of detailed log every log_interval steps
                if global_step % log_interval == 0:
                    avg = running_loss / log_interval
                    tqdm.write(
                        f"[Epoch {epoch_id+1}/{num_epochs}] "
                        f"Step {global_step}/{total_steps} | "
                        f"Loss: {loss_val:.4f} | "
                        f"Avg Loss (last {log_interval}): {avg:.4f} | "
                        f"LR: {scheduler.get_last_lr()[0]:.2e}"
                    )
                    running_loss = 0.0

        # Print at epoch end
        if accelerator.is_main_process:
            tqdm.write(
                f"\n>>> Epoch {epoch_id+1}/{num_epochs} finished | "
                f"Avg Loss: {epoch_loss / max(epoch_steps, 1):.4f} | "
                f"Total steps so far: {global_step}\n"
            )

        # ---- epoch end: explicit synchronization, ensuring all ranks finish the current epoch together ----
        accelerator.wait_for_everyone()

        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)


def initialize_deepspeed_gradient_checkpointing(accelerator: Accelerator):
    if getattr(accelerator.state, "deepspeed_plugin", None) is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        if "activation_checkpointing" in ds_config:
            import deepspeed
            act_config = ds_config["activation_checkpointing"]
            deepspeed.checkpointing.configure(
                mpu_=None, 
                partition_activations=act_config.get("partition_activations", False),
                checkpoint_in_cpu=act_config.get("cpu_checkpointing", False),
                contiguous_checkpointing=act_config.get("contiguous_memory_optimization", False)
            )
        else:
            print("Do not find activation_checkpointing config in deepspeed config, skip initializing deepspeed gradient checkpointing.")
