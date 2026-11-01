from .flow_match import FlowMatchScheduler
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from .runner import launch_training_task, launch_data_process_task
from .dmd2_runner import launch_dmd2_training_task
from .dmd2 import (
    build_dmd2_aux_pipes,
    PixelDiscriminator,
    GANLoss,
    compute_distribution_matching_loss,
    compute_loss_fake,
    sample_backward,
    prepare_denoising_data,
    flow_match_step_x0,
)
# Backward-compat aliases (older code imports `Discriminator` and `run_g_step`)
Discriminator = PixelDiscriminator
def run_g_step(*args, **kwargs):
    raise RuntimeError(
        "run_g_step has been replaced by sample_backward / prepare_denoising_data. "
        "See diffsynth/diffusion/dmd2.py for the new SenseFlow-style API."
    )
DMD2Loss = compute_distribution_matching_loss  # rough alias for older imports
from .parsers import *
from .loss import *
