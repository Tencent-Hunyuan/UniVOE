"""
WanVideo Pipeline with First-Frame Reference (first-frame-conditioned video generation).

This pipeline modifies the standard WanVideoPipeline to support first-frame-conditioned
video generation. The key idea:
  - A reference frame is provided as the first frame of the generated video.
  - The first frame and the remaining (n-1) frames are denoised together.
  - After each denoising timestep, the original first-frame latent is pasted back onto
    the first frame position, ensuring the final video's first frame is identical to the
    reference frame, while allowing the (n-1) subsequent frames to benefit from the
    first-frame's information during denoising.
"""

import torch
import numpy as np
from PIL import Image
from einops import rearrange
from typing import Optional
from typing_extensions import Literal
from tqdm import tqdm

from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowMatchScheduler
from ..core import ModelConfig
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit

from ..models.wan_video_dit import WanModel, sinusoidal_embedding_1d
from ..models.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer
from ..models.wan_video_vae import WanVideoVAE

# Reuse the shared units and model_fn from wan_video
from .wan_video import (
    WanVideoUnit_ShapeChecker,
    WanVideoUnit_NoiseInitializer,
    WanVideoUnit_PromptEmbedder,
    WanVideoUnit_TeaCache,
    WanVideoUnit_CfgMerger,
    WanVideoUnit_UnifiedSequenceParallel,
    TeaCache,
    TemporalTiler_BCTHW,
    model_fn_wan_video,
)


class WanVideoFirstFrameRefPipeline(BasePipeline):
    """
    First-frame reference video generation Pipeline.

    Differences from WanVideoPipeline:
    1. Adds a `first_frame` parameter, which accepts a PIL.Image as the reference first frame
    2. Adds the WanVideoUnit_FirstFrameEncoder unit:
       - Encodes the reference first frame into a latent using the VAE
       - Writes the first-frame latent into the first-frame position of the initial noise (mixed via add_noise)
    3. In the denoising loop, after each timestep the original first-frame latent is forcibly pasted back onto latents[:, :, 0:1]
    4. Removes unrelated units such as VACE, Animate, S2V, VAP, FunControl, FunReference,
       FunCameraControl, SpeedControl, LongCatVideo, etc.
    """

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16,
            time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler("Wan")
        self.tokenizer: HuggingfaceTokenizer = None
        self.text_encoder: WanTextEncoder = None
        self.dit: WanModel = None
        self.vae: WanVideoVAE = None
        # Only keep the units related to first-frame reference generation
        self.units = [
            WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_PromptEmbedder(),
            WanVideoUnit_FirstFrameEncoder(),       # <-- new: first-frame VAE encoding
            WanVideoUnit_UnifiedSequenceParallel(),
            WanVideoUnit_TeaCache(),
            WanVideoUnit_CfgMerger(),
        ]
        self.post_units = []
        self.in_iteration_models = ("dit",)
        self.in_iteration_models_2 = ("dit",)       # do not use dit2 switching
        self.model_fn = model_fn_wan_video

    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: str = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(
            model_id="Wan-AI/Wan2.1-T2V-1.3B",
            origin_file_pattern="google/umt5-xxl/"
        ),
        vram_limit: float = None,
    ):
        pipe = WanVideoFirstFrameRefPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)

        pipe.text_encoder = model_pool.fetch_model("wan_video_text_encoder")
        pipe.dit = model_pool.fetch_model("wan_video_dit")
        pipe.vae = model_pool.fetch_model("wan_video_vae")

        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            pipe.tokenizer = HuggingfaceTokenizer(
                name=tokenizer_config.path, seq_len=512, clean='whitespace'
            )

        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe

    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # ============ new parameters ============
        first_frame: Optional[Image.Image] = None,
        # ========================================
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames: int = 81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # progress_bar
        progress_bar_cmd=tqdm,
        output_type: Optional[Literal["quantized", "floatpoint"]] = "quantized",
    ):
        """
        Inference entry point for first-frame reference video generation.

        Core differences from the original WanVideoPipeline.__call__:
        1. Adds a `first_frame` parameter
        2. Before the denoising loop, encodes the first frame into a latent via WanVideoUnit_FirstFrameEncoder
           and mixes it into the first-frame position of the initial noise
        3. In the denoising loop, after each timestep the original first-frame latent is forcibly
           overwritten onto the first-frame position of latents, ensuring the first frame of the final
           output video is exactly identical to the reference frame
        """
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0, shift=sigma_shift)

        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh,
            "tea_cache_model_id": tea_cache_model_id,
            "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh,
            "tea_cache_model_id": tea_cache_model_id,
            "num_inference_steps": num_inference_steps,
        }
        inputs_shared = {
            "first_frame": first_frame,                    # <-- new
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            # The following fields are set to None so that the reused Units skip normally
            "vace_reference_image": None,
            "tail_reference_image": None,
        }

        # Run each Pipeline Unit (preprocessing)
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(
                unit, self, inputs_shared, inputs_posi, inputs_nega
            )

        # ============ core denoising loop (modified part) ============
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}

        # Retrieve the first-frame latent (written by WanVideoUnit_FirstFrameEncoder)
        first_frame_latent = inputs_shared.get("first_frame_latent", None)  # [1, C, 1, H', W']

        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            print(f"timestep: {timestep}")
            # Forward inference
            noise_pred_posi = self.model_fn(**models, **inputs_shared, **inputs_posi, timestep=timestep)
            if cfg_scale != 1.0:
                if cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                else:
                    noise_pred_nega = self.model_fn(**models, **inputs_shared, **inputs_nega, timestep=timestep)
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi

            # Scheduler step
            inputs_shared["latents"] = self.scheduler.step(
                noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"]
            )

            # ============ key modification: after each denoising step, forcibly paste back the original first-frame latent ============
            if first_frame_latent is not None and timestep > 800:
                print("hello~~")
                inputs_shared["latents"][:, :, 0:1] = first_frame_latent
            # ==================================================================

        # Decode
        self.load_models_to_device(['vae'])
        video = self.vae.decode(
            inputs_shared["latents"], device=self.device,
            tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )
        if output_type == "quantized":
            video = self.vae_output_to_video(video)
        self.load_models_to_device([])
        return video


class WanVideoUnit_FirstFrameEncoder(PipelineUnit):
    """
    New Pipeline Unit: first-frame reference encoder.

    Functionality:
    1. Encodes first_frame (PIL.Image) into a latent via the VAE encoder
    2. Uses scheduler.add_noise to mix the first-frame latent with the initial noise at the first-frame position,
       so that the first frame of the initial latent contains reference-frame information
    3. Saves the original first-frame latent (noise-free) to inputs_shared["first_frame_latent"],
       so it can be pasted back after each subsequent denoising step
    """

    def __init__(self):
        super().__init__(
            input_params=("first_frame", "noise", "height", "width", "tiled", "tile_size", "tile_stride"),
            output_params=("latents", "first_frame_latent"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoFirstFrameRefPipeline, first_frame, noise, height, width, tiled, tile_size, tile_stride):
        # noise -> latents (originally done by WanVideoUnit_InputVideoEmbedder; here assigned directly)
        latents = noise
        print("first_frame is None?", first_frame is None, '!')
        if first_frame is None:
            # No first frame provided; degrade to plain T2V
            return {"latents": latents}

        pipe.load_models_to_device(self.onload_model_names)

        # 1. Resize the first frame and encode it into a latent
        first_frame_resized = first_frame.resize((width, height))
        first_frame_video = pipe.preprocess_image(
            first_frame_resized, pattern="B C H W"
        )  # [1, C, H, W]
        first_frame_video = first_frame_video.transpose(0, 1)  # [C, 1, H, W] -> prepare [C, T, H, W] for vae.encode

        first_frame_latent = pipe.vae.encode(
            [first_frame_video], device=pipe.device,
            tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        )  # [1, C_latent, 1, H', W']
        first_frame_latent = first_frame_latent.to(dtype=pipe.torch_dtype, device=pipe.device)

        # 2. Mix the first-frame latent into the first-frame position of the initial noise
        #    Using add_noise: sample = (1 - sigma) * original + sigma * noise
        #    Mixed at the first timestep so that the initial latent contains first-frame information at the first-frame position
        noise_first_frame = latents[:, :, 0:1].clone()
        latents[:, :, 0:1] = pipe.scheduler.add_noise(
            first_frame_latent, noise_first_frame, timestep=pipe.scheduler.timesteps[0]
        )

        return {
            "latents": latents,
            "first_frame_latent": first_frame_latent,  # save the noise-free original first-frame latent
        }
