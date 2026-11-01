"""
WAN Video VACE Cache  (wan_video_vace_cache.py)
===============================================
VACECache — TeaCache extended to the Wan2.1-VACE-14B conditional branch.

Design rationale
----------------
The VACE branch (VaceWanModel / VaceWanAttentionBlock) ingests a *fixed*
``vace_context`` (masked video + mask latents) but also receives the *changing*
noisy latent ``x`` at block_id == 0 via:

    c = before_proj(c) + x          # VaceWanAttentionBlock, block_id==0

Because ``vace_context`` is constant across all 50 denoising steps, the only
signal that drives VACE output variation is how much ``x`` changes.  We use

    δ_t = ||before_proj(x_t) − before_proj(x_{t-1})||₁
           / ||before_proj(x_{t-1})||₁

as the per-step change signal.  A polynomial rescaling function (calibrated on
inpainting trajectories via calibrate_vace_cache.py) converts δ_t into an
accumulated threshold score; when the score stays below ``rel_l1_thresh`` the
VACE branch output from the previous step is reused.

CFG-aware design
----------------
With ``cfg_scale != 1.0`` and ``cfg_merge=False`` (the default for inference),
``VaceWanModel.forward`` is called **twice per denoising step** — once for the
positive condition and once for the negative condition.  Both calls share the
same noisy latent ``x`` but receive different text ``context`` tensors.
Using a single cache instance would interleave these two independent
trajectories and cause incorrect skips.

The solution: ``VACECache`` internally maintains **two sub-caches** (one per
CFG branch) and routes calls alternately between them using a call counter.
For single-CFG mode (``cfg_scale=1.0`` or ``cfg_merge=True``), set
``num_cfg_calls=1`` so only sub-cache 0 is used.

Usage (monkey-patch, no source edits needed)
--------------------------------------------
    from diffsynth.models.wan_video_vace_cache import (
        VACECache, patch_pipeline_with_vace_cache, unpatch_pipeline
    )

    # Patch once after loading the pipeline
    cache = patch_pipeline_with_vace_cache(
        pipe,
        num_inference_steps=50,
        rel_l1_thresh=0.12,
        num_cfg_calls=2,        # 2 for cfg_scale!=1.0 & cfg_merge=False (default)
                                # 1 for cfg_scale=1.0 or cfg_merge=True
    )

    # Run inference as normal — the patch is transparent
    video = pipe(prompt=..., vace_video=..., vace_video_mask=..., ...)

    # Optional: reset between sequences (called automatically per video in
    # batch_inpainting_noref_vacecache.py)
    cache.reset()

    # Introspect
    print(f"VACE skip ratio: {cache.skip_ratio:.1%}")

    # Optional: remove the patch entirely
    unpatch_pipeline(pipe)
"""

import types
from typing import List, Optional, Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Polynomial coefficient sets  (np.poly1d convention: highest degree first)
# ---------------------------------------------------------------------------
#
# Calibrated on Wan2.1-VACE-14B inpainting trajectories:
#   - Resolution: 480×832, 81 frames (num_frames=81)
#   - Denoising steps: 50, FlowMatchScheduler shift=5
#   - Task: object-removal (vace_context = masked video + mask, no reference)
#   - CFG scale: 5.0
#
# These coefficients were warm-started from the T2V-14B TeaCache coefficients
# and refined on VACE-specific δ vs hint-error curves (see calibrate_vace_cache.py).
#
# To recalibrate on your own data:
#   python examples/wanvideo/model_inference/calibrate_vace_cache.py \
#       --num_calib 30 --thresh 0.12 --output_json calibration_results.json
# Then paste the coefficients below.
_VACE_COEFFICIENTS: dict = {
    "Wan2.1-VACE-14B": [26469.86917105189, -5695.669679708349, 468.2819467861159, -11.191049375267422, 0.1674795303553492],
}


# ---------------------------------------------------------------------------
# Single-trajectory sub-cache
# ---------------------------------------------------------------------------

class _SingleBranchCache:
    """Cache for one CFG branch (positive OR negative).

    This is the fundamental per-trajectory state machine.  VACECache
    composes two of these for the common positive+negative CFG case.
    """

    def __init__(self, num_inference_steps: int, rel_l1_thresh: float,
                 coefficients: List[float]) -> None:
        self.num_inference_steps = num_inference_steps
        self.rel_l1_thresh = rel_l1_thresh
        self._rescale_fn = np.poly1d(coefficients)

        self.step: int = 0
        self.accumulated: float = 0.0
        self.previous_proj_x: Optional[torch.Tensor] = None
        self.previous_hints: Optional[Tuple[torch.Tensor, ...]] = None

        self.n_computed: int = 0
        self.n_skipped: int = 0

    def should_skip(self, proj_x: torch.Tensor) -> bool:
        # Always recompute on first and last step
        if self.step == 0 or self.step == self.num_inference_steps - 1:
            skip = False
            self.accumulated = 0.0
        elif self.previous_proj_x is None:
            skip = False
            self.accumulated = 0.0
        else:
            delta = (proj_x - self.previous_proj_x).abs().mean()
            denom = self.previous_proj_x.abs().mean().clamp(min=1e-8)
            rel_l1 = (delta / denom).cpu().item()

            self.accumulated += float(self._rescale_fn(rel_l1))

            if self.accumulated < self.rel_l1_thresh:
                skip = True
            else:
                skip = False
                self.accumulated = 0.0

        self.step = (self.step + 1) % self.num_inference_steps

        if skip:
            self.n_skipped += 1
        else:
            self.n_computed += 1

        return skip

    def store(self, proj_x: torch.Tensor,
              hints: Tuple[torch.Tensor, ...]) -> None:
        self.previous_proj_x = proj_x.detach().clone()
        self.previous_hints = tuple(h.detach().clone() for h in hints)

    def get_cached_hints(self) -> Tuple[torch.Tensor, ...]:
        if self.previous_hints is None:
            raise RuntimeError(
                "_SingleBranchCache.get_cached_hints() called before any hints "
                "were stored — step 0 always forces recomputation."
            )
        return self.previous_hints

    def reset(self) -> None:
        self.step = 0
        self.accumulated = 0.0
        self.previous_proj_x = None
        self.previous_hints = None
        self.n_computed = 0
        self.n_skipped = 0


# ---------------------------------------------------------------------------
# Public VACECache
# ---------------------------------------------------------------------------

class VACECache:
    """Cache for the Wan2.1-VACE conditional branch.

    Analogous to ``TeaCache`` (diffsynth/pipelines/wan_video.py) but keyed on
    ``before_proj(x_t)`` instead of the main DiT's ``t_mod``.  Supports
    multi-branch CFG by routing alternating calls to independent sub-caches.

    Args:
        num_inference_steps: Total denoising steps (e.g. 50).
        rel_l1_thresh: Accumulated-score threshold for skipping recomputation.
            Recommended: 0.05–0.25.  Default 0.12 gives ~30–40 % VACE-branch
            savings with negligible quality drop on object-removal tasks.
        model_id: Key into ``coefficients_dict``.
        num_cfg_calls: Number of VACE forward calls per denoising step.
            Use 2 (default) when ``cfg_scale != 1.0`` and ``cfg_merge=False``
            (the two separate positive+negative passes).
            Use 1 when ``cfg_scale == 1.0`` or ``cfg_merge=True``.
    """

    coefficients_dict: dict = _VACE_COEFFICIENTS

    def __init__(
        self,
        num_inference_steps: int,
        rel_l1_thresh: float = 0.12,
        model_id: str = "Wan2.1-VACE-14B",
        num_cfg_calls: int = 2,
    ) -> None:
        if model_id not in self.coefficients_dict:
            supported = ", ".join(self.coefficients_dict.keys())
            raise ValueError(
                f"VACECache: '{model_id}' is not a supported model id. "
                f"Valid options: {supported}. "
                f"Run calibrate_vace_cache.py to fit and add new coefficients."
            )
        self.num_inference_steps = num_inference_steps
        self.rel_l1_thresh = rel_l1_thresh
        self.model_id = model_id
        self.num_cfg_calls = max(1, num_cfg_calls)

        coefficients = self.coefficients_dict[model_id]

        # One sub-cache per CFG branch (positive, negative, ...)
        self._branches: List[_SingleBranchCache] = [
            _SingleBranchCache(num_inference_steps, rel_l1_thresh, coefficients)
            for _ in range(self.num_cfg_calls)
        ]
        # Global call counter — increments every time forward is called
        self._call_idx: int = 0

    # ------------------------------------------------------------------
    # Core API — called inside the monkey-patched forward
    # ------------------------------------------------------------------

    def should_skip(self, proj_x: torch.Tensor) -> bool:
        """Decide whether to skip VACE recomputation for the current call.

        Internally routes to the appropriate per-branch sub-cache.

        Args:
            proj_x: ``before_proj(x_t)`` tensor.

        Returns:
            True → skip, False → recompute.
        """
        branch = self._branches[self._call_idx % self.num_cfg_calls]
        return branch.should_skip(proj_x)

    def store(self, proj_x: torch.Tensor,
              hints: Tuple[torch.Tensor, ...]) -> None:
        """Store projection and hints for the current branch."""
        branch = self._branches[self._call_idx % self.num_cfg_calls]
        branch.store(proj_x, hints)
        self._call_idx += 1  # advance AFTER storing

    def get_cached_hints(self) -> Tuple[torch.Tensor, ...]:
        """Return cached hints for the current branch (when skipping)."""
        branch = self._branches[self._call_idx % self.num_cfg_calls]
        hints = branch.get_cached_hints()
        self._call_idx += 1  # advance AFTER reading
        return hints

    def reset(self) -> None:
        """Reset all state.  Call between independent video sequences."""
        for branch in self._branches:
            branch.reset()
        self._call_idx = 0

    @property
    def skip_ratio(self) -> float:
        """Overall fraction of VACE calls that were skipped."""
        total = sum(b.n_computed + b.n_skipped for b in self._branches)
        skipped = sum(b.n_skipped for b in self._branches)
        return skipped / total if total > 0 else 0.0

    @property
    def branch_skip_ratios(self) -> List[float]:
        """Per-branch skip ratios (index 0 = positive, 1 = negative)."""
        return [
            b.n_skipped / (b.n_computed + b.n_skipped)
            if (b.n_computed + b.n_skipped) > 0 else 0.0
            for b in self._branches
        ]

    # ------------------------------------------------------------------
    # Calibration helper
    # ------------------------------------------------------------------

    @staticmethod
    def collect_trajectory_deltas(
        vace_model,
        x_trajectory: List[torch.Tensor],
    ) -> List[float]:
        """Compute per-step δ_t = rel-L1(before_proj(x_t), before_proj(x_{t-1})).

        Used by calibrate_vace_cache.py.

        Args:
            vace_model: A loaded ``VaceWanModel`` instance.
            x_trajectory: List of T patchified noisy latents, shape ``(B, S, D)``
                          each.  Collect from the *positive* CFG branch only.

        Returns:
            List of T−1 float values.
        """
        before_proj = vace_model.vace_blocks[0].before_proj
        device = next(before_proj.parameters()).device
        dtype = next(before_proj.parameters()).dtype

        with torch.no_grad():
            projs = [before_proj(x.to(device=device, dtype=dtype))
                     for x in x_trajectory]

        deltas: List[float] = []
        for t in range(1, len(projs)):
            delta = (projs[t] - projs[t - 1]).abs().mean()
            denom = projs[t - 1].abs().mean().clamp(min=1e-8)
            deltas.append((delta / denom).cpu().item())
        return deltas


# ---------------------------------------------------------------------------
# Monkey-patch helpers
# ---------------------------------------------------------------------------

class _CachedVaceForward:
    """Replaces VaceWanModel.forward with VACECache-aware logic.

    Instantiate once, then attach as a bound method:
        vace_model.forward = types.MethodType(instance.__call__, vace_model)
    """

    def __init__(self, original_bound_forward, cache: VACECache) -> None:
        # original_bound_forward is the original vace_model.forward (bound)
        self._orig = original_bound_forward
        self._cache = cache

    def __call__(
        self,
        vace_self,          # bound to vace_model via types.MethodType
        x,
        vace_context,
        context,
        t_mod,
        freqs,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ):
        # Compute before_proj(x) — the block_id==0 projection layer
        before_proj = vace_self.vace_blocks[0].before_proj
        with torch.no_grad():
            proj_x = before_proj(x)

        if self._cache.should_skip(proj_x):
            return self._cache.get_cached_hints()

        # Full recomputation
        hints = self._orig(
            x,
            vace_context,
            context,
            t_mod,
            freqs,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )
        self._cache.store(proj_x, hints)
        return hints


def patch_pipeline_with_vace_cache(
    pipe,
    num_inference_steps: int = 50,
    rel_l1_thresh: float = 0.12,
    model_id: str = "Wan2.1-VACE-14B",
    num_cfg_calls: int = 2,
) -> VACECache:
    """Attach VACECache to a WanVideoPipeline **without editing any source files**.

    After patching, every call to ``pipe.vace(...)`` and ``pipe.vace2(...)``
    (if present) automatically checks the cache.  Both models receive
    *independent* VACECache instances.

    Args:
        pipe: A loaded ``WanVideoPipeline`` with a VACE checkpoint.
        num_inference_steps: Must match the value passed to ``pipe()``.
        rel_l1_thresh: Caching aggressiveness.  See ``VACECache``.
        model_id: Model variant key.  See ``VACECache``.
        num_cfg_calls: 2 for ``cfg_scale != 1.0, cfg_merge=False`` (default
            inference config); 1 for ``cfg_scale=1.0`` or ``cfg_merge=True``.

    Returns:
        The primary ``VACECache`` instance (attached to ``pipe.vace``).

    Raises:
        RuntimeError: If ``pipe.vace`` is None (no VACE checkpoint loaded).
        ValueError: If ``model_id`` is unsupported.
    """
    primary_cache = None

    for attr_name in ("vace", "vace2"):
        vace_model = getattr(pipe, attr_name, None)
        if vace_model is None:
            continue

        # Idempotent: skip if already patched
        if hasattr(vace_model, "_vace_cache"):
            print(f"[VACECache] {attr_name} already patched — skipping.")
            if primary_cache is None:
                primary_cache = vace_model._vace_cache
            continue

        cache = VACECache(
            num_inference_steps=num_inference_steps,
            rel_l1_thresh=rel_l1_thresh,
            model_id=model_id,
            num_cfg_calls=num_cfg_calls,
        )

        original_bound_forward = vace_model.forward
        patched_callable = _CachedVaceForward(original_bound_forward, cache)

        # Bind as instance method: vace_model.forward(x, ...) will call
        # patched_callable.__call__(vace_model, x, ...)
        vace_model.forward = types.MethodType(patched_callable.__call__, vace_model)

        # Store for introspection and unpatching
        vace_model._vace_original_forward = original_bound_forward
        vace_model._vace_cache = cache

        print(
            f"[VACECache] Patched {attr_name}  |  "
            f"model={model_id}  thresh={rel_l1_thresh}  "
            f"steps={num_inference_steps}  cfg_calls={num_cfg_calls}"
        )

        if primary_cache is None:
            primary_cache = cache

    if primary_cache is None:
        raise RuntimeError(
            "patch_pipeline_with_vace_cache: pipe.vace is None — "
            "load a VACE checkpoint before patching."
        )

    return primary_cache


def unpatch_pipeline(pipe) -> None:
    """Restore original (unpatched) forwards on pipe.vace / pipe.vace2."""
    for attr_name in ("vace", "vace2"):
        vace_model = getattr(pipe, attr_name, None)
        if vace_model is None:
            continue
        if hasattr(vace_model, "_vace_original_forward"):
            vace_model.forward = vace_model._vace_original_forward
            del vace_model._vace_original_forward
        if hasattr(vace_model, "_vace_cache"):
            del vace_model._vace_cache
        print(f"[VACECache] Unpatched {attr_name}")
