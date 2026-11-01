import torch
import torch.nn as nn
from .wan_video_dit import DiTBlock
from ..core.gradient import gradient_checkpoint_forward


class MaskedShortcutBlock(nn.Module):
    """
    A single shortcut block that encodes masked-video features and produces
    a residual hint to be added to the DiT hidden states.

    For block_id == 0 (first block):
        - Projects the patch-embedded channel_b into the model dimension,
          fused with the current DiT hidden state x (like VaceWanAttentionBlock).
        - Runs a DiTBlock forward pass.
        - Produces a skip connection via after_proj.

    For block_id == 1 (second block):
        - Takes the output of block 0 as input.
        - Runs a DiTBlock forward pass.
        - Produces a skip connection via after_proj.
    """

    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int,
                 eps: float = 1e-6, block_id: int = 0):
        super().__init__()
        self.block_id = block_id
        self.dim = dim

        # Fuse with DiT hidden state x at the first block
        if block_id == 0:
            self.before_proj = nn.Linear(dim, dim)

        # DiTBlock for feature encoding
        self.dit_block = DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)

        # Project to produce the skip/hint tensor (zero-initialized for stable training start)
        self.after_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.after_proj.weight)
        nn.init.zeros_(self.after_proj.bias)

    def forward(self, c: torch.Tensor, x: torch.Tensor,
                context: torch.Tensor, t_mod: torch.Tensor, freqs: torch.Tensor):
        """
        Args:
            c: shortcut feature tensor.
               - block_id==0: patch-embedded channel_b, shape (B, S, dim)
               - block_id==1: output of block 0, shape (B, S, dim)
            x: DiT hidden state at the injection point, shape (B, S, dim)
            context, t_mod, freqs: same as DiTBlock inputs

        Returns:
            hint: residual to add to DiT hidden states, shape (B, S, dim)
            c_out: feature to pass to the next shortcut block
        """
        if self.block_id == 0:
            # Fuse masked-video features with the current DiT hidden state
            c = self.before_proj(c) + x

        c = self.dit_block(c, context, t_mod, freqs)
        hint = self.after_proj(c)
        return hint, c


class MaskedVideoShortcutModel(nn.Module):
    """
    A lightweight 2-block shortcut branch that encodes the masked video latent
    concatenated with mask latent and injects two residual hints into the DiT:

        hint_0  ->  reused for DiT blocks in (0, inject_block_0]
        hint_1  ->  reused for DiT blocks in (inject_block_0, inject_block_1]

    Input: [channel_b (16ch), vace_mask_latents (64ch)] = 80 channels.
    channel_b = vae.encode(vace_video * (1 - mask)), provides background pixels.
    vace_mask_latents provides explicit spatial mask information so the model
    knows which regions are reliable background vs. masked-out areas.

    Architecture:
        [channel_b, mask_latent]  --[patch_embedding]--> (B, S, dim)
            |
        MaskedShortcutBlock(block_id=0)  [fused with initial x]
            |-- hint_0 --> x  (reused across multiple DiT blocks)
            |
        MaskedShortcutBlock(block_id=1)
            |-- hint_1 --> x  (reused across multiple DiT blocks)
    """

    def __init__(
        self,
        # Injection points in the DiT (0-indexed block ids, inclusive)
        inject_block_0: int = 14,
        inject_block_1: int = 29,
        # channel_b (16ch) + vace_mask_latents (64ch) = 80ch
        shortcut_in_dim: int = 80,
        patch_size: tuple = (1, 2, 2),
        has_image_input: bool = False,
        dim: int = 1536,
        num_heads: int = 12,
        ffn_dim: int = 8960,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.inject_block_0 = inject_block_0
        self.inject_block_1 = inject_block_1
        self.dim = dim

        # Patch embedding for [channel_b (16ch) + mask_latent (64ch)] = 80ch
        self.patch_embedding = nn.Conv3d(
            shortcut_in_dim, dim, kernel_size=patch_size, stride=patch_size
        )

        # Two shortcut blocks
        self.shortcut_blocks = nn.ModuleList([
            MaskedShortcutBlock(has_image_input, dim, num_heads, ffn_dim, eps, block_id=0),
            MaskedShortcutBlock(has_image_input, dim, num_heads, ffn_dim, eps, block_id=1),
        ])

    def encode(
        self,
        masked_video_latents: torch.Tensor,
        x_at_inject_0: torch.Tensor,
        context: torch.Tensor,
        t_mod: torch.Tensor,
        freqs: torch.Tensor,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
    ):
        """
        Pre-compute both hints before the DiT block loop.

        Args:
            masked_video_latents: channel_b, shape (B, 16, T, H, W) in latent space
            x_at_inject_0: DiT hidden state just before injection point 0,
                           shape (B, S, dim). Used to fuse context into block 0.
            context, t_mod, freqs: DiT conditioning tensors

        Returns:
            hint_0: shape (B, S, dim)  -- to be added after DiT block inject_block_0
            hint_1: shape (B, S, dim)  -- to be added after DiT block inject_block_1
        """
        # Patch-embed channel_b
        c = self.patch_embedding(masked_video_latents)   # (B, dim, T', H', W')
        # Flatten spatial dims
        c = c.flatten(2).transpose(1, 2)                 # (B, S, dim)

        # Pad sequence length to match DiT hidden state if needed
        if c.shape[1] < x_at_inject_0.shape[1]:
            pad = x_at_inject_0.new_zeros(
                c.shape[0], x_at_inject_0.shape[1] - c.shape[1], c.shape[2]
            )
            c = torch.cat([c, pad], dim=1)

        # Block 0: fuse with x_at_inject_0
        hint_0, c = gradient_checkpoint_forward(
            self.shortcut_blocks[0],
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            c, x_at_inject_0, context, t_mod, freqs
        )

        # Block 1: refine features (x argument is not used for fusion in block_id>0,
        # but we still pass x_at_inject_0 as a placeholder; it won't be used)
        hint_1, _ = gradient_checkpoint_forward(
            self.shortcut_blocks[1],
            use_gradient_checkpointing,
            use_gradient_checkpointing_offload,
            c, x_at_inject_0, context, t_mod, freqs
        )

        return hint_0, hint_1
