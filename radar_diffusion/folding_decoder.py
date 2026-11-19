"""Decode two levels of radar latents with learned coarse points and folding."""

from math import isqrt

import torch
from torch import Tensor, nn

from .count_tiers import TierPolicy


class RadarFoldingDecoder(nn.Module):
    """Map per-frame latent embeddings to padded, normalized XYZ and a point mask.

    ``budget`` is the V5 clip budget [B], and ``presence`` is a bool tensor [B,F].
    Supply ``output_size=batch['points'].shape[-2]`` to match V5 training padding.
    By default, output is padded to the largest configured count tier.
    """

    def __init__(
        self,
        *,
        latent_dim: int = 64,
        top_slots: int = 4,
        bottom_slots: int = 16,
        condition_dim: int | None = None,
        count_levels: tuple[int, ...] = TierPolicy.levels,
        width: int = 192,
        heads: int = 6,
        coarse_points: int = 32,
    ):
        super().__init__()
        sizes = (latent_dim, top_slots, bottom_slots, width, heads, coarse_points)
        if any(type(size) is not int or size < 1 for size in sizes) or width % heads:
            raise ValueError('sizes must be positive integers and width must be divisible by heads')
        if condition_dim is not None and (type(condition_dim) is not int or condition_dim < 1):
            raise ValueError('condition_dim must be a positive integer when configured')

        self.count_levels = TierPolicy(count_levels).levels
        self.latent_dim = latent_dim
        self.top_slots = top_slots
        self.bottom_slots = bottom_slots
        self.condition_dim = condition_dim
        self.max_points = self.count_levels[-1]
        self.top_projection = nn.Linear(latent_dim, width)
        self.bottom_projection = nn.Linear(latent_dim, width)
        self.condition_projection = None if condition_dim is None else nn.Linear(condition_dim, width)
        self.latent_slots = nn.Parameter(torch.empty(top_slots + bottom_slots, width))
        self.coarse_queries = nn.Parameter(torch.empty(coarse_points, width))
        nn.init.normal_(self.latent_slots, std=0.02)
        nn.init.normal_(self.coarse_queries, std=0.02)
        self.budget_embedding = nn.Embedding(len(self.count_levels), width)
        self.readout = nn.MultiheadAttention(width, heads, batch_first=True)
        self.coarse_norm = nn.LayerNorm(width)
        self.coarse_xyz = nn.Linear(width, 3)
        self.fold = nn.Sequential(
            nn.Linear(width + 3 + 2, width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Linear(width, 3),
        )

        # Interleave patches so every budget has exactly K active output slots,
        # including custom V5 tiers that are not multiples of coarse_points.
        output_slots = torch.arange(self.max_points)
        self.register_buffer('budget_values', torch.tensor(self.count_levels), persistent=False)
        self.register_buffer('patch_index', output_slots % coarse_points, persistent=False)
        self.register_buffer('seed_index', output_slots // coarse_points, persistent=False)
        max_seeds = (self.max_points + coarse_points - 1) // coarse_points
        grids = torch.zeros(len(self.count_levels), max_seeds, 2)
        for tier, count in enumerate(self.count_levels):
            seeds = (count + coarse_points - 1) // coarse_points
            rows = isqrt(seeds)
            columns = (seeds + rows - 1) // rows
            y = torch.linspace(-1, 1, rows) if rows > 1 else torch.zeros(1)
            x = torch.linspace(-1, 1, columns) if columns > 1 else torch.zeros(1)
            grids[tier, :seeds] = torch.cartesian_prod(y, x).flip(-1)[:seeds]
        self.register_buffer('fold_grids', grids, persistent=False)

    def forward(
        self,
        z_top: Tensor,
        z_bottom: Tensor,
        budget: Tensor,
        presence: Tensor,
        *,
        condition: Tensor | None = None,
        condition_mask: Tensor | None = None,
        output_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Read [B,F,T,D] latents and optional encoded [B,F,G,C] conditions.

        ``condition_mask`` marks valid condition tokens with True. Empty frames
        return zero XYZ padding and an all-False mask. The frame axis is retained
        for single-frame inputs (F=1).
        """
        if z_top.ndim != 4 or z_top.shape[-2:] != (self.top_slots, self.latent_dim):
            raise ValueError('z_top must have shape [B,F,top_slots,latent_dim]')
        batch, frames = z_top.shape[:2]
        if z_bottom.shape != (batch, frames, self.bottom_slots, self.latent_dim):
            raise ValueError('z_bottom must have shape [B,F,bottom_slots,latent_dim]')
        device = z_top.device
        if z_bottom.device != device or not (z_top.is_floating_point() and z_bottom.is_floating_point()):
            raise ValueError('latents must be floating tensors on the same device')
        if budget.shape != (batch,) or budget.dtype != torch.long or budget.device != device:
            raise ValueError('budget must be an int64 tensor [B] on the latent device')
        if presence.shape != (batch, frames) or presence.dtype != torch.bool or presence.device != device:
            raise ValueError('presence must be a bool tensor [B,F] on the latent device')
        if output_size is None:
            output_size = self.max_points
        if type(output_size) is not int or not 1 <= output_size <= self.max_points:
            raise ValueError('output_size must be between 1 and the largest configured tier')

        matches = budget[:, None] == self.budget_values
        if not bool((matches.any(-1) & (budget <= output_size)).all()):
            raise ValueError('each budget must be a configured tier and fit output_size')
        tier = matches.long().argmax(-1)
        frame_tier = tier.repeat_interleave(frames)
        empty = ~presence[..., None, None]
        top = self.top_projection(z_top.masked_fill(empty, 0)).flatten(0, 1)
        bottom = self.bottom_projection(z_bottom.masked_fill(empty, 0)).flatten(0, 1)
        memory = torch.cat((top, bottom), dim=1)
        memory = memory + self.latent_slots.to(dtype=memory.dtype)

        key_padding_mask = None
        if self.condition_projection is not None:
            if (condition is None or condition.ndim != 4 or condition.shape[:2] != (batch, frames)
                    or condition.shape[-1] != self.condition_dim or condition.device != device
                    or not condition.is_floating_point()):
                raise ValueError('condition must have shape [B,F,G,condition_dim] on the latent device')
            if condition_mask is None:
                condition_mask = presence[..., None].expand(condition.shape[:-1])
            else:
                if (condition_mask.shape != condition.shape[:-1] or condition_mask.dtype != torch.bool
                        or condition_mask.device != device):
                    raise ValueError('condition_mask must be a bool tensor [B,F,G] on the latent device')
                condition_mask = condition_mask & presence[..., None]
            encoded = self.condition_projection(condition.masked_fill(~condition_mask[..., None], 0))
            memory = torch.cat((memory, encoded.flatten(0, 1)), dim=1)
            # Latent slots remain valid attention keys even for empty frames.
            latent_keys = condition_mask.new_zeros((batch * frames, self.top_slots + self.bottom_slots))
            key_padding_mask = torch.cat((latent_keys, ~condition_mask.flatten(0, 1)), dim=1)
        elif condition is not None or condition_mask is not None:
            raise ValueError('set condition_dim to supply encoded conditions')

        queries = self.coarse_queries + self.budget_embedding(frame_tier)[:, None]
        update, _ = self.readout(queries, memory, memory, key_padding_mask=key_padding_mask,
                                 need_weights=False)
        coarse_features = self.coarse_norm(queries + update)
        coarse_xyz = self.coarse_xyz(coarse_features)
        patch_index = self.patch_index[:output_size]
        seed_index = self.seed_index[:output_size]
        point_features = coarse_features[:, patch_index]
        centers = coarse_xyz[:, patch_index]
        seeds = self.fold_grids[frame_tier[:, None], seed_index].to(dtype=point_features.dtype)
        offsets = self.fold(torch.cat((point_features, centers, seeds), dim=-1))
        points = (centers + offsets).reshape(batch, frames, output_size, 3)
        mask = presence[..., None] & (torch.arange(output_size, device=device) < budget[:, None, None])
        return points.masked_fill(~mask[..., None], 0), mask
