"""Decode radar latents with learned coarse points and folding."""

from math import isqrt

import torch
from torch import Tensor, nn

from .count_tiers import TierPolicy


def _fold_grids(count_levels, coarse_points):
    max_seeds = (count_levels[-1] + coarse_points - 1) // coarse_points
    grids = torch.zeros(len(count_levels), max_seeds, 2)
    for tier, count in enumerate(count_levels):
        seeds = (count + coarse_points - 1) // coarse_points
        rows = isqrt(seeds)
        columns = (seeds + rows - 1) // rows
        y = torch.linspace(-1, 1, rows) if rows > 1 else torch.zeros(1)
        x = torch.linspace(-1, 1, columns) if columns > 1 else torch.zeros(1)
        grids[tier, :seeds] = torch.cartesian_prod(y, x).flip(-1)[:seeds]
    return grids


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
        region_queries: int = 0,
        vector_dim: int | None = None,
        doppler_bins: int = 0,
    ):
        super().__init__()
        sizes = (latent_dim, top_slots, bottom_slots, width, heads, coarse_points)
        if any(type(size) is not int or size < 1 for size in sizes) or width % heads:
            raise ValueError('sizes must be positive integers and width must be divisible by heads')
        if condition_dim is not None and (type(condition_dim) is not int or condition_dim < 1):
            raise ValueError('condition_dim must be a positive integer when configured')
        if vector_dim is not None and (type(vector_dim) is not int or vector_dim < 1 or condition_dim is None):
            raise ValueError('vector latents require a positive vector_dim and encoded conditions')

        self.count_levels = TierPolicy(count_levels).levels
        if type(region_queries) is not int or not 0 <= region_queries < coarse_points:
            raise ValueError('regional allocation must leave at least one free coarse point')
        if region_queries and (condition_dim is None or self.count_levels[0] < coarse_points):
            raise ValueError('regional allocation requires conditions and at least one slot per patch in every tier')
        self.region_queries = region_queries
        self.latent_dim = latent_dim
        self.top_slots = top_slots
        self.bottom_slots = bottom_slots
        self.condition_dim = condition_dim
        self.max_points = self.count_levels[-1]
        self.vector_dim = vector_dim
        if vector_dim is None:
            self.top_projection = nn.Linear(latent_dim, width)
            self.bottom_projection = nn.Linear(latent_dim, width)
        else:
            self.vector_queries = nn.Linear(vector_dim, coarse_points * width, bias=False)
        self.condition_projection = None if condition_dim is None else nn.Linear(condition_dim, width)
        if vector_dim is None:
            self.latent_slots = nn.Parameter(torch.empty(top_slots + bottom_slots, width))
        self.coarse_queries = nn.Parameter(torch.empty(coarse_points, width))
        if vector_dim is None:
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
        self.doppler_head = nn.Linear(width, doppler_bins) if doppler_bins else None

        # Interleave patches so every budget has exactly K active output slots,
        # including custom V5 tiers that are not multiples of coarse_points.
        output_slots = torch.arange(self.max_points)
        self.register_buffer('budget_values', torch.tensor(self.count_levels), persistent=False)
        self.register_buffer('patch_index', output_slots % coarse_points, persistent=False)
        self.register_buffer('seed_index', output_slots // coarse_points, persistent=False)
        self.register_buffer('fold_grids', _fold_grids(self.count_levels, coarse_points), persistent=False)
        if self.region_queries:
            free_points = coarse_points - self.region_queries
            max_region_slots = self.max_points // coarse_points
            self.region_count_head = nn.Linear(width, max_region_slots + 1)
            self.register_buffer('region_slots', torch.arange(max_region_slots), persistent=False)
            self.register_buffer('free_patch', output_slots % free_points, persistent=False)
            self.register_buffer('free_seed', output_slots // free_points, persistent=False)
            self.register_buffer('free_grids', _fold_grids(self.count_levels, free_points), persistent=False)

    def forward(
        self,
        z_top: Tensor,
        z_bottom: Tensor | None,
        budget: Tensor,
        presence: Tensor,
        *,
        condition: Tensor | None = None,
        condition_mask: Tensor | None = None,
        output_size: int | None = None,
        region_bias: Tensor | None = None,
        return_region_details: bool = False,
        return_coarse_details: bool = False,
        return_doppler: bool = False,
    ):
        """Read two [B,F,T,D] latents or one [B,F,D] vector with z_bottom=None.

        Conditions have shape [B,F,G,C]. ``condition_mask`` marks valid tokens. Empty frames
        return zero XYZ padding and an all-False mask. The frame axis is retained
        for single-frame inputs (F=1). In regional mode ``region_bias`` supplies
        additive attention scores [B,F,R,G] for the first R queries.
        ``return_region_details`` also returns candidates and logits for supervision.
        ``return_coarse_details`` appends (centers [B,F,Q,3], valid [B,F,Q]);
        only centers contributing at least one valid output point are marked valid.
        ``return_doppler`` appends per-point logits [B,F,N,doppler_bins] after the other outputs.
        """
        if return_doppler and self.doppler_head is None:
            raise ValueError('This decoder has no Doppler head')
        device = z_top.device
        if self.vector_dim is None:
            if z_top.ndim != 4 or z_top.shape[-2:] != (self.top_slots, self.latent_dim):
                raise ValueError('z_top must have shape [B,F,top_slots,latent_dim]')
            if z_bottom is None or z_bottom.shape != (*z_top.shape[:2], self.bottom_slots, self.latent_dim):
                raise ValueError('z_bottom must have shape [B,F,bottom_slots,latent_dim]')
            if z_bottom.device != device or not (z_top.is_floating_point() and z_bottom.is_floating_point()):
                raise ValueError('latents must be floating tensors on the same device')
        elif (z_top.ndim != 3 or z_top.shape[-1] != self.vector_dim
              or not z_top.is_floating_point() or z_bottom is not None):
            raise ValueError('vector decoding requires a floating tensor [B,F,vector_dim]')
        batch, frames = z_top.shape[:2]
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
        queries = self.coarse_queries + self.budget_embedding(frame_tier)[:, None]
        memory = None
        latent_keys = 0
        if self.vector_dim is None:
            empty = ~presence[..., None, None]
            top = self.top_projection(z_top.masked_fill(empty, 0)).flatten(0, 1)
            bottom = self.bottom_projection(z_bottom.masked_fill(empty, 0)).flatten(0, 1)
            memory = torch.cat((top, bottom), dim=1)
            memory = memory + self.latent_slots.to(dtype=memory.dtype)
            latent_keys = memory.shape[1]
        else:
            vector = z_top.masked_fill(~presence[..., None], 0).flatten(0, 1)
            queries = queries + self.vector_queries(vector).unflatten(-1, self.coarse_queries.shape)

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
            encoded = encoded.flatten(0, 1)
            key_padding_mask = ~condition_mask.flatten(0, 1)
            if memory is None:
                if encoded.shape[1] == 0:
                    raise ValueError('vector decoding requires at least one condition token')
                memory = encoded
                # If all conditions are masked, attend to one projected zero to keep attention finite.
                key_padding_mask[:, 0] &= ~key_padding_mask.all(dim=1)
            else:
                memory = torch.cat((memory, encoded), dim=1)
                valid_latents = key_padding_mask.new_zeros((batch * frames, latent_keys))
                key_padding_mask = torch.cat((valid_latents, key_padding_mask), dim=1)
        elif condition is not None or condition_mask is not None:
            raise ValueError('set condition_dim to supply encoded conditions')

        attention_mask = None
        if self.region_queries:
            expected = (batch, frames, self.region_queries, condition.shape[-2])
            if (region_bias is None or region_bias.shape != expected or region_bias.device != device
                    or not region_bias.is_floating_point()):
                raise ValueError('region_bias must provide attention scores for each regional query and condition')
            # Latents and free queries receive no spatial bias. Fold padding into the same mask.
            bias = region_bias.flatten(0, 1).to(queries.dtype)
            bias = torch.nn.functional.pad(bias, (latent_keys, 0, 0, queries.shape[1] - self.region_queries))
            bias = bias.masked_fill(key_padding_mask[:, None], float('-inf'))
            attention_mask = bias.repeat_interleave(self.readout.num_heads, dim=0)
            key_padding_mask = None
        update, _ = self.readout(queries, memory, memory, key_padding_mask=key_padding_mask,
                                 attn_mask=attention_mask, need_weights=False)
        coarse_features = self.coarse_norm(queries + update)
        coarse_xyz = self.coarse_xyz(coarse_features)
        if self.region_queries:
            points, details, coarse_mask, doppler = self._fold_regions(coarse_features, coarse_xyz,
                frame_tier, budget.repeat_interleave(frames), output_size, return_doppler)
        else:
            patch_index = self.patch_index[:output_size]
            seed_index = self.seed_index[:output_size]
            seeds = self.fold_grids[frame_tier[:, None], seed_index]
            centers = coarse_xyz[:, patch_index]
            points, doppler = self._fold_points(coarse_features[:, patch_index], centers, seeds, return_doppler)
            details = None
            coarse_mask = (torch.arange(coarse_xyz.shape[1], device=device)[None]
                           < budget.repeat_interleave(frames)[:, None])
        points = points.reshape(batch, frames, output_size, 3)
        mask = presence[..., None] & (torch.arange(output_size, device=device) < budget[:, None, None])
        result = (points.masked_fill(~mask[..., None], 0), mask)
        if return_region_details:
            result = (*result, details)
        if return_coarse_details:
            coarse_mask = coarse_mask.reshape(batch, frames, -1) & presence[..., None]
            centers = coarse_xyz.reshape(batch, frames, -1, 3).masked_fill(~coarse_mask[..., None], 0)
            result = (*result, (centers, coarse_mask))
        if return_doppler:
            logits = doppler.reshape(batch, frames, output_size, -1)
            result = (*result, logits.masked_fill(~mask[..., None], 0))
        return result

    def _fold_points(self, features, centers, seeds, return_doppler):
        inputs = torch.cat((features, centers.to(features.dtype), seeds.to(features.dtype)), dim=-1)
        if not return_doppler:
            return centers + self.fold(inputs), None
        hidden = inputs
        for layer in tuple(self.fold)[:-1]:
            hidden = layer(hidden)
        return centers + self.fold[-1](hidden), self.doppler_head(hidden)

    def _fold_regions(self, features, coarse_xyz, tier, budget, output_size, return_doppler):
        regional = features[:, :self.region_queries]
        regional_centers = coarse_xyz[:, :self.region_queries]
        logits = self.region_count_head(regional).float()
        limit = budget // features.shape[1]
        allowed = torch.arange(logits.shape[-1], device=logits.device) <= limit[:, None]
        logits = logits.masked_fill(~allowed[:, None], float('-inf'))
        count = logits.argmax(-1)
        active = self.region_slots < count[..., None]

        seeds = self.fold_grids[tier[:, None], self.region_slots][:, None]
        shape = (*regional.shape[:2], len(self.region_slots))
        centers_per_slot = regional_centers[:, :, None].expand(*shape, -1)
        regional_points, regional_doppler = self._fold_points(
            regional[:, :, None].expand(*shape, -1), centers_per_slot, seeds.expand(*shape, -1), return_doppler)

        patch = self.free_patch[:output_size] + self.region_queries
        centers = coarse_xyz[:, patch]
        free_points, free_doppler = self._fold_points(
            features[:, patch], centers, self.free_grids[tier[:, None], self.free_seed[:output_size]], return_doppler)
        candidates = torch.cat((regional_points.flatten(1, 2), free_points), dim=1)
        # Keep active regional slots first, then take a round-robin prefix from free queries.
        keep = torch.cat((active.flatten(1), torch.ones_like(free_points[..., 0], dtype=torch.bool)), dim=1)
        position = torch.arange(candidates.shape[1], device=candidates.device, dtype=torch.float32)
        priority = -position - (~keep).float() * len(position)
        indices = priority.topk(output_size, dim=1).indices
        points = candidates.gather(1, indices[..., None].expand(-1, -1, 3))
        doppler = None
        if return_doppler:
            logits_by_point = torch.cat((regional_doppler.flatten(1, 2), free_doppler), dim=1)
            doppler = logits_by_point.gather(1, indices[..., None].expand(-1, -1, logits_by_point.shape[-1]))
        # Output starts with active regional slots, followed by a round-robin
        # prefix of free slots. Ignore candidates that only occupy batch padding.
        free_count = features.shape[1] - self.region_queries
        free_used = torch.arange(free_count, device=budget.device)[None] < (budget - count.sum(-1))[:, None]
        coarse_mask = torch.cat((count > 0, free_used), dim=1)
        return points, (logits, regional_points, regional_centers, limit), coarse_mask, doppler
