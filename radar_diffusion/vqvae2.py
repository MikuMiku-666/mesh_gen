"""Stage A radar codec with two EMA codebooks and a folding point decoder."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .count_tiers import TierPolicy
from .density import soft_local_counts
from .folding_decoder import RadarFoldingDecoder
from .metrics import batched_squared_chamfer
from .ptv2_encoder import RadarPTv2Encoder


@dataclass(frozen=True)
class RadarVQVAEConfig:
    feature_dim: int
    window: int
    xyz_scale: float
    clip_frames: int = 6
    context_frames: int = 30
    count_levels: tuple[int, ...] = (32, 64, 128, 256)
    tier_boundaries: tuple[float, ...] | None = None
    width: int = 192
    heads: int = 6
    point_width: int = 96
    point_groups: int = 6
    point_depths: tuple[int, int, int] = (2, 2, 2)
    neighbours: int = 16
    grid_sizes_m: tuple[float, float, float] = (.06, .08, .10)
    bottom_stage: int = 1
    top_context: bool = True
    top_slots: int = 4
    bottom_slots: int = 16
    coarse_points: int = 32
    latent_dim: int = 64
    top_codes: int = 256
    bottom_codes: int = 512
    code_decay: float = .99
    dead_code_steps: int = 100
    commitment_weight: float = .25
    centroid_weight: float = .05
    density_weight: float = .1
    local_radius_m: float = .15
    density_bandwidth_m: float = .08

    def __post_init__(self):
        policy = TierPolicy(self.count_levels, self.tier_boundaries)
        object.__setattr__(self, 'count_levels', policy.levels)
        object.__setattr__(self, 'tier_boundaries', policy.boundaries)
        object.__setattr__(self, 'point_depths', tuple(self.point_depths))
        object.__setattr__(self, 'grid_sizes_m', tuple(self.grid_sizes_m))
        sizes = (self.feature_dim, self.window, self.clip_frames, self.width, self.heads,
                 self.point_width, self.point_groups, *self.point_depths, self.neighbours,
                 self.top_slots, self.bottom_slots, self.coarse_points, self.latent_dim,
                 self.top_codes, self.bottom_codes, self.dead_code_steps)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError('codec sizes must be positive integers')
        if self.width % self.heads or self.point_width % self.point_groups:
            raise ValueError('attention widths must be divisible by their head/group counts')
        if (len(self.point_depths) != 3 or len(self.grid_sizes_m) != 3
                or tuple(sorted(set(self.grid_sizes_m))) != self.grid_sizes_m
                or self.bottom_stage not in (1, 2)):
            raise ValueError('PTv2 needs three increasing grid sizes and bottom_stage 1 or 2')
        physical = (*self.grid_sizes_m, self.xyz_scale, self.local_radius_m, self.density_bandwidth_m)
        if any(not isfinite(value) or value <= 0 for value in physical):
            raise ValueError('point scales and radii must be finite and positive')
        if self.context_frames < 0 or 0 < self.context_frames < self.window + self.clip_frames - 1:
            raise ValueError('context_frames must be zero or cover all local condition windows')
        if not 0 <= self.code_decay < 1 or any(not isfinite(value) or value < 0 for value in (
                self.commitment_weight, self.centroid_weight, self.density_weight)):
            raise ValueError('invalid codebook decay or loss weights')


class EMACodebook(nn.Module):
    def __init__(self, size, dim, decay, dead_code_steps):
        super().__init__()
        self.decay = decay
        self.dead_code_steps = dead_code_steps
        self.register_buffer('embedding', torch.randn(size, dim) / dim ** .5)
        self.register_buffer('ema_count', torch.zeros(size))
        self.register_buffer('ema_sum', torch.zeros(size, dim))
        self.register_buffer('idle_steps', torch.zeros(size, dtype=torch.long))
        self.register_buffer('updates', torch.zeros((), dtype=torch.long))

    def forward(self, hidden, presence):
        # Disable autocast for squared distances and keep EMA state in FP32.
        with torch.autocast(hidden.device.type, enabled=False):
            values = hidden.detach().float()
            distance = (values.square().sum(-1, keepdim=True) + self.embedding.square().sum(-1)
                        - 2 * (values @ self.embedding.T))
            indices = distance.argmin(-1)
        active = presence[..., None]
        embedded = F.embedding(indices, self.embedding).to(hidden.dtype)
        quantized = (embedded + (hidden - hidden.detach())).masked_fill(~active[..., None], 0)
        return quantized, indices.masked_fill(~active, -1)

    @torch.no_grad()
    def update(self, hidden, indices):
        active = indices >= 0
        values, codes = hidden.detach()[active].float(), indices[active]
        stats = self.ema_sum.new_zeros(len(self.embedding), self.embedding.shape[1] + 1)
        weighted = torch.cat((values, values.new_ones(len(values), 1)), dim=1)
        stats.index_add_(0, codes, weighted)
        distributed = dist.is_initialized()
        if distributed:
            dist.all_reduce(stats)
        counts = stats[:, -1]
        if not bool(counts.any()):
            return
        self.ema_count.lerp_(counts, 1 - self.decay)
        self.ema_sum.lerp_(stats[:, :-1].contiguous(), 1 - self.decay)
        used = counts > 0
        self.idle_steps.add_(1).masked_fill_(used, 0)
        active_codes = self.ema_count > 0
        updated = self.ema_sum / self.ema_count.clamp_min(1e-8)[:, None]
        self.embedding.copy_(torch.where(active_codes[:, None], updated, self.embedding))
        expired = self.idle_steps >= self.dead_code_steps
        if not bool(self.updates):
            expired = ~used
        self.updates.add_(1)
        if not bool(expired.any()):
            return
        source = 0
        rank = 0
        if distributed:
            rank = dist.get_rank()
            candidate = indices.new_tensor(rank if len(values) else dist.get_world_size())
            dist.all_reduce(candidate, op=dist.ReduceOp.MIN)
            source = int(candidate.item())
        replacements = self.embedding.new_empty(int(expired.sum().item()), self.embedding.shape[1])
        if rank == source:
            rows = torch.randint(len(values), (len(replacements),), device=values.device)
            replacements.copy_(values[rows])
        if distributed:
            dist.broadcast(replacements, src=source)
        self.embedding[expired] = replacements
        self.ema_sum[expired] = replacements
        self.ema_count[expired] = 1
        self.idle_steps[expired] = 0


class _QueryReadout(nn.Module):
    def __init__(self, slots, width, heads):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(slots, width) * .02)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, memory, valid=None):
        queries = self.queries.unsqueeze(0).expand(len(memory), -1, -1)
        padding = None
        if valid is not None:
            memory = memory.masked_fill(~valid[..., None], 0)
            padding = ~valid
            padding[:, 0] &= valid.any(1)
        readout, _ = self.attention(queries, memory, memory, key_padding_mask=padding, need_weights=False)
        return self.norm(queries + readout)


class _ConditionTokens(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        width = config.width
        self.motion = nn.Linear(config.feature_dim, width)
        self.window_slots = nn.Parameter(torch.randn(config.window, width) * .02)
        self.joints = nn.Linear(config.window * 17, width)
        self.surfaces = nn.Linear(22 + 13, width)
        self.physics = nn.Linear(8, width)
        if config.context_frames:
            frames = config.context_frames
            targets = (frames - config.clip_frames) // 2 + torch.arange(config.clip_frames)
            offsets = torch.arange(frames) - targets[:, None] + frames - 1
            self.register_buffer('context_offsets', offsets, persistent=False)
            self.context_slots = nn.Embedding(2 * frames - 1, width)
        self.norm = nn.LayerNorm(width)

    def _motion(self, features):
        # Match V5's relative spatial frame while retaining the radar-relative features.
        if self.config.feature_dim == 173:
            features = features.clone()
            features[..., 160:163] = 0
        return self.motion(features)

    def forward(self, batch):
        local = self._motion(batch['features']) + self.window_slots
        joints = self.joints(batch['joint_features'].transpose(2, 3).flatten(-2))
        surfaces = self.surfaces(torch.cat((batch['surface_features'], batch['physics_region_features']), -1))
        physics = self.physics(batch['physics_global_features']).unsqueeze(-2)
        pieces = [local, joints, surfaces, physics]
        if self.config.context_frames:
            context = self._motion(batch['context_features'])[:, None]
            pieces.append(context + self.context_slots(self.context_offsets))
        return self.norm(torch.cat(pieces, dim=-2))


class RadarVQVAE2(nn.Module):
    def __init__(self, config: RadarVQVAEConfig):
        super().__init__()
        self.config = config
        c = config
        self.encoder = RadarPTv2Encoder(c.point_width, c.point_groups, c.point_depths, c.neighbours,
                                       tuple(size / c.xyz_scale for size in c.grid_sizes_m))
        self.top_tokens = nn.Linear(3 + c.point_width, c.width)
        self.bottom_tokens = nn.Linear(3 + c.point_width, c.width)
        self.top_readout = _QueryReadout(c.top_slots, c.width, c.heads)
        self.bottom_readout = _QueryReadout(c.bottom_slots, c.width, c.heads)
        self.top_projection = nn.Linear(c.width, c.latent_dim)
        self.bottom_projection = nn.Linear(c.width, c.latent_dim)
        self.top_book = EMACodebook(c.top_codes, c.latent_dim, c.code_decay, c.dead_code_steps)
        self.bottom_book = EMACodebook(c.bottom_codes, c.latent_dim, c.code_decay, c.dead_code_steps)
        self.condition = _ConditionTokens(c)
        if c.top_context:
            self.top_context_projection = nn.Linear(c.latent_dim, c.width)
            self.top_context_slots = nn.Parameter(torch.randn(c.top_slots, c.width) * .02)
            self.top_context_readout = _QueryReadout(c.bottom_slots, c.width, c.heads)
            self.bottom_fusion = nn.Linear(2 * c.width, c.width)
        self.decoder = RadarFoldingDecoder(latent_dim=c.latent_dim, top_slots=c.top_slots,
            bottom_slots=c.bottom_slots, condition_dim=c.width, count_levels=c.count_levels,
            width=c.width, heads=c.heads, coarse_points=c.coarse_points)

    def _encode(self, points, mask, presence, conditions):
        levels = self.encoder(points.flatten(0, 1), mask.flatten(0, 1))
        xyz, features, valid = levels[2]
        top = self.top_readout(self.top_tokens(torch.cat((xyz, features), -1)), valid)
        batch, frames = presence.shape
        h_top = self.top_projection(top).unflatten(0, (batch, frames))
        h_top = h_top.masked_fill(~presence[..., None, None], 0)
        z_top, i_top = self.top_book(h_top, presence)

        xyz, features, valid = levels[self.config.bottom_stage - 1]
        bottom = self.bottom_readout(self.bottom_tokens(torch.cat((xyz, features), -1)), valid)
        if self.config.top_context:
            top_context = self.top_context_projection(z_top.flatten(0, 1)) + self.top_context_slots
            context = torch.cat((top_context, conditions.flatten(0, 1).mean(1, keepdim=True)), 1)
            bottom = self.bottom_fusion(torch.cat((bottom, self.top_context_readout(context)), -1))
        h_bottom = self.bottom_projection(bottom).unflatten(0, (batch, frames))
        h_bottom = h_bottom.masked_fill(~presence[..., None, None], 0)
        return h_top, h_bottom, z_top, i_top

    def encode_prequant(self, batch):
        """Export the two continuous inputs to the quantizers, without updating EMA."""
        presence = batch['mask'].any(-1)
        h_top, h_bottom, _, _ = self._encode(batch['points'], batch['mask'], presence, self.condition(batch))
        return h_top, h_bottom

    def decode_prequant(self, h_top, h_bottom, batch, presence, *, output_size=None):
        """Quantize externally generated latents and decode using available conditions."""
        z_top, _ = self.top_book(h_top, presence)
        z_bottom, _ = self.bottom_book(h_bottom, presence)
        return self.decoder(z_top, z_bottom, batch['budget'], presence,
                            condition=self.condition(batch), output_size=output_size)

    def forward(self, batch):
        points, mask = batch['points'], batch['mask']
        counts = mask.sum(-1)
        presence = counts > 0
        conditions = self.condition(batch)
        h_top, h_bottom, z_top, i_top = self._encode(points, mask, presence, conditions)
        z_bottom, i_bottom = self.bottom_book(h_bottom, presence)
        reconstructed, output_mask = self.decoder(z_top, z_bottom, batch['budget'], presence,
            condition=conditions, output_size=points.shape[-2])
        if not torch.equal(output_mask.sum(-1), counts):
            raise ValueError('each nonempty input frame must match its V5 clip budget')
        losses = self._reconstruction_losses(reconstructed, output_mask, points, mask, presence,
                                             batch['surface_features'][..., :3])
        for name, hidden, quantized in (('top', h_top, z_top), ('bottom', h_bottom, z_bottom)):
            error = (hidden.float() - quantized.detach().float()).square().mean((-1, -2))
            losses[f'commit_{name}'] = error.sum() / presence.sum().clamp_min(1)
        c = self.config
        losses['reconstruction'] = (losses['chamfer'] + c.centroid_weight * losses['centroid']
                                    + c.density_weight * losses['density'])
        losses['loss'] = losses['reconstruction'] + c.commitment_weight * (
            losses['commit_top'] + losses['commit_bottom'])
        return dict(points=reconstructed, mask=output_mask, h_top=h_top, h_bottom=h_bottom,
                    i_top=i_top, i_bottom=i_bottom, losses=losses)

    def _reconstruction_losses(self, reconstructed, output_mask, target, target_mask, presence, anchors):
        if not bool(presence.any()):
            zero = reconstructed.float().sum() * 0
            return dict(chamfer=zero, centroid=zero, density=zero)
        predicted = reconstructed[presence].float()
        truth = target[presence].float().masked_fill(~target_mask[presence][..., None], 0)
        pred_mask, truth_mask = output_mask[presence], target_mask[presence]
        counts = truth_mask.sum(-1)
        chamfer = batched_squared_chamfer(predicted, truth, pred_mask, truth_mask).mean()
        centroid = ((predicted.sum(1) - truth.sum(1)) / counts[:, None]).square().mean()
        density = predicted.sum() * 0
        if self.config.density_weight:
            c = self.config
            radius, bandwidth = c.local_radius_m / c.xyz_scale, c.density_bandwidth_m / c.xyz_scale
            anchors = anchors[presence].detach()
            reference = soft_local_counts(truth.detach(), truth_mask, anchors, radius, bandwidth)
            local = soft_local_counts(predicted, pred_mask, anchors, radius, bandwidth)
            density = F.smooth_l1_loss(local.log1p(), reference.log1p())
        return dict(chamfer=chamfer, centroid=centroid, density=density)

    def update_codebooks(self, output):
        """Call on every rank after the optimizer step. Evaluation never mutates codes."""
        if not self.training:
            return
        self.top_book.update(output['h_top'], output['i_top'])
        self.bottom_book.update(output['h_bottom'], output['i_bottom'])
