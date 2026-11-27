"""Stage A radar codecs with discrete or continuous latents and a folding point decoder."""

from dataclasses import dataclass
from math import isfinite

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from .count_tiers import TierPolicy
from .density import soft_local_counts
from .folding_decoder import RadarFoldingDecoder
from .fmcw import SLOW, VELOCITY_STEP
from .metrics import batched_squared_chamfer
from .ptv2_encoder import RadarPTv2Encoder


# Whole upper arms, forearms, thighs, shins, and neck-to-head in SMPL joint order.
LIMB_BONES = ((16, 18), (18, 20), (1, 4), (4, 7),
              (17, 19), (19, 21), (2, 5), (5, 8), (12, 15))
LIMB_REGION_QUERIES = len(LIMB_BONES)
# Preserve the geometry and ordering of checkpoints made before layout versioning.
LEGACY_LIMB_BONES = ((16, 18), (18, 20), (20, 22), (1, 4), (4, 7), (7, 10),
                     (17, 19), (19, 21), (21, 23), (2, 5), (5, 8), (8, 11))
LIMB_REGION_LAYOUTS = ('whole9_v2', 'split12_v1')
LATENT_MODES = ('vq', 'continuous_tokens', 'continuous_vector')


def _segment_distance_squared(points, segments):
    start, end = segments.unbind(-2)
    segment = (end - start).unsqueeze(-3)
    delta = points.unsqueeze(-2) - start.unsqueeze(-3)
    fraction = (delta * segment).sum(-1) / segment.square().sum(-1).clamp_min(1e-8)
    return (delta - fraction.clamp(0, 1)[..., None] * segment).square().sum(-1)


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
    coarse_weight: float = .1
    local_radius_m: float = .15
    density_bandwidth_m: float = .08
    limb_region_queries: bool = False
    limb_region_layout: str = 'whole9_v2'
    limb_region_radius_m: float = .15
    limb_region_weight: float = .25
    latent_mode: str = 'vq'
    vector_dim: int = 1024
    doppler_weight: float = 0.
    doppler_step_mps: float = VELOCITY_STEP

    def __post_init__(self):
        policy = TierPolicy(self.count_levels, self.tier_boundaries)
        object.__setattr__(self, 'count_levels', policy.levels)
        object.__setattr__(self, 'tier_boundaries', policy.boundaries)
        object.__setattr__(self, 'point_depths', tuple(self.point_depths))
        object.__setattr__(self, 'grid_sizes_m', tuple(self.grid_sizes_m))
        sizes = (self.feature_dim, self.window, self.clip_frames, self.width, self.heads,
                 self.point_width, self.point_groups, *self.point_depths, self.neighbours,
                 self.top_slots, self.bottom_slots, self.coarse_points, self.latent_dim,
                 self.top_codes, self.bottom_codes, self.dead_code_steps, self.vector_dim)
        if any(type(value) is not int or value < 1 for value in sizes):
            raise ValueError('codec sizes must be positive integers')
        if self.width % self.heads or self.point_width % self.point_groups:
            raise ValueError('attention widths must be divisible by their head/group counts')
        if (len(self.point_depths) != 3 or len(self.grid_sizes_m) != 3
                or tuple(sorted(set(self.grid_sizes_m))) != self.grid_sizes_m
                or self.bottom_stage not in (1, 2)):
            raise ValueError('PTv2 needs three increasing grid sizes and bottom_stage 1 or 2')
        physical = (*self.grid_sizes_m, self.xyz_scale, self.local_radius_m, self.density_bandwidth_m,
                    self.limb_region_radius_m)
        if any(not isfinite(value) or value <= 0 for value in physical):
            raise ValueError('point scales and radii must be finite and positive')
        if self.context_frames < 0 or 0 < self.context_frames < self.window + self.clip_frames - 1:
            raise ValueError('context_frames must be zero or cover all local condition windows')
        if not 0 <= self.code_decay < 1 or any(not isfinite(value) or value < 0 for value in (
                self.commitment_weight, self.centroid_weight, self.density_weight, self.coarse_weight,
                self.doppler_weight)):
            raise ValueError('invalid codebook decay or loss weights')
        if not isfinite(self.doppler_step_mps) or self.doppler_step_mps <= 0:
            raise ValueError('doppler_step_mps must be finite and positive')
        if self.limb_region_layout not in LIMB_REGION_LAYOUTS:
            raise ValueError('unknown limb region layout')
        if self.latent_mode not in LATENT_MODES:
            raise ValueError('unknown codec latent mode')
        if self.limb_region_queries and self.coarse_points != 32:
            raise ValueError('limb region queries require 32 coarse slots (whole9_v2: 9 regional and 23 free)')
        if not isfinite(self.limb_region_weight) or self.limb_region_weight <= 0:
            raise ValueError('limb region loss weight must be finite and positive')

    @classmethod
    def from_checkpoint(cls, model):
        model = dict(model)
        # Missing fields must retain the original objective on resume/evaluation.
        model.setdefault('coarse_weight', 0.)
        if model.get('limb_region_queries') and 'limb_region_layout' not in model:
            model['limb_region_layout'] = 'split12_v1'
        return cls(**model)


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
        vector_dim = c.vector_dim if c.latent_mode == 'continuous_vector' else None
        self.top_projection = nn.Linear(c.width, c.latent_dim) if vector_dim is None else nn.Identity()
        self.bottom_projection = nn.Linear(c.width, c.latent_dim) if vector_dim is None else nn.Identity()
        self.to_vector = (None if vector_dim is None else
                          nn.Linear((c.top_slots + c.bottom_slots) * c.width, vector_dim, bias=False))
        self.top_book = (EMACodebook(c.top_codes, c.latent_dim, c.code_decay, c.dead_code_steps)
                         if c.latent_mode == 'vq' else None)
        self.bottom_book = (EMACodebook(c.bottom_codes, c.latent_dim, c.code_decay, c.dead_code_steps)
                            if c.latent_mode == 'vq' else None)
        self.condition = _ConditionTokens(c)
        if c.top_context:
            self.top_context_projection = nn.Linear(c.latent_dim if vector_dim is None else c.width, c.width)
            self.top_context_slots = nn.Parameter(torch.randn(c.top_slots, c.width) * .02)
            self.top_context_readout = _QueryReadout(c.bottom_slots, c.width, c.heads)
            self.bottom_fusion = nn.Linear(2 * c.width, c.width)
        legacy_regions = c.limb_region_layout == 'split12_v1'
        bones = LEGACY_LIMB_BONES if legacy_regions else LIMB_BONES
        region_queries = len(bones) * (2 if legacy_regions else 1)
        self.decoder = RadarFoldingDecoder(latent_dim=c.latent_dim, top_slots=c.top_slots,
            bottom_slots=c.bottom_slots, condition_dim=c.width, count_levels=c.count_levels,
            width=c.width, heads=c.heads, coarse_points=c.coarse_points,
            region_queries=region_queries if c.limb_region_queries else 0, vector_dim=vector_dim,
            doppler_bins=SLOW if c.doppler_weight else 0)
        if c.limb_region_queries:
            self.register_buffer('limb_bones', torch.tensor(bones), persistent=False)

    def _limb_regions(self, batch, conditions):
        if not self.config.limb_region_queries:
            return None, None
        # Joint tokens contain a window but are located by its center frame.
        joints = batch['joint_features'][:, :, self.config.window // 2, :, :3].float()
        surface = batch['surface_features'][..., :3].float()
        start = joints[:, :, self.limb_bones[:, 0]]
        end = joints[:, :, self.limb_bones[:, 1]]
        if self.config.limb_region_layout == 'split12_v1':
            midpoint = (start + end) * .5
            half_starts = torch.stack((start, midpoint), dim=-2).flatten(-3, -2)
            half_ends = torch.stack((midpoint, end), dim=-2).flatten(-3, -2)
            segments = torch.stack((half_starts, half_ends), dim=-2)
        else:
            segments = torch.stack((start, end), dim=-2)

        spatial = torch.cat((joints, surface), dim=-2)
        distance_squared = _segment_distance_squared(spatial, segments)
        radius = self.config.limb_region_radius_m / self.config.xyz_scale
        # Apply the bonus only to positioned keys. Motion, global physics and latent keys stay available.
        bias = (4. * (-distance_squared / (2 * radius**2)).exp()).transpose(-1, -2)
        prefix = self.config.window
        return segments, F.pad(bias, (prefix, conditions.shape[-2] - prefix - spatial.shape[-2]))

    def _encode(self, points, mask, presence, conditions):
        levels = self.encoder(points.flatten(0, 1), mask.flatten(0, 1))
        xyz, features, valid = levels[2]
        top = self.top_readout(self.top_tokens(torch.cat((xyz, features), -1)), valid)
        batch, frames = presence.shape
        h_top = self.top_projection(top).unflatten(0, (batch, frames))
        h_top = h_top.masked_fill(~presence[..., None, None], 0)
        z_top, i_top = self.top_book(h_top, presence) if self.top_book is not None else (h_top, None)

        xyz, features, valid = levels[self.config.bottom_stage - 1]
        bottom = self.bottom_readout(self.bottom_tokens(torch.cat((xyz, features), -1)), valid)
        if self.config.top_context:
            top_context = self.top_context_projection(z_top.flatten(0, 1)) + self.top_context_slots
            context = torch.cat((top_context, conditions.flatten(0, 1).mean(1, keepdim=True)), 1)
            bottom = self.bottom_fusion(torch.cat((bottom, self.top_context_readout(context)), -1))
        h_bottom = self.bottom_projection(bottom).unflatten(0, (batch, frames))
        h_bottom = h_bottom.masked_fill(~presence[..., None, None], 0)
        return h_top, h_bottom, z_top, i_top

    def _frame_vector(self, top, bottom):
        return self.to_vector(torch.cat((top.flatten(-2), bottom.flatten(-2)), dim=-1))

    def encode_latent(self, batch):
        """Export a per-frame vector or a pair of top/bottom features before any decoder quantization."""
        presence = batch['mask'].any(-1)
        h_top, h_bottom, _, _ = self._encode(batch['points'], batch['mask'], presence, self.condition(batch))
        return (h_top, h_bottom) if self.to_vector is None else self._frame_vector(h_top, h_bottom)

    def decode_latent(self, latent, batch, presence, *, output_size=None, return_doppler=False):
        """Decode external latents using conditions, budget and presence."""
        if self.to_vector is not None:
            if not isinstance(latent, torch.Tensor):
                raise ValueError('continuous_vector expects a single latent tensor [B,F,vector_dim]')
            z_top, z_bottom = latent, None
        else:
            if not isinstance(latent, tuple) or len(latent) != 2:
                raise ValueError('token decoding expects a pair of top and bottom tensors')
            z_top, z_bottom = latent
            if self.top_book is not None:
                z_top, _ = self.top_book(z_top, presence)
                z_bottom, _ = self.bottom_book(z_bottom, presence)
        conditions = self.condition(batch)
        _, region_bias = self._limb_regions(batch, conditions)
        return self.decoder(z_top, z_bottom, batch['budget'], presence,
                            condition=conditions, output_size=output_size, region_bias=region_bias,
                            return_doppler=return_doppler)

    def doppler_velocity(self, logits, mask, *, generator=None):
        """Return m/s in CSV sign convention, using the mode or sampling with a supplied generator."""
        labels = logits.argmax(-1)
        if generator is not None:
            probabilities = logits[mask].float().softmax(-1)
            if len(probabilities):
                labels[mask] = torch.multinomial(probabilities, 1, generator=generator).squeeze(-1)
        return ((labels - SLOW // 2).float() * self.config.doppler_step_mps).masked_fill(~mask, 0)

    def decode_xyzv(self, latent, conditions, presence, *, output_size=None, generator=None):
        """Decode XYZV with budget and SMPL/radar conditions, independent of training targets."""
        points, mask, logits = self.decode_latent(
            latent, conditions, presence, output_size=output_size, return_doppler=True)
        velocity = self.doppler_velocity(logits, mask, generator=generator)
        return torch.cat((points, velocity[..., None]), dim=-1), mask

    def encode_prequant(self, batch):
        """Export the two-level features without updating the codebooks."""
        if self.to_vector is not None:
            raise ValueError('use encode_latent for continuous_vector')
        return self.encode_latent(batch)

    def decode_prequant(self, h_top, h_bottom, batch, presence, *, output_size=None):
        """Decode external two-level features, quantizing for VQ checkpoints."""
        return self.decode_latent((h_top, h_bottom), batch, presence, output_size=output_size)

    def forward(self, batch):
        points, mask = batch['points'], batch['mask']
        counts = mask.sum(-1)
        presence = counts > 0
        conditions = self.condition(batch)
        h_top, h_bottom, z_top, i_top = self._encode(points, mask, presence, conditions)
        if self.bottom_book is not None:
            z_bottom, i_bottom = self.bottom_book(h_bottom, presence)
        elif self.to_vector is not None:
            z_top, z_bottom = self._frame_vector(h_top, h_bottom), None
        else:
            z_bottom = h_bottom
        regions, region_bias = self._limb_regions(batch, conditions)
        c = self.config
        reconstructed, output_mask, region_details, coarse_details, *extras = self.decoder(
            z_top, z_bottom, batch['budget'], presence, condition=conditions,
            output_size=points.shape[-2], region_bias=region_bias,
            return_region_details=True, return_coarse_details=True, return_doppler=bool(c.doppler_weight))
        coarse_points, coarse_mask = coarse_details
        if not torch.equal(output_mask.sum(-1), counts):
            raise ValueError('each nonempty input frame must match its V5 clip budget')
        losses = self._reconstruction_losses(reconstructed, output_mask, points, mask, presence,
                                             batch['surface_features'][..., :3])
        losses['reconstruction'] = (losses['chamfer'] + c.centroid_weight * losses['centroid']
                                    + c.density_weight * losses['density'])
        losses['loss'] = losses['reconstruction']
        if self.top_book is not None:
            for name, hidden, quantized in (('top', h_top, z_top), ('bottom', h_bottom, z_bottom)):
                error = (hidden.float() - quantized.detach().float()).square().mean((-1, -2))
                losses[f'commit_{name}'] = error.sum() / presence.sum().clamp_min(1)
            losses['loss'] = losses['loss'] + c.commitment_weight * (losses['commit_top'] + losses['commit_bottom'])
        losses['coarse_chamfer'] = coarse_points.sum() * 0
        if c.coarse_weight and bool(presence.any()):
            losses['coarse_chamfer'] = batched_squared_chamfer(
                coarse_points[presence].float(), points[presence].detach().float().masked_fill(~mask[presence][..., None], 0),
                coarse_mask[presence], mask[presence]).mean()
        losses['loss'] = losses['loss'] + c.coarse_weight * losses['coarse_chamfer']
        result = dict(points=reconstructed, mask=output_mask, losses=losses,
                      coarse_points=coarse_points, coarse_mask=coarse_mask)
        if c.doppler_weight:
            doppler_logits, = extras
            if 'velocity' not in batch or batch['velocity'].shape != mask.shape:
                raise ValueError('Doppler supervision requires measured velocity paired with each XYZ row')
            losses['doppler_nll'] = self._doppler_nll(
                doppler_logits, reconstructed, output_mask, points, mask, presence, batch['velocity'])
            losses['loss'] = losses['loss'] + c.doppler_weight * losses['doppler_nll']
            result['doppler_logits'] = doppler_logits
            result['velocity'] = self.doppler_velocity(doppler_logits, output_mask)
        if self.top_book is not None:
            result.update(h_top=h_top, h_bottom=h_bottom, i_top=i_top, i_bottom=i_bottom)
        if region_details is not None:
            regional = self._limb_losses(region_details, regions, points, mask, presence)
            losses.update(regional)
            losses['loss'] = losses['loss'] + c.limb_region_weight * sum(regional.values())
            logits, _, centers, _ = region_details
            result['region_counts'] = logits.argmax(-1).unflatten(0, presence.shape).masked_fill(~presence[..., None], 0)
            result['region_centers'] = centers.unflatten(0, presence.shape).masked_fill(~presence[..., None, None], 0)
        return result

    def _doppler_nll(self, logits, predicted, pred_mask, reference, ref_mask, presence, velocity):
        """Supervise a local velocity distribution through soft, bidirectional XYZ matches."""
        if not bool(presence.any()):
            return logits.float().sum() * 0
        pred_mask, ref_mask = pred_mask[presence], ref_mask[presence]
        velocity = velocity[presence].float().masked_fill(~ref_mask, 0)
        bins = (velocity / self.config.doppler_step_mps).round() + SLOW // 2
        if not bool((torch.isfinite(bins) & (bins >= 0) & (bins < SLOW)).all()):
            raise ValueError('Measured V is outside the Doppler grid; verify CSV units and doppler_step_mps')
        bins = bins.long()

        # Distances are in meters. Assignment contributes no gradients to XYZ.
        predicted = predicted[presence].detach().float()
        reference = reference[presence].detach().float().masked_fill(~ref_mask[..., None], 0)
        distances = torch.cdist(predicted, reference) * self.config.xyz_scale
        match_scores = -0.5 * (distances / .03).square()
        log_probs = F.log_softmax(logits[presence].float(), dim=-1)
        pair_nll = -log_probs.gather(-1, bins[:, None].expand(-1, predicted.shape[1], -1))
        pred_weights = match_scores.masked_fill(~ref_mask[:, None], -torch.inf).softmax(-1)
        ref_weights = match_scores.masked_fill(~pred_mask[..., None], -torch.inf).softmax(-2)
        pred_nll = (pred_weights * pair_nll).sum(-1)
        ref_nll = (ref_weights * pair_nll).sum(-2)
        pred_mean = pred_nll.masked_fill(~pred_mask, 0).sum(-1) / pred_mask.sum(-1)
        ref_mean = ref_nll.masked_fill(~ref_mask, 0).sum(-1) / ref_mask.sum(-1)
        return 0.5 * (pred_mean + ref_mean).mean()

    def _limb_losses(self, details, segments, points, mask, presence):
        logits, candidates, centers, limit = details
        zero = candidates.sum() * 0
        losses = dict(region_count=logits[..., 0].sum() * 0, region_geometry=zero, region_center=zero)
        if not bool(presence.any()):
            return losses
        valid_frames = presence.flatten()
        targets = points[presence].detach().float()
        distance_squared, nearest = _segment_distance_squared(targets, segments[presence].detach()).min(-1)
        region_ids = torch.arange(self.decoder.region_queries, device=targets.device)
        region = nearest[:, None] == region_ids[None, :, None]
        radius = self.config.limb_region_radius_m / self.config.xyz_scale
        region = region & (mask[presence] & (distance_squared <= radius**2))[:, None]
        counts = torch.minimum(region.sum(-1), limit[valid_frames, None])
        losses['region_count'] = F.cross_entropy(logits[valid_frames].flatten(0, 1), counts.flatten())

        # Use the labeled slots for geometric supervision even when the count head misses a region.
        frame, joint = (counts > 0).nonzero(as_tuple=True)
        if frame.numel() == 0:
            return losses
        slots = self.decoder.region_slots < counts[frame, joint, None]
        local_mask = region[frame, joint]
        local_targets = targets[frame]
        local_cd = batched_squared_chamfer(candidates[valid_frames][frame, joint].float(), local_targets,
                                            slots, local_mask)
        centroid = local_targets.masked_fill(~local_mask[..., None], 0).sum(1) / local_mask.sum(1, keepdim=True)
        losses['region_geometry'] = local_cd.mean()
        losses['region_center'] = (centers[valid_frames][frame, joint].float() - centroid).square().mean()
        return losses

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
        if not self.training or self.top_book is None:
            return
        self.top_book.update(output['h_top'], output['i_top'])
        self.bottom_book.update(output['h_bottom'], output['i_bottom'])
