"""Joint clip diffusion with temporal exchange between ISAB summary slots.

Physical time is the F axis, diffusion time is one scalar per clip. Points
remain unordered within each frame; no cross-frame point identity is assumed.
"""
from dataclasses import dataclass, fields

import torch
from torch import nn
from torch.nn import functional as F

from .count_tiers import TierPolicy
from .density import hard_local_counts, soft_local_counts
from .model_v2 import _InducedGeometryBlock
from .model_v3 import LOCAL_LOSS_WEIGHTS
from .model_v4 import ModelConfigV4, SingleFrameGeneratorV4


@dataclass(frozen=True)
class ModelConfigV5(ModelConfigV4):
    architecture: str = 'radar_temporal_v5'
    max_points: int = 256
    clip_frames: int = 6
    count_levels: tuple[int, ...] = (32, 64, 128, 256)
    tier_boundaries: tuple[float, ...] | None = None
    temporal_attention: bool = True
    # Zero preserves the original V5 checkpoint structure. New training runs
    # select 30 explicitly in train_v5; old checkpoints remain loadable.
    context_frames: int = 0

    def __post_init__(self):
        if self.architecture != 'radar_temporal_v5':
            raise ValueError('architecture must be radar_temporal_v5')
        values = {f.name: getattr(self, f.name) for f in fields(ModelConfigV4)}
        values['architecture'] = 'radar_visibility_v4'
        ModelConfigV4(**values)
        policy = TierPolicy(self.count_levels, self.tier_boundaries)
        object.__setattr__(self, 'count_levels', policy.levels)
        object.__setattr__(self, 'tier_boundaries', policy.boundaries)
        if self.max_points != max(policy.levels):
            raise ValueError('V5 max_points must equal the largest count level')
        if type(self.clip_frames) is not int or self.clip_frames < 1:
            raise ValueError('clip_frames must be positive')
        if type(self.temporal_attention) is not bool:
            raise TypeError('temporal_attention must be bool')
        if (type(self.context_frames) is not int or self.context_frames < 0
                or 0 < self.context_frames < self.window+self.clip_frames-1):
            raise ValueError('context_frames must be 0 or cover the union of per-frame condition windows')
        if self.local_geometry:
            raise ValueError('V5 currently supports the standard ISAB spatial branch only')


class _TemporalGeometryBlock(_InducedGeometryBlock):
    def __init__(self, config):
        super().__init__(config.width, config.heads, config.inducing, config.geometry_bias)
        self.frames = config.clip_frames
        self.temporal_enabled = config.temporal_attention
        if self.temporal_enabled:
            self.temporal_attention = nn.MultiheadAttention(config.width, config.heads, batch_first=True)
            self.temporal_norm = nn.LayerNorm(config.width)
            self.relative_bias = nn.Parameter(torch.zeros(config.heads, 2*self.frames-1))
            positions = torch.arange(self.frames)
            self.register_buffer('relative_index', positions[None, :] - positions[:, None] + self.frames-1,
                                 persistent=False)

    def mix_summaries(self, summary, frame_valid):
        bf, slots, width = summary.shape
        f = self.frames
        batch = bf // f
        values = summary.reshape(batch, f, slots, width).permute(0, 2, 1, 3).reshape(batch*slots, f, width)
        valid = frame_valid.reshape(batch, f)[:, None].expand(-1, slots, -1).reshape(batch*slots, f)
        safe = valid.clone()
        safe[~safe.any(1), 0] = True
        bias = self.relative_bias[:, self.relative_index].unsqueeze(0).expand(batch*slots, -1, -1, -1)
        bias = bias.masked_fill(~safe[:, None, None, :], float('-inf'))
        normalized = self.temporal_norm(values)
        mixed, _ = self.temporal_attention(normalized, normalized, normalized,
            attn_mask=bias.reshape(batch*slots*self.heads, f, f), need_weights=False)
        values = (values + mixed).masked_fill(~valid[..., None], 0)
        return values.reshape(batch, slots, f, width).permute(0, 2, 1, 3).reshape(bf, slots, width)

    def forward(self, points, mask, condition, geometry_tokens, anchors, noisy_points, alpha_bar):
        if not self.temporal_enabled:
            return super().forward(points, mask, condition, geometry_tokens, anchors, noisy_points, alpha_bar)
        batch, n_points, _ = points.shape
        if n_points == 0:
            return points
        empty = ~mask.any(1)
        safe_points = points.masked_fill(~mask[..., None], 0)
        scale, shift = self.condition_film(condition).chunk(2, -1)

        def conditioned(norm, x):
            return norm(x) * (1 + scale[:, None]) + shift[:, None]

        queries = conditioned(self.point_norm, safe_points)
        key_mask = ~mask
        key_mask = key_mask.clone()
        key_mask[empty, 0] = False
        inducing = self.inducing_tokens[None].expand(batch, -1, -1)
        update, _ = self.point_to_inducing(inducing, queries, queries,
                                         key_padding_mask=key_mask, need_weights=False)
        summary = self.inducing_norm(inducing + update).masked_fill(empty[:, None, None], 0)
        # The temporal branch reads the current noisy state, before point readback.
        summary = self.mix_summaries(summary, ~empty)
        update, _ = self.inducing_to_point(queries, summary, summary, need_weights=False)
        points = (safe_points + update).masked_fill(~mask[..., None], 0)
        update, _ = self.cross_attention(conditioned(self.cross_norm, points), geometry_tokens,
            geometry_tokens, attn_mask=self._geometry_attention_bias(noisy_points, anchors, alpha_bar),
            need_weights=False)
        points = (points + update).masked_fill(~mask[..., None], 0)
        return (points + self.ffn(self.ffn_norm(points))).masked_fill(~mask[..., None], 0)


class TemporalGeneratorV5(SingleFrameGeneratorV4):
    def __init__(self, config):
        super().__init__(config)
        blocks = nn.ModuleList(_TemporalGeometryBlock(config) for _ in range(config.blocks))
        for target, source in zip(blocks, self.set_blocks):
            target.load_state_dict(source.state_dict(), strict=False)
        self.set_blocks = blocks
        self.count_head = nn.Sequential(nn.Linear(config.width, config.width), nn.SiLU(),
                                        nn.Linear(config.width, len(config.count_levels)))
        self.presence_head = nn.Linear(config.width, 1)
        self.center_projection = nn.Linear(3, config.width, bias=False)
        if config.context_frames:
            self.context_attention = nn.MultiheadAttention(config.width, config.heads, batch_first=True)
            self.context_norm = nn.LayerNorm(config.width)
            self.context_relative_bias = nn.Parameter(torch.zeros(config.heads, 2*config.context_frames-1))
            target = (config.context_frames-config.clip_frames)//2 + torch.arange(config.clip_frames)
            relative = torch.arange(config.context_frames)[None]-target[:, None]+config.context_frames-1
            self.register_buffer('context_relative_index', relative, persistent=False)

    def initialize_spatial(self, source):
        """Warm start compatible V4 spatial weights; never resume its optimizer."""
        if source.config.architecture != 'radar_visibility_v4':
            raise ValueError('spatial initialization requires a V4 model')
        own = self.state_dict()
        copied, skipped = {}, []
        for name, value in source.state_dict().items():
            if (name.startswith('count_head.') or name in ('betas', 'alphas', 'alpha_bars')
                    or name not in own):
                skipped.append(name)
            elif name == 'count_embedding.weight' and value.shape[1] == own[name].shape[1]:
                copy = own[name].clone()
                n = min(len(copy), len(value))
                copy[:n] = value[:n]
                copied[name] = copy
            elif own[name].shape == value.shape:
                copied[name] = value
            else:
                raise ValueError(f'incompatible V4 spatial shape: {name}')
        self.load_state_dict(copied, strict=False)
        return dict(copied=sorted(copied), skipped=skipped)

    def _clip_condition(self, features, *, center, context_features=None, context_center=None, **kwargs):
        if (features.ndim != 4 or features.shape[1:3] != (self.config.clip_frames, self.config.window)):
            raise ValueError('features must have shape [B,F,W,D] matching V5 config')
        b, f = features.shape[:2]
        if (not isinstance(center, torch.Tensor) or center.shape != (b, f, 3) or center.device != features.device
                or not center.is_floating_point() or not bool(torch.isfinite(center).all())):
            raise ValueError('center must be finite SMPL Th [B,F,3] on the condition device')
        flat_kwargs = {}
        for key, value in kwargs.items():
            if value.shape[:2] != (b, f):
                raise ValueError(f'{key} must have clip axes [B,F,...]')
            flat_kwargs[key] = value.flatten(0, 1)
        condition = super()._prepare_condition(features.flatten(0, 1), **flat_kwargs)
        # Explicit known motion, never a target-cloud centroid. XYZ and anchors
        # remain relative to each frame's own Th, restored by the caller.
        displacement = (center - center[:, :1]) / self.config.xyz_scale
        condition.global_feature = condition.global_feature + self.center_projection(displacement.flatten(0, 1))
        if self.config.context_frames:
            length = self.config.context_frames
            for name, value, shape in (
                ('context_features', context_features, (b, length, self.config.feature_dim)),
                ('context_center', context_center, (b, length, 3)),
            ):
                if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                        or not value.is_floating_point() or value.device != features.device
                        or not bool(torch.isfinite(value).all())):
                    raise ValueError(f'{name} must be a finite floating tensor {shape} on the condition device')
            offset = (length-f)//2
            if not torch.allclose(context_center[:, offset:offset+f], center, rtol=0, atol=1e-5):
                raise ValueError('context_center must align with the clip target centers')
            context_input = context_features
            if self.config.drop_absolute_translation and self.config.feature_dim == 173:
                context_input = context_features.clone()
                context_input[..., 160:163] = 0
            # Reuse the existing SMPL encoder, retaining all C token outputs.
            # This branch runs once per clip, outside the reverse-diffusion loop.
            tokens, _ = self.condition_encoder(context_input)
            relative_center = (context_center-center[:, :1])/self.config.xyz_scale
            tokens = tokens + self.center_projection(relative_center)
            query = condition.global_feature.reshape(b, f, -1)
            bias = self.context_relative_bias[:, self.context_relative_index]
            bias = bias[None].expand(b, -1, -1, -1).reshape(b*self.config.heads, f, length)
            normalized_tokens = self.context_norm(tokens)
            update, _ = self.context_attention(self.context_norm(query), normalized_tokens,
                                               normalized_tokens, attn_mask=bias, need_weights=False)
            update = update.flatten(0, 1)
            condition.global_feature = condition.global_feature + update
            condition.count_feature = condition.count_feature + update
        elif context_features is not None or context_center is not None:
            raise ValueError('this checkpoint has no shared context branch; use a context-enabled V5 checkpoint')
        return condition

    def _decisions(self, condition, batch):
        frame_features = condition.count_feature.reshape(batch, self.config.clip_frames, -1)
        return self.count_head(frame_features.mean(1)), self.presence_head(frame_features).squeeze(-1)

    def count_logits(self, features, *, center, **kwargs):
        condition = self._clip_condition(features, center=center, **kwargs)
        return self._decisions(condition, len(features))[0]

    def predict_v(self, noisy, diffusion_t, features, counts, mask, *, center, **kwargs):
        condition = self._clip_condition(features, center=center, **kwargs)
        return self._clip_v(noisy, diffusion_t, condition, counts, mask)

    def _clip_v(self, noisy, diffusion_t, condition, counts, mask):
        b, f = counts.shape
        if noisy.ndim != 4 or noisy.shape[:2] != (b, f) or f != self.config.clip_frames:
            raise ValueError('points/counts must have matching [B,F,...] axes')
        if diffusion_t.shape != (b,):
            raise ValueError('one shared diffusion timestep per clip is required')
        v = super()._predict_v_from_condition(noisy.flatten(0, 1), diffusion_t.repeat_interleave(f),
            condition, counts.flatten(), mask.flatten(0, 1))
        return v.reshape_as(noisy)

    def loss(self, features, points, mask, counts, *, tier, tier_valid, center,
             generator=None, **kwargs):
        condition = self._clip_condition(features, center=center, **kwargs)
        b, frames = features.shape[:2]
        flat = points.flatten(0, 1)
        n, m = self._validate_set(flat, counts.flatten(), mask.flatten(0, 1), b*frames)
        if counts.shape != (b, frames) or tier.shape != (b,) or tier_valid.shape != (b,):
            raise ValueError('invalid clip target shapes')
        levels = torch.tensor(self.config.count_levels, device=counts.device)
        if tier.dtype != torch.long or bool(((tier < 0) | (tier >= len(levels))).any()):
            raise ValueError('invalid tier labels')
        if not torch.equal(tier_valid.bool(), (counts > 0).any(1)):
            raise ValueError('tier_valid must identify clips containing nonempty frames')
        if bool(((counts != 0) & (counts != levels[tier, None])).any()):
            raise ValueError('nonempty targets must equal the selected canonical clip budget')
        flat = flat.masked_fill(~m[..., None], 0)
        logits, presence = self._decisions(condition, b)
        tier_loss = (F.cross_entropy(logits[tier_valid], tier[tier_valid]) if bool(tier_valid.any())
                     else logits.sum()*0)
        presence_loss = F.binary_cross_entropy_with_logits(presence, (counts > 0).to(presence.dtype))
        anchors = condition.anchor_positions[:, self.config.joints:].detach()
        radius = self.config.local_radius_m / self.config.xyz_scale
        bandwidth = self.config.density_bandwidth_m / self.config.xyz_scale
        targets = hard_local_counts(flat.detach(), m, anchors, radius)
        occupied = targets > 0
        occupancy_loss = F.binary_cross_entropy_with_logits(condition.occupancy_logits, occupied.to(flat.dtype))
        mu, r = (condition.positive_mean-1).clamp_min(1e-6), condition.dispersion
        y = (targets-1).clamp_min(0)
        log_prob = (torch.lgamma(y+r)-torch.lgamma(r)-torch.lgamma(y+1)
                    + r*(r.log()-(r+mu).log()) + y*(mu.log()-(r+mu).log()))
        local_count_loss = (-(log_prob*occupied).sum(1)/occupied.sum(1).clamp_min(1)).mean()
        t = self._randint(self.config.diffusion_steps, (b,), flat.device, generator)
        epsilon = self._randn(tuple(points.shape), flat.device, flat.dtype, generator).flatten(0, 1)
        epsilon = epsilon.masked_fill(~m[..., None], 0)
        abar = self.alpha_bars[t].repeat_interleave(frames).to(flat).reshape(-1, 1, 1)
        noisy = (abar.sqrt()*flat + (1-abar).sqrt()*epsilon).masked_fill(~m[..., None], 0)
        v = self._clip_v(noisy.reshape_as(points), t, condition, counts, mask).flatten(0, 1)
        x0, eps = self.v_to_x0_epsilon(noisy, v, abar)
        x0 = x0.masked_fill(~m[..., None], 0)
        nonempty = n > 0

        def nonempty_mean(values):
            return values[nonempty].mean() if bool(nonempty.any()) else values.sum()*0

        def mse(error):
            return nonempty_mean(error.square().masked_fill(~m[..., None], 0).sum((1, 2))/(n.clamp_min(1)*3))

        v_loss = mse(v-self.v_target(flat, epsilon, abar))
        centroid_loss = nonempty_mean(((x0.sum(1)-flat.sum(1))/n.clamp_min(1)[:, None]).square().mean(1))
        reference = soft_local_counts(flat.detach(), m, anchors, radius, bandwidth)
        predicted = soft_local_counts(x0, m, anchors, radius, bandwidth)
        density_loss = nonempty_mean(F.smooth_l1_loss(torch.log1p(predicted), torch.log1p(reference),
                                      reduction='none').mean(1)*abar.flatten())
        mass = condition.intensity / condition.intensity.sum(1, keepdim=True).clamp_min(1e-6)
        target_mass = targets / n.clamp_min(1)[:, None]
        result = dict(tier_loss=tier_loss, presence_loss=presence_loss, diffusion_loss=v_loss,
                      epsilon_mse=mse(eps-epsilon), centroid_loss=centroid_loss,
                      occupancy_loss=occupancy_loss, local_count_loss=local_count_loss, density_loss=density_loss,
                      local_allocation_tv=nonempty_mean(.5*(mass-target_mass).abs().sum(1)))
        result['loss'] = (tier_loss + presence_loss + v_loss + self.config.centroid_weight*centroid_loss
                         + sum(getattr(self.config, weight)*result[key] for key, weight in LOCAL_LOSS_WEIGHTS.items()))
        return result

    @torch.no_grad()
    def sample(self, features, *, center, steps=50, generator=None, tier=None,
               presence=None, decision='sample', initial_noise=None, **kwargs):
        if type(steps) is not int or not 1 <= steps <= self.config.diffusion_steps:
            raise ValueError('steps must be in [1,diffusion_steps]')
        if decision not in ('sample', 'mode'):
            raise ValueError('decision must be sample or mode')
        condition = self._clip_condition(features, center=center, **kwargs)
        b, f = features.shape[:2]
        logits, presence_logits = self._decisions(condition, b)
        probabilities = logits.softmax(-1)
        rng_device = features.device if generator is None else torch.device(generator.device)
        if tier is None:
            tier = (probabilities.argmax(-1) if decision == 'mode' else torch.multinomial(
                probabilities.to(rng_device), 1, generator=generator).squeeze(-1).to(features.device))
        if tier.shape != (b,) or tier.dtype != torch.long or bool(((tier < 0) | (tier >= len(self.config.count_levels))).any()):
            raise ValueError('tier must be valid integer class indices [B]')
        tier = tier.to(features.device)
        if presence is None:
            if decision == 'mode':
                presence = presence_logits >= 0
            else:
                uniform = torch.rand((b, f), device=rng_device, generator=generator).to(features.device)
                presence = uniform < presence_logits.sigmoid()
        if presence.shape != (b, f) or presence.dtype != torch.bool:
            raise ValueError('presence must be boolean [B,F]')
        presence = presence.to(features.device)
        levels = torch.tensor(self.config.count_levels, device=features.device)
        counts = levels[tier, None] * presence.long()
        size = int(counts.max())
        mask = torch.arange(size, device=features.device)[None, None] < counts[..., None]
        if initial_noise is None:
            points = self._randn((b, f, size, 3), features.device, features.dtype, generator)
        else:
            if (initial_noise.shape != (b, f, size, 3) or not initial_noise.is_floating_point()
                    or not bool(torch.isfinite(initial_noise).all())):
                raise ValueError('initial_noise must be finite [B,F,max_count,3]')
            points = initial_noise.to(features)
        points = points.masked_fill(~mask[..., None], 0)
        times = torch.linspace(self.config.diffusion_steps-1, 0, steps).round().long().tolist()
        if size:
            for i, time in enumerate(times):
                t = torch.full((b,), time, dtype=torch.long, device=features.device)
                v = self._clip_v(points, t, condition, counts, mask)
                x0, epsilon = self.v_to_x0_epsilon(points, v, self.alpha_bars[time].to(points))
                if i+1 < len(times):
                    abar = self.alpha_bars[times[i+1]].to(points)
                    points = abar.sqrt()*x0 + (1-abar).sqrt()*epsilon
                else:
                    points = x0
                points = points.masked_fill(~mask[..., None], 0)
        return dict(points=points, mask=mask, counts=counts, tier=tier, tier_logits=logits,
                    tier_probabilities=probabilities, presence_probability=presence_logits.sigmoid())
