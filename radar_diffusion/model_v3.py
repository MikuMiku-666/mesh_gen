"""Motion-prior local detection and density supervision for radar diffusion.

V2's set diffusion, count sampling and coordinates are retained. Local regions
are geometric statistics, not identities of electromagnetic scatterers.
"""
from dataclasses import dataclass, fields
import math

import torch
from torch import nn
from torch.nn import functional as F

from .density import hard_local_counts, soft_local_counts
from .model_v2 import ModelConfigV2, SingleFrameGeneratorV2, _EncodedCondition


LOCAL_LOSS_WEIGHTS = {
    'occupancy_loss': 'occupancy_weight',
    'local_count_loss': 'local_count_weight',
    'density_loss': 'density_weight',
}
LOCAL_METRIC_KEYS = ('occupancy_brier', 'local_positive_count_mae', 'unmatched_point_fraction')


@dataclass(frozen=True)
class ModelConfigV3(ModelConfigV2):
    architecture: str = 'radar_density_v3'
    surface_dim: int = 22
    xyz_scale: float = 1.0
    local_radius_m: float = 0.15
    density_bandwidth_m: float = 0.08
    radial_threshold_mps: float = 0.1
    radial_transition_mps: float = 0.05
    motion_prior: bool = True
    density_conditioning: bool = True
    occupancy_weight: float = 0.1
    local_count_weight: float = 0.05
    density_weight: float = 0.1

    def __post_init__(self):
        if self.architecture != 'radar_density_v3':
            raise ValueError('architecture must be radar_density_v3')
        base = {f.name: getattr(self, f.name) for f in fields(ModelConfigV2)}
        base['architecture'] = 'radar_geometry_v2'
        ModelConfigV2(**base)
        if self.surface_dim != 22:
            raise ValueError('V3 requires the 22D surface-velocity cache/condition')
        for name in ('xyz_scale', 'local_radius_m', 'density_bandwidth_m',
                     'radial_threshold_mps', 'radial_transition_mps'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in LOCAL_LOSS_WEIGHTS.values():
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')


@dataclass
class _DensityCondition(_EncodedCondition):
    occupancy_logits: torch.Tensor
    positive_mean: torch.Tensor
    dispersion: torch.Tensor
    intensity: torch.Tensor


class SingleFrameGeneratorV3(SingleFrameGeneratorV2):
    def __init__(self, config: ModelConfigV3):
        super().__init__(config)
        width = config.width
        # Per-surface heads share motion/shape context, preserving point-set symmetry.
        self.local_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.background_head = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
        self.density_projection = nn.Linear(3, width)
        self.density_count_projection = nn.Linear(3, width)
        self.threshold_raw = nn.Parameter(torch.tensor(math.log(math.expm1(config.radial_threshold_mps))))
        self.transition_raw = nn.Parameter(torch.tensor(math.log(math.expm1(config.radial_transition_mps))))
        # Start with the geometric prior and unit-scale positive count model.
        nn.init.zeros_(self.local_head[-1].weight)
        nn.init.zeros_(self.local_head[-1].bias)

    def motion_probability(self, radial_velocity):
        """Soft, sign-symmetric detection prior, with train-calibrated threshold.

        A nonzero floor and ceiling keep this a correctable prior, not a mask.
        Both approach and recession can be detectable. No density monotonicity
        is imposed on the separate positive-count head.
        """
        threshold = F.softplus(self.threshold_raw)
        transition = F.softplus(self.transition_raw) + 1e-4
        return 0.05 + 0.9 * torch.sigmoid((radial_velocity.abs() - threshold) / transition)

    def _base_condition(self, features, joint_features, surface_features, **condition_kwargs):
        return super()._prepare_condition(features, joint_features, surface_features, **condition_kwargs)

    def _prepare_condition(self, features, joint_features, surface_features, **condition_kwargs):
        base = self._base_condition(features, joint_features, surface_features, **condition_kwargs)
        params = self.local_head(base.surface_tokens + base.global_feature[:, None])
        local_logits = params[..., 0]
        if self.config.motion_prior:
            prior = self.motion_probability(surface_features[..., 21])
            local_logits = local_logits + torch.logit(prior)
        background = self.background_head(base.global_feature)
        logits = torch.cat((local_logits, background[:, :1]), dim=1)
        raw_mean = torch.cat((params[..., 1], background[:, 1:2]), dim=1)
        raw_dispersion = torch.cat((params[..., 2], background[:, 2:3]), dim=1)
        # Hurdle model: K=0 with 1-p; otherwise K=1+NegativeBinomial(mu,r).
        positive_mean = 1 + F.softplus(raw_mean)
        dispersion = F.softplus(raw_dispersion) + 1e-3
        probability = logits.sigmoid()
        intensity = probability * positive_mean
        density_features = torch.stack((probability, positive_mean.log(), torch.log1p(intensity)), dim=-1)
        geometry_tokens = base.geometry_tokens
        global_feature, count_feature = base.global_feature, base.count_feature
        if self.config.density_conditioning:
            surface_tokens = base.surface_tokens + self.density_projection(density_features[:, :-1])
            geometry_tokens = torch.cat((base.joint_tokens, surface_tokens), dim=1)
            summary = self.density_count_projection(density_features.mean(dim=1))
            global_feature = global_feature + summary
            count_feature = count_feature + summary
        return _DensityCondition(
            global_feature, base.joint_tokens, base.surface_tokens, geometry_tokens,
            base.anchor_positions, count_feature, logits, positive_mean, dispersion, intensity)

    def local_statistics(self, features, *, joint_features=None, surface_features=None, **condition_kwargs):
        """Inference diagnostic, computed exclusively from SMPL/sensor conditions.

        Last region is unmatched/background; local means are auxiliary marginal
        estimates, not independent sampled counts or a replacement of p(N|C).
        """
        c = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        return dict(occupancy_probability=c.occupancy_logits.sigmoid(),
                    positive_count_mean=c.positive_mean, expected_local_count=c.intensity)

    def loss(self, features, points, mask, counts, *, generator=None,
             joint_features=None, surface_features=None, **condition_kwargs):
        condition = self._prepare_condition(features, joint_features, surface_features, **condition_kwargs)
        batch = features.shape[0]
        counts, mask = self._validate_set(points, counts, mask, batch)
        points = points.masked_fill(~mask.unsqueeze(-1), 0)
        anchors = condition.anchor_positions[:, self.config.joints:].detach()
        radius = self.config.local_radius_m / self.config.xyz_scale
        bandwidth = self.config.density_bandwidth_m / self.config.xyz_scale
        targets = hard_local_counts(points.detach(), mask, anchors, radius)
        occupied = targets > 0
        occupancy_loss = F.binary_cross_entropy_with_logits(condition.occupancy_logits, occupied.to(points.dtype))
        mu = (condition.positive_mean - 1).clamp_min(1e-6)
        r = condition.dispersion
        y = (targets - 1).clamp_min(0)
        # Stable NB log probability, conditioned on the positive branch.
        log_prob = (torch.lgamma(y + r) - torch.lgamma(r) - torch.lgamma(y + 1)
                    + r * (r.log() - (r + mu).log())
                    + y * (mu.log() - (r + mu).log()))
        per_frame = -(log_prob * occupied).sum(1) / occupied.sum(1).clamp_min(1)
        local_count_loss = per_frame.mean()
        count_loss = F.cross_entropy(self.count_head(condition.count_feature), counts)
        zero = condition.intensity.sum() * 0
        v_loss = epsilon_mse = centroid_loss = density_loss = zero
        nonempty = counts > 0
        if points.shape[1] and bool(nonempty.any()):
            t = self._randint(self.config.diffusion_steps, (batch,), points.device, generator)
            epsilon = self._randn(tuple(points.shape), points.device, points.dtype, generator)
            epsilon = epsilon.masked_fill(~mask.unsqueeze(-1), 0)
            alpha_bar = self.alpha_bars[t].to(points.dtype).view(batch, 1, 1)
            a, b = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
            noisy = (a * points + b * epsilon).masked_fill(~mask.unsqueeze(-1), 0)
            v = self._predict_v_from_condition(noisy, t, condition, counts, mask)
            x0, eps = self.v_to_x0_epsilon(noisy, v, alpha_bar)
            x0 = x0.masked_fill(~mask.unsqueeze(-1), 0)
            denominator = counts.clamp_min(1).to(points.dtype) * 3
            def masked_mse(error):
                per_sample = error.square().masked_fill(~mask.unsqueeze(-1), 0).sum((1, 2)) / denominator
                return per_sample[nonempty].mean()
            v_loss = masked_mse(v - self.v_target(points, epsilon, alpha_bar))
            epsilon_mse = masked_mse(eps - epsilon)
            predicted_centroid = x0.sum(1) / counts.clamp_min(1)[:, None]
            target_centroid = points.masked_fill(~mask.unsqueeze(-1), 0).sum(1) / counts.clamp_min(1)[:, None]
            centroid_loss = (predicted_centroid - target_centroid).square().mean(1)[nonempty].mean()
            if self.config.density_weight:
                # Same differentiable partition on GT and x0; unmatched mass
                # is retained. Signal weighting avoids forcing spatial
                # assignments on nearly pure-noise denoising tasks.
                reference = soft_local_counts(points.detach(), mask, anchors, radius, bandwidth)
                predicted = soft_local_counts(x0, mask, anchors, radius, bandwidth)
                local_error = F.smooth_l1_loss(torch.log1p(predicted), torch.log1p(reference), reduction='none').mean(1)
                density_loss = (local_error * alpha_bar.flatten())[nonempty].mean()
        result = dict(count_loss=count_loss, diffusion_loss=v_loss, epsilon_mse=epsilon_mse,
                      v_prediction_loss=v_loss, centroid_loss=centroid_loss,
                      occupancy_loss=occupancy_loss, local_count_loss=local_count_loss,
                      density_loss=density_loss)
        result['occupancy_brier'] = (condition.occupancy_logits.sigmoid() - occupied.to(points.dtype)).square().mean()
        result['local_positive_count_mae'] = (((condition.positive_mean - targets).abs() * occupied).sum(1)
                                               / occupied.sum(1).clamp_min(1)).mean()
        result['unmatched_point_fraction'] = (targets[:, -1] / counts.clamp_min(1)).mean()
        result['loss'] = (count_loss + v_loss + self.config.centroid_weight * centroid_loss
                          + sum(getattr(self.config, weight) * result[key]
                                for key, weight in LOCAL_LOSS_WEIGHTS.items()))
        return result
