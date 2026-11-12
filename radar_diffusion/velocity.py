"""Conditional measured-velocity generation on top of a frozen V3 XYZ model."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .train import load_checkpoint_file


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class VelocityConfig:
    width: int
    xyz_scale: float
    components: int = 3
    heads: int = 4
    association_radius_m: float = 0.15
    velocity_scale: float = 1.0
    csv_units_per_mps: float = 1.0
    positive_direction: str = 'away'


class VelocityBranch(nn.Module):
    """A Gaussian mixture per point, with learned residuals to a geometric prior.

    V uses the cached CSV convention. Its scale is supplied explicitly, without
    using validation statistics. Missing geometric matches have their own flag.
    """

    def __init__(self, config: VelocityConfig):
        super().__init__()
        if (config.components < 1 or config.width < 1 or config.heads < 1
                or config.width % config.heads or config.positive_direction not in ('away', 'toward')
                or not all(math.isfinite(x) and x > 0 for x in
                           (config.xyz_scale, config.velocity_scale, config.csv_units_per_mps,
                            config.association_radius_m))):
            raise ValueError('Invalid velocity branch configuration')
        self.config = config
        self.query = nn.Sequential(nn.Linear(6, config.width), nn.SiLU())
        self.attention = nn.MultiheadAttention(config.width, config.heads, batch_first=True)
        self.output = nn.Sequential(nn.Linear(config.width * 2, config.width), nn.SiLU(),
                                    nn.Linear(config.width, config.components * 3))

    def forward(self, points, condition, surface):
        if surface.shape[-1] != 22:
            raise ValueError('Velocity branch requires 22D surface-velocity conditions')
        if points.shape[1] == 0:
            empty = points.new_empty((*points.shape[:2], self.config.components))
            return dict(logits=empty, means=empty, scales=empty,
                        prior=points.new_empty(points.shape[:2]),
                        prior_valid=torch.empty(points.shape[:2], dtype=torch.bool, device=points.device))
        distances = torch.cdist(points, surface[..., :3])
        nearest_distance, nearest = distances.min(-1)
        selected = surface.gather(1, nearest[..., None].expand(-1, -1, 22))
        # Surface columns 15:18 are anchor minus radar in world meters.
        from_radar = selected[..., 15:18] + (
            points - selected[..., :3]) * self.config.xyz_scale
        toward = -F.normalize(from_radar, dim=-1)
        prior = (selected[..., 18:21] * toward).sum(-1)
        if self.config.positive_direction == 'away':
            prior = -prior
        matched = (nearest_distance * self.config.xyz_scale <= self.config.association_radius_m)
        matched &= from_radar.norm(dim=-1) > 1e-8
        prior = (torch.where(matched, prior, torch.zeros_like(prior))
                 * self.config.csv_units_per_mps / self.config.velocity_scale)
        inputs = torch.cat((points, prior[..., None], matched[..., None].to(points.dtype),
                            (nearest_distance * self.config.xyz_scale)[..., None]), dim=-1)
        query = self.query(inputs)
        attended, _ = self.attention(query, condition.geometry_tokens, condition.geometry_tokens,
                                     need_weights=False)
        context = condition.global_feature[:, None].expand_as(query)
        logits, residual, raw_scale = self.output(torch.cat((query + attended, context), -1)).chunk(3, -1)
        return dict(logits=logits, means=residual + prior[..., None],
                    scales=F.softplus(raw_scale) + 0.02, prior=prior, prior_valid=matched)

    def nll(self, parameters, velocity):
        target = velocity[..., None] / self.config.velocity_scale
        z = (target - parameters['means']) / parameters['scales']
        log_prob = -0.5 * z.square() - parameters['scales'].log() - 0.5 * math.log(2 * math.pi)
        return -torch.logsumexp(F.log_softmax(parameters['logits'], -1) + log_prob, -1) + math.log(self.config.velocity_scale)

    def mean(self, parameters):
        return (parameters['logits'].softmax(-1) * parameters['means']).sum(-1) * self.config.velocity_scale

    def sample(self, parameters, mask, generator):
        from .model_v2 import SingleFrameGeneratorV2
        probabilities = parameters['logits'].softmax(-1)
        batch, size, components = probabilities.shape
        if size == 0:
            return probabilities.new_empty((batch, 0))
        rng_device = torch.device(generator.device)
        choices = torch.multinomial(probabilities.reshape(-1, components).to(rng_device), 1,
                                    generator=generator).to(mask.device).reshape(batch, size, 1)
        mean = parameters['means'].gather(-1, choices).squeeze(-1)
        scale = parameters['scales'].gather(-1, choices).squeeze(-1)
        noise = SingleFrameGeneratorV2._randn(tuple(mean.shape), mean.device, mean.dtype, generator)
        return torch.where(mask, (mean + scale * noise) * self.config.velocity_scale, 0.)


def load_velocity_branch(path, xyz_checkpoint, device, *, require_xyz_match=True):
    payload = load_checkpoint_file(path)
    if payload.get('format') != 'conditional_velocity_v1':
        raise ValueError('Unsupported velocity checkpoint')
    if require_xyz_match and payload['xyz_checkpoint_sha256'] != file_digest(xyz_checkpoint):
        raise ValueError('Velocity branch was trained with a different XYZ checkpoint')
    branch = VelocityBranch(VelocityConfig(**payload['velocity_config'])).to(device)
    branch.load_state_dict(payload['velocity_state_dict'])
    branch.eval()
    return branch, payload
