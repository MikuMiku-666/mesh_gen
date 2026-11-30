"""Encode a soft range-Doppler detection map as a per-frame Flow condition."""

import torch
from torch import nn
import torch.nn.functional as F

from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER


class RDProbabilityEncoder(nn.Module):
    def __init__(self, latent_width, condition_width, smpl_width):
        super().__init__()
        distance = torch.arange(RD_RANGE_BINS, dtype=torch.float32) * RANGE_STEP
        velocity = (torch.arange(RD_DOPPLER_BINS, dtype=torch.float32) - RD_ZERO_DOPPLER) * VELOCITY_STEP
        r, v = torch.meshgrid(distance / 8., velocity / 4., indexing='ij')
        self.register_buffer('coordinates', torch.stack((r, v)), persistent=False)
        self.register_buffer('positive_fast', velocity >= 1., persistent=False)
        self.register_buffer('negative_fast', velocity <= -1., persistent=False)
        # Neighboring cells can share a signal response. The axes use separate kernels.
        self.range_stem = nn.Conv2d(3, 12, (5, 1), padding=(2, 0))
        self.doppler_stem = nn.Conv2d(3, 12, (1, 5), padding=(0, 2))
        self.encoder = nn.Sequential(
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(6, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.token_position = nn.Linear(2, 64)
        self.queries = nn.Parameter(torch.randn(4, 64) * .02)
        self.pool = nn.MultiheadAttention(64, 4, batch_first=True)
        self.descriptor = nn.Sequential(nn.Linear(4 * 64 + 4, condition_width), nn.LayerNorm(condition_width))
        self.origin = nn.Sequential(nn.Linear(condition_width + smpl_width, condition_width), nn.SiLU(),
                                    nn.Linear(condition_width, latent_width))

    def forward(self, probability, smpl):
        if probability.ndim != 4 or probability.shape[-2:] != (RD_RANGE_BINS, RD_DOPPLER_BINS):
            raise ValueError('Expected RD probabilities shaped [B, F, range, Doppler]')
        b, f = probability.shape[:2]
        p = probability.float().flatten(0, 1)
        coords = self.coordinates.expand(b * f, -1, -1, -1)
        inputs = torch.cat((p[:, None], coords), dim=1)
        x = self.encoder(torch.cat((F.silu(self.range_stem(inputs)), F.silu(self.doppler_stem(inputs))), dim=1))
        positions = F.adaptive_avg_pool2d(self.coordinates, x.shape[-2:]).flatten(1).transpose(0, 1)
        tokens = x.flatten(2).transpose(1, 2) + self.token_position(positions)[None]
        pooled, _ = self.pool(self.queries.expand(b * f, -1, -1), tokens, tokens, need_weights=False)
        # Preserve high-speed mass before the spatial striding and pooling.
        mass = p.sum(dim=(-2, -1))
        positive = (p * self.positive_fast).sum(dim=(-2, -1))
        negative = (p * self.negative_fast).sum(dim=(-2, -1))
        static = p[:, :, RD_ZERO_DOPPLER - 1:RD_ZERO_DOPPLER + 2].sum(dim=(-2, -1))
        summary = torch.stack((mass, positive, negative, static), dim=-1).log1p()
        h = self.descriptor(torch.cat((pooled.flatten(1), summary), dim=-1)).reshape(b, f, -1)
        anchor = self.origin(torch.cat((h, smpl), dim=-1))
        return anchor, h, summary[:, :1].reshape(b, f, 1)
