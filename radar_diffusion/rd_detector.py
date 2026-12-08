"""Conditional spatio-temporal 2D ResUNet for SMPL-to-RD binary cell detection."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, pi

import torch
from torch import nn
from torch.nn import functional as F

from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_FEATURE_NAMES, RD_RANGE_BINS, RD_ZERO_DOPPLER


@dataclass(frozen=True)
class RadarRDDetectorConfig:
    feature_dim: int
    window: int
    clip_frames: int = 6
    context_frames: int = 30
    in_rd_channels: int = len(RD_FEATURE_NAMES)
    cond_width: int = 192
    cond_heads: int = 6
    base_channels: int = 48
    channel_mults: tuple[int, int, int, int] = (1, 2, 3, 4)
    norm_groups: int = 8
    bottleneck_heads: int = 4
    prior_prob: float = 0.008
    focal_gamma: float = 0.0
    dice_weight: float = 0.15
    count_weight: float = 0.10
    min_pos_norm: float = 32.0
    bce_norm_constant: float = 0.0
    fast_row_count_weight: float = 0.0
    fast_row_speed_mps: float = 2.0
    fast_row_norm: float = 4.0
    nominal_radar_z_m: float = 2.34
    doppler_circular: bool = False
    doppler_row_attn: bool = False
    doppler_row_attn_heads: int = 4

    def __post_init__(self):
        object.__setattr__(self, 'channel_mults', tuple(int(m) for m in self.channel_mults))
        if not isinstance(self.doppler_circular, bool) or not isinstance(self.doppler_row_attn, bool):
            raise ValueError('doppler_circular and doppler_row_attn must be booleans')
        ints = (
            self.feature_dim, self.window, self.clip_frames, self.in_rd_channels,
            self.cond_width, self.cond_heads, self.base_channels, self.norm_groups,
            self.bottleneck_heads, self.doppler_row_attn_heads, *self.channel_mults,
        )
        if any(type(v) is not int or v < 1 for v in ints):
            raise ValueError('Detector dimensions and channel multipliers must be positive integers')
        if len(self.channel_mults) != 4:
            raise ValueError('channel_mults must specify four ResUNet stages')
        if self.cond_width % self.cond_heads != 0:
            raise ValueError('cond_width must be divisible by cond_heads')
        widths = [self.base_channels * m for m in self.channel_mults]
        if any(w % self.norm_groups != 0 for w in widths):
            raise ValueError('Every stage channel width must be divisible by norm_groups')
        if widths[-1] % self.bottleneck_heads != 0:
            raise ValueError('Bottleneck width must be divisible by bottleneck_heads')
        if self.doppler_row_attn and (
            widths[1] % self.doppler_row_attn_heads != 0 or widths[2] % self.doppler_row_attn_heads != 0
        ):
            raise ValueError('Stage 1 and 2 channel widths must be divisible by doppler_row_attn_heads')
        if self.context_frames < 0 or (0 < self.context_frames < self.window + self.clip_frames - 1):
            raise ValueError('context_frames must be 0 or cover all local windows in the clip')
        if not (isfinite(self.prior_prob) and 1e-5 < self.prior_prob < 0.5):
            raise ValueError('prior_prob must lie in (1e-5, 0.5)')
        if any(not isfinite(x) or x < 0.0 for x in (
            self.focal_gamma, self.dice_weight, self.count_weight,
            self.bce_norm_constant, self.fast_row_count_weight,
        )):
            raise ValueError('Loss weights, focal_gamma, and bce_norm_constant must be finite and nonnegative')
        if not (isfinite(self.min_pos_norm) and self.min_pos_norm >= 1.0):
            raise ValueError('min_pos_norm must be finite and >= 1.0')
        if not (isfinite(self.fast_row_speed_mps) and self.fast_row_speed_mps > 0.0):
            raise ValueError('fast_row_speed_mps must be finite and > 0.0')
        if not (isfinite(self.fast_row_norm) and self.fast_row_norm >= 1.0):
            raise ValueError('fast_row_norm must be finite and >= 1.0')
        if self.fast_row_count_weight > 0.0:
            max_v = max(RD_ZERO_DOPPLER, RD_DOPPLER_BINS - 1 - RD_ZERO_DOPPLER) * VELOCITY_STEP
            if self.fast_row_speed_mps > max_v:
                raise ValueError(
                    f'fast_row_speed_mps ({self.fast_row_speed_mps}) exceeds max grid speed ({max_v:.3f} m/s)'
                )
        if not isfinite(self.nominal_radar_z_m):
            raise ValueError('nominal_radar_z_m must be finite')

    @classmethod
    def from_checkpoint(cls, data: dict) -> 'RadarRDDetectorConfig':
        return cls(**dict(data))


class _RDConditionEncoder(nn.Module):
    """Encode per-frame SMPL motion, 3D geometry, visibility, and radar origin."""

    def __init__(self, config: RadarRDDetectorConfig):
        super().__init__()
        self.config = config
        w = config.cond_width
        self.motion = nn.Linear(config.feature_dim, w)
        self.window_slots = nn.Parameter(torch.randn(config.window, w) * 0.02)
        self.joints = nn.Linear(config.window * 17, w)
        self.surfaces = nn.Linear(22 + 13, w)
        self.physics = nn.Linear(8, w)
        if config.context_frames:
            frames = config.context_frames
            targets = (frames - config.clip_frames) // 2 + torch.arange(config.clip_frames)
            offsets = torch.arange(frames) - targets[:, None] + frames - 1
            self.register_buffer('context_offsets', offsets, persistent=False)
            self.context_slots = nn.Embedding(2 * frames - 1, w)
        self.token_norm = nn.LayerNorm(w)
        self.pool_queries = nn.Parameter(torch.randn(4, w) * 0.02)
        self.pool_attn = nn.MultiheadAttention(w, config.cond_heads, batch_first=True)
        self.origin_proj = nn.Sequential(
            nn.Linear(3, w),
            nn.SiLU(),
            nn.Linear(w, w),
        )
        self.frame_proj = nn.Sequential(
            nn.Linear(4 * w + w, w),
            nn.LayerNorm(w),
            nn.SiLU(),
        )
        self.frame_pos = nn.Parameter(torch.randn(config.clip_frames, w) * 0.02)
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                w, config.cond_heads, 4 * w, dropout=0.0, batch_first=True, norm_first=True,
            ),
            num_layers=2,
            enable_nested_tensor=False,
        )

    def _motion(self, features: torch.Tensor) -> torch.Tensor:
        if self.config.feature_dim == 173:
            features = features.clone()
            features[..., 160:163] = 0.0
        return self.motion(features)

    def forward(self, batch: dict) -> torch.Tensor:
        bsz, frames = batch['features'].shape[:2]
        local = self._motion(batch['features']) + self.window_slots
        joints = self.joints(batch['joint_features'].transpose(2, 3).flatten(-2))
        surfaces = self.surfaces(
            torch.cat((batch['surface_features'], batch['physics_region_features']), dim=-1)
        )
        physics = self.physics(batch['physics_global_features']).unsqueeze(-2)
        pieces = [local, joints, surfaces, physics]
        if self.config.context_frames:
            ctx = self._motion(batch['context_features'])[:, None]
            pieces.append(ctx + self.context_slots(self.context_offsets))
        tokens = self.token_norm(torch.cat(pieces, dim=-2)).flatten(0, 1)

        q = self.pool_queries.unsqueeze(0).expand(len(tokens), -1, -1)
        pooled, _ = self.pool_attn(q, tokens, tokens, need_weights=False)
        pooled = (q + pooled).reshape(bsz, frames, -1)

        origin = batch['radar_origin'].float()
        if origin.ndim == 2:
            origin_rel = origin.clone()
            origin_rel[:, 2] -= self.config.nominal_radar_z_m
            origin_feat = self.origin_proj(origin_rel)[:, None].expand(-1, frames, -1)
        else:
            origin_rel = origin.clone()
            origin_rel[..., 2] -= self.config.nominal_radar_z_m
            origin_feat = self.origin_proj(origin_rel)

        frame_cond = self.frame_proj(torch.cat((pooled, origin_feat), dim=-1))
        return self.temporal(frame_cond + self.frame_pos[:frames])


class _CylindricalConv2d(nn.Module):
    """2D convolution with zero padding along range (H) and circular wrap along Doppler (W)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.pad_h = int(padding)
        self.pad_w = int(padding)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias,
        )

    @property
    def weight(self) -> nn.Parameter:
        return self.conv.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.conv.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_w > 0:
            x = torch.cat((x[..., -self.pad_w:], x, x[..., :self.pad_w]), dim=-1)
        if self.pad_h > 0:
            x = F.pad(x, (0, 0, self.pad_h, self.pad_h), mode='constant', value=0.0)
        return self.conv(x)


def _make_conv2d(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    *,
    stride: int = 1,
    padding: int = 0,
    groups: int = 1,
    bias: bool = True,
    doppler_circular: bool = False,
) -> nn.Module:
    if doppler_circular and padding > 0:
        return _CylindricalConv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias,
        )
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        groups=groups,
        bias=bias,
    )


class _FiLMResBlock2d(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        groups: int,
        *,
        doppler_circular: bool = False,
    ):
        super().__init__()
        in_groups = groups if in_ch % groups == 0 else 1
        self.norm1 = nn.GroupNorm(in_groups, in_ch)
        self.conv1 = _make_conv2d(in_ch, out_ch, 3, padding=1, doppler_circular=doppler_circular)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = _make_conv2d(out_ch, out_ch, 3, padding=1, doppler_circular=doppler_circular)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


class _TemporalMix2d(nn.Module):
    """Lightweight zero-initialized 1D temporal residual across clip frames."""

    def __init__(self, channels: int, groups: int):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, x: torch.Tensor, frames: int) -> torch.Tensor:
        if frames <= 1:
            return x
        bf, ch, height, width = x.shape
        bsz = bf // frames
        h = F.silu(self.norm(x)).reshape(bsz, frames, ch, height * width)
        h = h.permute(0, 3, 2, 1).reshape(bsz * height * width, ch, frames)
        h = self.conv(h).reshape(bsz, height * width, ch, frames).permute(0, 3, 2, 1)
        return x + h.reshape(bf, ch, height, width)


class _DopplerRowAttention2d(nn.Module):
    """Range-independent 1D multi-head self-attention along Doppler (W) with circular relative bias."""

    def __init__(self, channels: int, heads: int, groups: int, width: int):
        super().__init__()
        if channels % heads != 0:
            raise ValueError(f'channels ({channels}) must be divisible by heads ({heads})')
        self.channels = int(channels)
        self.heads = int(heads)
        self.head_dim = self.channels // self.heads
        self.width = int(width)
        self.scale = self.head_dim ** -0.5

        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.rel_bias = nn.Parameter(torch.zeros(self.heads, self.width))
        idx = torch.arange(self.width, dtype=torch.long)
        self.register_buffer('rel_index', (idx[:, None] - idx[None, :]) % self.width, persistent=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bf, ch, height, width = x.shape
        if width != self.width:
            raise ValueError(f'Expected Doppler width {self.width}, got {width}')
        tokens = self.norm(x).permute(0, 2, 3, 1).reshape(bf * height, width, ch)
        qkv = self.qkv(tokens).reshape(bf * height, width, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        scores = scores + self.rel_bias[:, self.rel_index].unsqueeze(0)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bf, height, width, ch).permute(0, 3, 1, 2).contiguous()
        return x + self.proj(out)


class _SpatialSelfAttention2d(nn.Module):
    """Global RD-plane competition block at the 16x16 bottleneck."""

    def __init__(self, channels: int, heads: int, groups: int):
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bf, ch, height, width = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)
        attended, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        attended = attended.transpose(1, 2).reshape(bf, ch, height, width)
        return x + self.proj(attended)


class RadarRDDetector(nn.Module):
    """Predict per-cell 128x128 RD detection probabilities from RD_init and SMPL."""

    def __init__(self, config: RadarRDDetectorConfig):
        super().__init__()
        self.config = config
        c0, c1, c2, c3 = (config.base_channels * m for m in config.channel_mults)
        g = config.norm_groups
        cdim = config.cond_width
        circ = config.doppler_circular

        r_vals = (torch.arange(RD_RANGE_BINS, dtype=torch.float32) * RANGE_STEP) / 8.0
        v_bins = torch.arange(RD_DOPPLER_BINS, dtype=torch.float32) - RD_ZERO_DOPPLER
        dc_notch = torch.exp(-0.5 * (v_bins / 1.5).square())
        r_grid = r_vals[:, None].expand(RD_RANGE_BINS, RD_DOPPLER_BINS)
        notch_grid = dc_notch[None, :].expand(RD_RANGE_BINS, RD_DOPPLER_BINS)
        if circ:
            theta = (2.0 * pi / RD_DOPPLER_BINS) * v_bins
            v_cos_grid = torch.cos(theta)[None, :].expand(RD_RANGE_BINS, RD_DOPPLER_BINS)
            v_sin_grid = torch.sin(theta)[None, :].expand(RD_RANGE_BINS, RD_DOPPLER_BINS)
            coord_stack = torch.stack((r_grid, v_cos_grid, v_sin_grid, notch_grid), dim=0)
        else:
            v_vals = (v_bins * VELOCITY_STEP) / 4.0
            v_grid = v_vals[None, :].expand(RD_RANGE_BINS, RD_DOPPLER_BINS)
            coord_stack = torch.stack((r_grid, v_grid, notch_grid), dim=0)
        self.register_buffer('coord_grid', coord_stack, persistent=False)
        fast_mask = (v_bins.abs() * VELOCITY_STEP) >= config.fast_row_speed_mps
        self.register_buffer('fast_doppler_mask', fast_mask, persistent=False)

        self.condition_encoder = _RDConditionEncoder(config)
        in_total = config.in_rd_channels + self.coord_grid.shape[0]
        self.local_splat = _make_conv2d(
            config.in_rd_channels, config.in_rd_channels, 5, padding=2,
            groups=config.in_rd_channels, bias=False, doppler_circular=circ,
        )
        self._init_local_splat()
        self.stem = _make_conv2d(in_total + config.in_rd_channels, c0, 3, padding=1, doppler_circular=circ)

        self.enc0 = nn.ModuleList([
            _FiLMResBlock2d(c0, c0, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c0, c0, cdim, g, doppler_circular=circ),
        ])
        self.down1 = _make_conv2d(c0, c1, 3, stride=2, padding=1, doppler_circular=circ)
        self.enc1 = nn.ModuleList([
            _FiLMResBlock2d(c1, c1, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c1, c1, cdim, g, doppler_circular=circ),
        ])
        self.down2 = _make_conv2d(c1, c2, 3, stride=2, padding=1, doppler_circular=circ)
        self.enc2 = nn.ModuleList([
            _FiLMResBlock2d(c2, c2, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c2, c2, cdim, g, doppler_circular=circ),
        ])
        self.temp2 = _TemporalMix2d(c2, g)
        self.down3 = _make_conv2d(c2, c3, 3, stride=2, padding=1, doppler_circular=circ)
        self.mid = nn.ModuleList([
            _FiLMResBlock2d(c3, c3, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c3, c3, cdim, g, doppler_circular=circ),
        ])
        self.mid_attn = _SpatialSelfAttention2d(c3, config.bottleneck_heads, g)
        self.mid_temp = _TemporalMix2d(c3, g)

        self.up2 = _make_conv2d(c3, c2, 3, padding=1, doppler_circular=circ)
        self.dec2 = nn.ModuleList([
            _FiLMResBlock2d(2 * c2, c2, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c2, c2, cdim, g, doppler_circular=circ),
        ])
        self.up1 = _make_conv2d(c2, c1, 3, padding=1, doppler_circular=circ)
        self.dec1 = nn.ModuleList([
            _FiLMResBlock2d(2 * c1, c1, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c1, c1, cdim, g, doppler_circular=circ),
        ])
        self.up0 = _make_conv2d(c1, c0, 3, padding=1, doppler_circular=circ)
        self.dec0 = nn.ModuleList([
            _FiLMResBlock2d(2 * c0, c0, cdim, g, doppler_circular=circ),
            _FiLMResBlock2d(c0, c0, cdim, g, doppler_circular=circ),
        ])

        if config.doppler_row_attn:
            rh = config.doppler_row_attn_heads
            self.row_attn_enc1 = _DopplerRowAttention2d(c1, rh, g, RD_DOPPLER_BINS // 2)
            self.row_attn_enc2 = _DopplerRowAttention2d(c2, rh, g, RD_DOPPLER_BINS // 4)
            self.row_attn_dec2 = _DopplerRowAttention2d(c2, rh, g, RD_DOPPLER_BINS // 4)
            self.row_attn_dec1 = _DopplerRowAttention2d(c1, rh, g, RD_DOPPLER_BINS // 2)
        else:
            self.row_attn_enc1 = None
            self.row_attn_enc2 = None
            self.row_attn_dec2 = None
            self.row_attn_dec1 = None

        self.out_norm = nn.GroupNorm(g, c0)
        self.out_head = nn.Conv2d(c0, 1, kernel_size=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.constant_(self.out_head.bias, log(config.prior_prob / (1.0 - config.prior_prob)))

    def _init_local_splat(self) -> None:
        coords = torch.arange(-2, 3, dtype=torch.float32)
        ky, kx = torch.meshgrid(coords, coords, indexing='ij')
        kernel = torch.exp(-0.5 * (ky.square() + kx.square()))
        kernel = kernel / kernel.sum()
        with torch.no_grad():
            self.local_splat.weight.copy_(
                kernel[None, None].expand(self.config.in_rd_channels, 1, 5, 5)
            )

    def forward(self, batch: dict, *, return_features: bool = False) -> dict[str, torch.Tensor]:
        rd_init = batch['rd_init'].float()
        if rd_init.ndim != 5 or rd_init.shape[2:] != (
                self.config.in_rd_channels, RD_RANGE_BINS, RD_DOPPLER_BINS):
            raise ValueError(
                f'Expected rd_init shaped [B, F, {self.config.in_rd_channels}, '
                f'{RD_RANGE_BINS}, {RD_DOPPLER_BINS}]'
            )
        bsz, frames = rd_init.shape[:2]
        cond = self.condition_encoder(batch).flatten(0, 1)

        flat_rd = rd_init.flatten(0, 1)
        splatted = self.local_splat(flat_rd)
        coords = self.coord_grid.unsqueeze(0).expand(bsz * frames, -1, -1, -1)
        x = self.stem(torch.cat((flat_rd, splatted, coords), dim=1))

        s0 = x
        for block in self.enc0:
            s0 = block(s0, cond)

        s1 = self.down1(s0)
        for block in self.enc1:
            s1 = block(s1, cond)
        if self.row_attn_enc1 is not None:
            s1 = self.row_attn_enc1(s1)

        s2 = self.down2(s1)
        for block in self.enc2:
            s2 = block(s2, cond)
        s2 = self.temp2(s2, frames)
        if self.row_attn_enc2 is not None:
            s2 = self.row_attn_enc2(s2)

        h = self.down3(s2)
        for block in self.mid:
            h = block(h, cond)
        h = self.mid_attn(h)
        h = self.mid_temp(h, frames)
        bottleneck = h

        u2 = self.up2(F.interpolate(h, scale_factor=2.0, mode='nearest'))
        u2 = torch.cat((u2, s2), dim=1)
        for block in self.dec2:
            u2 = block(u2, cond)
        if self.row_attn_dec2 is not None:
            u2 = self.row_attn_dec2(u2)

        u1 = self.up1(F.interpolate(u2, scale_factor=2.0, mode='nearest'))
        u1 = torch.cat((u1, s1), dim=1)
        for block in self.dec1:
            u1 = block(u1, cond)
        if self.row_attn_dec1 is not None:
            u1 = self.row_attn_dec1(u1)

        u0 = self.up0(F.interpolate(u1, scale_factor=2.0, mode='nearest'))
        u0 = torch.cat((u0, s0), dim=1)
        for block in self.dec0:
            u0 = block(u0, cond)

        logits = self.out_head(F.silu(self.out_norm(u0))).squeeze(1).unflatten(0, (bsz, frames))
        result = dict(logits=logits)
        if 'rd_gt' in batch:
            result['losses'] = self.compute_losses(logits, batch['rd_gt'])
        if return_features:
            result['rd_features'] = u0.unflatten(0, (bsz, frames))
            result['rd_bottleneck'] = bottleneck.unflatten(0, (bsz, frames))
            result['frame_condition'] = cond.unflatten(0, (bsz, frames))
        return result

    def compute_losses(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        c = self.config
        logits_f = logits.float()
        target_f = target.float()
        probs = torch.sigmoid(logits_f)

        bce_raw = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction='none')
        if c.focal_gamma > 0.0:
            p_t = probs * target_f + (1.0 - probs) * (1.0 - target_f)
            bce_map = bce_raw * ((1.0 - p_t).clamp_min(0.0) ** c.focal_gamma)
        else:
            bce_map = bce_raw

        # Normalize each frame by either a fixed dataset-level constant (strictly proper
        # under stochastic frame-density bursts) or legacy per-frame max(gt_count, min_pos_norm).
        gt_count = target_f.sum(dim=(-2, -1))
        if c.bce_norm_constant > 0.0:
            bce_norm = (bce_map.sum(dim=(-2, -1)) / c.bce_norm_constant).mean()
        else:
            denom = gt_count.clamp_min(c.min_pos_norm)
            bce_norm = (bce_map.sum(dim=(-2, -1)) / denom).mean()
        cell_bce = bce_raw.mean()

        pred_count = probs.sum(dim=(-2, -1))
        count_loss = F.smooth_l1_loss(pred_count.log1p(), gt_count.log1p())

        present = gt_count > 0.5
        if bool(present.any()):
            inter = (probs * target_f).sum(dim=(-2, -1))
            dice_per_frame = 1.0 - (2.0 * inter + 1.0) / (pred_count + gt_count + 1.0)
            dice_loss = dice_per_frame[present].mean()
        else:
            dice_loss = logits_f.sum() * 0.0

        total = bce_norm + c.dice_weight * dice_loss + c.count_weight * count_loss
        losses = dict(
            loss=total,
            bce_norm=bce_norm,
            cell_bce=cell_bce,
            dice=dice_loss,
            count=count_loss,
            pred_cells_mean=pred_count.detach().mean(),
            gt_cells_mean=gt_count.detach().mean(),
        )
        if c.fast_row_count_weight > 0.0:
            fast_cols = self.fast_doppler_mask
            row_pred_fast = probs[..., fast_cols].sum(dim=-1)
            row_gt_fast = target_f[..., fast_cols].sum(dim=-1)
            row_err = F.smooth_l1_loss(row_pred_fast.log1p(), row_gt_fast.log1p(), reduction='none')
            fast_row_count = (row_err.sum(dim=-1) / c.fast_row_norm).mean()
            losses['fast_row_count'] = fast_row_count
            losses['loss'] = total + c.fast_row_count_weight * fast_row_count
        return losses

    @torch.no_grad()
    def predict_rd(
        self,
        batch: dict,
        *,
        threshold: float | None = None,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Inference helper returning calibrated probabilities, counts, and binary RD masks."""
        out = self.forward(batch, return_features=return_features)
        logits = out['logits'].float()
        probs = torch.sigmoid(logits)
        expected_count = probs.sum(dim=(-2, -1))
        if threshold is not None:
            mask = probs >= float(threshold)
        else:
            # Per-frame adaptive Top-K matching the rounded expected cell count.
            flat_p = probs.flatten(-2)
            k_each = expected_count.round().long().clamp(0, flat_p.shape[-1])
            k_max = int(k_each.max().item()) if flat_p.numel() else 0
            mask_flat = torch.zeros_like(flat_p, dtype=torch.bool)
            if k_max > 0:
                _, top_idx = flat_p.topk(k_max, dim=-1)
                rank = torch.arange(k_max, device=flat_p.device)[None, None, :]
                keep = rank < k_each.unsqueeze(-1)
                mask_flat.scatter_(-1, top_idx, keep)
            mask = mask_flat.reshape_as(probs)
        out.update(probs=probs, expected_count=expected_count, binary_mask=mask)
        return out
