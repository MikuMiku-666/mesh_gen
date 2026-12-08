"""Unit tests for Stage 1 cylindrical (circular-Doppler) convolutions and row-wise 1D attention."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.rd_detector import (
    RadarRDDetector,
    RadarRDDetectorConfig,
    _CylindricalConv2d,
    _DopplerRowAttention2d,
)
from radar_diffusion.rd_init import RD_DOPPLER_BINS, RD_FEATURE_NAMES, RD_RANGE_BINS, RD_ZERO_DOPPLER
from radar_diffusion.train_rd_detector import _arguments, _configuration


def _synthetic_batch(bsz: int = 2, frames: int = 2, window: int = 5, feature_dim: int = 173) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(20261208)
    return dict(
        features=torch.randn((bsz, frames, window, feature_dim), generator=g),
        joint_features=torch.randn((bsz, frames, window, 22, 17), generator=g),
        surface_features=torch.randn((bsz, frames, 24, 22), generator=g),
        physics_region_features=torch.randn((bsz, frames, 24, 13), generator=g),
        physics_global_features=torch.randn((bsz, frames, 8), generator=g),
        radar_origin=torch.tensor([[0.0, 0.0, 2.34]] * bsz, dtype=torch.float32),
        rd_init=torch.rand((bsz, frames, len(RD_FEATURE_NAMES), RD_RANGE_BINS, RD_DOPPLER_BINS), generator=g),
        rd_gt=(torch.rand((bsz, frames, RD_RANGE_BINS, RD_DOPPLER_BINS), generator=g) > 0.98).float(),
    )


def test_legacy_checkpoint_compatibility_and_default_state_dict():
    legacy_dict = dict(
        feature_dim=173, window=5, clip_frames=2, context_frames=0,
        cond_width=24, cond_heads=3, base_channels=16, channel_mults=(1, 1, 2, 2),
        norm_groups=8, bottleneck_heads=4,
    )
    cfg = RadarRDDetectorConfig.from_checkpoint(legacy_dict)
    assert cfg.doppler_circular is False
    assert cfg.doppler_row_attn is False
    assert cfg.doppler_row_attn_heads == 4

    model = RadarRDDetector(cfg)
    assert model.coord_grid.shape == (3, RD_RANGE_BINS, RD_DOPPLER_BINS)
    keys = set(model.state_dict().keys())
    assert not any('row_attn' in k for k in keys)
    assert 'stem.weight' in keys
    assert 'local_splat.weight' in keys


def test_circular_coord_grid_periodicity_and_dc_notch_isolation():
    cfg = RadarRDDetectorConfig(
        feature_dim=173, window=5, clip_frames=2, context_frames=0,
        cond_width=24, cond_heads=3, base_channels=16, channel_mults=(1, 1, 2, 2),
        norm_groups=8, bottleneck_heads=4, doppler_circular=True, doppler_row_attn=False,
    )
    model = RadarRDDetector(cfg).eval()
    cg = model.coord_grid
    assert cg.shape == (4, RD_RANGE_BINS, RD_DOPPLER_BINS)

    v_cos = cg[1, 0]
    v_sin = cg[2, 0]
    dc_notch = cg[3, 0]

    # Unit circle and exact continuity across wrap boundary 127 <-> 0.
    assert torch.allclose(v_cos.square() + v_sin.square(), torch.ones_like(v_cos), atol=1e-6)
    assert v_cos[RD_ZERO_DOPPLER].item() == pytest.approx(1.0, abs=1e-6)
    assert v_sin[RD_ZERO_DOPPLER].item() == pytest.approx(0.0, abs=1e-6)
    step_interior = math.hypot(
        float(v_cos[1] - v_cos[0]),
        float(v_sin[1] - v_sin[0]),
    )
    step_wrap = math.hypot(
        float(v_cos[0] - v_cos[-1]),
        float(v_sin[0] - v_sin[-1]),
    )
    assert step_wrap == pytest.approx(step_interior, rel=1e-5, abs=1e-6)

    # dc_notch peaks strictly at zero-Doppler and vanishes at aliasing edges 0 / 127.
    assert dc_notch[RD_ZERO_DOPPLER].item() == pytest.approx(1.0, abs=1e-6)
    assert dc_notch[0].item() < 1e-30
    assert dc_notch[-1].item() < 1e-30

    # Zero-Doppler column is not contaminated by boundary energy through local_splat + stem + enc0.
    x_base = torch.zeros(1, len(RD_FEATURE_NAMES), RD_RANGE_BINS, RD_DOPPLER_BINS)
    x_edge = x_base.clone()
    x_edge[:, :, 60, 0] = 10.0
    x_edge[:, :, 60, -1] = 10.0
    with torch.no_grad():
        s_base = model.local_splat(x_base)
        s_edge = model.local_splat(x_edge)
    # Boundary impulse wraps from bin 0 into bin 127 and vice versa, while zero-Doppler bin 64 is untouched.
    assert (s_edge[:, :, 60, 1] - s_base[:, :, 60, 1]).abs().max().item() > 0.0
    assert (s_edge[:, :, 60, -2] - s_base[:, :, 60, -2]).abs().max().item() > 0.0
    assert (s_edge[:, :, :, RD_ZERO_DOPPLER] - s_base[:, :, :, RD_ZERO_DOPPLER]).abs().max().item() == 0.0


def test_cylindrical_conv2d_circular_equivariance_and_range_zero_padding():
    torch.manual_seed(7)
    conv_s1 = _CylindricalConv2d(4, 6, kernel_size=3, stride=1, padding=1).eval()
    conv_s2 = _CylindricalConv2d(4, 6, kernel_size=3, stride=2, padding=1).eval()
    x = torch.randn(2, 4, 16, 32)

    with torch.no_grad():
        y1 = conv_s1(x)
        for shift in (1, 5, -7, 16):
            y1_rolled = conv_s1(torch.roll(x, shifts=shift, dims=-1))
            assert torch.allclose(y1_rolled, torch.roll(y1, shifts=shift, dims=-1), atol=1e-5)

        y2 = conv_s2(x)
        assert y2.shape == (2, 6, 8, 16)
        for shift in (2, 6, -4):
            y2_rolled = conv_s2(torch.roll(x, shifts=shift, dims=-1))
            assert torch.allclose(y2_rolled, torch.roll(y2, shifts=shift // 2, dims=-1), atol=1e-5)

        # Range axis (H) is NOT wrapped: placing energy on row 0 must not leak to row H-1.
        conv_nobias = _CylindricalConv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=False).eval()
        conv_nobias.weight.fill_(1.0)
        z = torch.zeros(1, 1, 8, 16)
        z[:, :, 0, 0] = 1.0
        out = conv_nobias(z)
        assert out[0, 0, 0, -1].item() == pytest.approx(1.0)  # Doppler wraps 0 <-> 15
        assert out[0, 0, -1, 0].item() == pytest.approx(0.0)  # Range does NOT wrap 0 <-> 7


def test_doppler_row_attention_zero_init_and_circular_equivariance():
    torch.manual_seed(11)
    attn = _DopplerRowAttention2d(channels=16, heads=4, groups=8, width=32).eval()
    x = torch.randn(2, 16, 8, 32)

    with torch.no_grad():
        # Zero-initialized output projection acts as exact identity at init.
        assert torch.equal(attn(x), x)

        # Activate projection and circular relative bias, then verify exact Doppler roll equivariance.
        attn.proj.weight.normal_(0.0, 0.2)
        attn.proj.bias.normal_(0.0, 0.1)
        attn.rel_bias.normal_(0.0, 0.5)
        y = attn(x)
        for shift in (1, 7, -9, 16):
            y_rolled = attn(torch.roll(x, shifts=shift, dims=-1))
            assert torch.allclose(y_rolled, torch.roll(y, shifts=shift, dims=-1), atol=1e-5)


def test_standard_circular_row_attn_detector_forward_backward_and_stage2_interface():
    cfg = RadarRDDetectorConfig(
        feature_dim=173, window=5, clip_frames=2, context_frames=0,
        cond_width=24, cond_heads=3, base_channels=16, channel_mults=(1, 1, 2, 2),
        norm_groups=8, bottleneck_heads=4,
        doppler_circular=True, doppler_row_attn=True, doppler_row_attn_heads=4,
    )
    model = RadarRDDetector(cfg)
    batch = _synthetic_batch(bsz=2, frames=2, window=5)

    # Check Stage 2 compatible feature shapes & predict_rd.
    out = model.predict_rd(batch, threshold=0.25, return_features=True)
    assert out['logits'].shape == (2, 2, RD_RANGE_BINS, RD_DOPPLER_BINS)
    assert out['probs'].shape == (2, 2, RD_RANGE_BINS, RD_DOPPLER_BINS)
    assert out['binary_mask'].shape == (2, 2, RD_RANGE_BINS, RD_DOPPLER_BINS)
    assert out['rd_features'].shape == (2, 2, 16, RD_RANGE_BINS, RD_DOPPLER_BINS)
    assert out['rd_bottleneck'].shape == (2, 2, 32, 16, 16)
    assert out['frame_condition'].shape == (2, 2, 24)

    # Run three optimizer steps so zero-initialized out_head and row_attn.proj both wake up and
    # propagate gradients into qkv & rel_bias.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        res = model(batch)
        loss = res['losses']['loss']
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()

    for block_name in ('row_attn_enc1', 'row_attn_enc2', 'row_attn_dec2', 'row_attn_dec1'):
        block = getattr(model, block_name)
        assert block is not None
        assert block.proj.weight.grad is not None and torch.isfinite(block.proj.weight.grad).all()
        assert block.qkv.weight.grad is not None and block.qkv.weight.grad.abs().sum().item() > 0.0
        assert block.rel_bias.grad is not None and block.rel_bias.grad.abs().sum().item() > 0.0


def test_config_and_cli_validation_for_circular_row_attn():
    with pytest.raises(ValueError, match='doppler_row_attn_heads'):
        RadarRDDetectorConfig(
            feature_dim=173, window=5, clip_frames=2, context_frames=0,
            cond_width=24, cond_heads=3, base_channels=16, channel_mults=(1, 1, 2, 2),
            norm_groups=8, bottleneck_heads=4,
            doppler_row_attn=True, doppler_row_attn_heads=6,
        )

    args = _arguments([
        '--cache', 'c', '--rd-cache', 'r', '--output', 'o', '--steps', '10',
        '--doppler-circular', '--doppler-row-attn', '--doppler-row-attn-heads', '4',
    ])
    cfg, _ = _configuration(args, dict(feature_dim=173, window=15), previous=None)
    assert cfg.doppler_circular is True
    assert cfg.doppler_row_attn is True
    assert cfg.doppler_row_attn_heads == 4

    args_default = _arguments(['--cache', 'c', '--rd-cache', 'r', '--output', 'o', '--steps', '10'])
    cfg_default, _ = _configuration(args_default, dict(feature_dim=173, window=15), previous=None)
    assert cfg_default.doppler_circular is False
    assert cfg_default.doppler_row_attn is False
