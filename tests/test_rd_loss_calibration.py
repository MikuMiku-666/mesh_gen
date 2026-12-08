"""Unit tests for Stage 1 fixed-constant BCE normalization and row-wise fast count loss."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.fmcw import VELOCITY_STEP
from radar_diffusion.rd_detector import RadarRDDetector, RadarRDDetectorConfig
from radar_diffusion.rd_init import RD_DOPPLER_BINS, RD_FEATURE_NAMES, RD_RANGE_BINS, RD_ZERO_DOPPLER
from radar_diffusion.train_rd_detector import _arguments, _configuration


def _tiny_cfg(**overrides) -> RadarRDDetectorConfig:
    base = dict(
        feature_dim=173, window=5, clip_frames=2, context_frames=0,
        cond_width=24, cond_heads=3, base_channels=16, channel_mults=(1, 1, 2, 2),
        norm_groups=8, bottleneck_heads=4,
    )
    return RadarRDDetectorConfig(**(base | overrides))


def test_legacy_loss_defaults_and_fast_doppler_mask_count():
    legacy = dict(
        feature_dim=173, window=5, clip_frames=2, context_frames=0,
        cond_width=24, cond_heads=3, base_channels=16, channel_mults=(1, 1, 2, 2),
        norm_groups=8, bottleneck_heads=4,
    )
    cfg = RadarRDDetectorConfig.from_checkpoint(legacy)
    assert cfg.bce_norm_constant == 0.0
    assert cfg.fast_row_count_weight == 0.0
    assert cfg.fast_row_speed_mps == 2.0
    assert cfg.fast_row_norm == 4.0

    model = RadarRDDetector(cfg)
    assert 'fast_doppler_mask' not in model.state_dict()
    assert int(model.fast_doppler_mask.sum().item()) == 61
    v_bins = torch.arange(RD_DOPPLER_BINS) - RD_ZERO_DOPPLER
    expected_fast = (v_bins.abs().float() * VELOCITY_STEP) >= 2.0
    assert torch.equal(model.fast_doppler_mask, expected_fast)

    logits = torch.zeros(1, 2, RD_RANGE_BINS, RD_DOPPLER_BINS)
    target = torch.zeros_like(logits)
    target[0, 0, 40, 64] = 1.0
    losses = model.compute_losses(logits, target)
    assert 'fast_row_count' not in losses


def test_fixed_bce_norm_constant_eliminates_burst_downward_calibration_bias():
    # Two equally probable target realizations under the same SMPL condition:
    #   Frame 0 (calm):  100 slow GT cells,   0 fast GT cells -> G0 = 100
    #   Frame 1 (burst): 100 slow GT cells, 150 fast GT cells -> G1 = 250
    # True conditional probability on the 150 fast cells is exactly 0.50.
    # Under legacy per-frame 1/G normalization, Bayes optimum is (1/250)/(1/100 + 1/250) = 100/350 = 0.2857.
    # Under fixed bce_norm_constant > 0, Bayes optimum is exactly 0.5000.
    target = torch.zeros(1, 2, RD_RANGE_BINS, RD_DOPPLER_BINS)
    # 100 slow cells (col 64, rows 10..109) active on both frames.
    target[0, :, 10:110, RD_ZERO_DOPPLER] = 1.0
    # 150 fast cells (cols 0..29 x rows 20..24) active only on Frame 1.
    target[0, 1, 20:25, :30] = 1.0
    assert target[0, 0].sum().item() == 100.0
    assert target[0, 1].sum().item() == 250.0

    def optimal_fast_prob(bce_norm_constant: float) -> float:
        model = RadarRDDetector(_tiny_cfg(
            dice_weight=0.0, count_weight=0.0, bce_norm_constant=bce_norm_constant,
        ))
        # Optimize a single shared logit for the 150 fast cells directly via LBFGS.
        z_fast = torch.tensor(0.0, requires_grad=True)
        opt = torch.optim.LBFGS([z_fast], lr=1.0, max_iter=30)

        def closure():
            opt.zero_grad()
            logits = torch.full((1, 2, RD_RANGE_BINS, RD_DOPPLER_BINS), -10.0)
            logits[0, :, 10:110, RD_ZERO_DOPPLER] = 10.0
            logits[0, :, 20:25, :30] = z_fast
            loss = model.compute_losses(logits, target)['bce_norm']
            loss.backward()
            return loss

        opt.step(closure)
        return float(torch.sigmoid(z_fast).item())

    p_legacy = optimal_fast_prob(bce_norm_constant=0.0)
    p_fixed = optimal_fast_prob(bce_norm_constant=144.0)

    assert p_legacy == pytest.approx(100.0 / 350.0, abs=1e-3)
    assert p_fixed == pytest.approx(0.5, abs=1e-3)


def test_fast_row_count_loss_gradient_direction_and_speed_isolation():
    model = RadarRDDetector(_tiny_cfg(
        dice_weight=0.0,
        count_weight=0.0,
        bce_norm_constant=144.0,
        fast_row_count_weight=0.20,
        fast_row_speed_mps=2.0,
        fast_row_norm=4.0,
    ))
    fast_cols = model.fast_doppler_mask
    slow_cols = ~fast_cols

    # Construct logits with ~2.0 expected fast cells on BOTH row 40 and row 80.
    # GT has 20 fast cells on row 40 (under-predicted) and 0 fast cells on row 80 (background FP).
    base_logits = torch.full((1, 1, RD_RANGE_BINS, RD_DOPPLER_BINS), -20.0)
    base_logits[0, 0, 40, fast_cols] = -3.4  # sigmoid(-3.4) * 61 ~= 1.97
    base_logits[0, 0, 80, fast_cols] = -3.4
    base_logits[0, 0, 40, RD_ZERO_DOPPLER] = 0.0
    logits = base_logits.clone().requires_grad_(True)

    target = torch.zeros_like(base_logits)
    fast_idx = torch.nonzero(fast_cols, as_tuple=False).squeeze(-1)
    target[0, 0, 40, fast_idx[:20]] = 1.0

    losses = model.compute_losses(logits, target)
    assert 'fast_row_count' in losses
    assert losses['fast_row_count'].item() > 0.0
    assert losses['loss'].item() == pytest.approx(
        losses['bce_norm'].item() + 0.20 * losses['fast_row_count'].item(), rel=1e-6
    )

    # Isolate gradient strictly from fast_row_count.
    losses['fast_row_count'].backward()
    grad = logits.grad[0, 0]
    # Active under-predicted row 40: negative grad on all fast columns (pulls probs UP).
    assert (grad[40, fast_cols] < 0.0).all()
    # Background over-predicted row 80: positive grad on all fast columns (pulls probs DOWN).
    assert (grad[80, fast_cols] > 0.0).all()
    # Slow columns receive zero gradient from fast_row_count.
    assert grad[:, slow_cols].abs().max().item() == 0.0


def test_combined_circular_and_calibrated_loss_end_to_end_and_cli():
    cfg = _tiny_cfg(
        doppler_circular=True,
        doppler_row_attn=True,
        doppler_row_attn_heads=4,
        bce_norm_constant=144.0,
        fast_row_count_weight=0.15,
        fast_row_speed_mps=2.0,
        fast_row_norm=4.0,
    )
    model = RadarRDDetector(cfg)
    g = torch.Generator().manual_seed(123)
    batch = dict(
        features=torch.randn((2, 2, 5, 173), generator=g),
        joint_features=torch.randn((2, 2, 5, 22, 17), generator=g),
        surface_features=torch.randn((2, 2, 24, 22), generator=g),
        physics_region_features=torch.randn((2, 2, 24, 13), generator=g),
        physics_global_features=torch.randn((2, 2, 8), generator=g),
        radar_origin=torch.tensor([[0.0, 0.0, 2.34], [0.0, 0.0, 2.34]], dtype=torch.float32),
        rd_init=torch.rand((2, 2, len(RD_FEATURE_NAMES), RD_RANGE_BINS, RD_DOPPLER_BINS), generator=g),
        rd_gt=(torch.rand((2, 2, RD_RANGE_BINS, RD_DOPPLER_BINS), generator=g) > 0.98).float(),
    )
    out = model(batch)
    assert torch.isfinite(out['losses']['loss'])
    assert torch.isfinite(out['losses']['fast_row_count'])
    out['losses']['loss'].backward()

    # Validation errors on bad values.
    with pytest.raises(ValueError, match='bce_norm_constant'):
        _tiny_cfg(bce_norm_constant=-1.0)
    with pytest.raises(ValueError, match='Loss weights'):
        _tiny_cfg(fast_row_count_weight=-0.1)
    with pytest.raises(ValueError, match='fast_row_norm'):
        _tiny_cfg(fast_row_norm=0.5)
    with pytest.raises(ValueError, match='exceeds max grid speed'):
        _tiny_cfg(fast_row_count_weight=0.1, fast_row_speed_mps=10.0)

    # CLI argument parsing.
    args = _arguments([
        '--cache', 'c', '--rd-cache', 'r', '--output', 'o', '--steps', '10',
        '--doppler-circular', '--doppler-row-attn',
        '--bce-norm-constant', '144', '--fast-row-count-weight', '0.15',
        '--fast-row-speed-mps', '2.0', '--fast-row-norm', '4.0',
    ])
    parsed_cfg, _ = _configuration(args, dict(feature_dim=173, window=15), previous=None)
    assert parsed_cfg.bce_norm_constant == 144.0
    assert parsed_cfg.fast_row_count_weight == 0.15
    assert parsed_cfg.fast_row_speed_mps == 2.0
    assert parsed_cfg.fast_row_norm == 4.0

    args_def = _arguments(['--cache', 'c', '--rd-cache', 'r', '--output', 'o', '--steps', '10'])
    def_cfg, _ = _configuration(args_def, dict(feature_dim=173, window=15), previous=None)
    assert def_cfg.bce_norm_constant == 0.0
    assert def_cfg.fast_row_count_weight == 0.0
