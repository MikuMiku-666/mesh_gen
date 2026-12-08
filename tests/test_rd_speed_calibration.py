"""Unit tests for Stage 1 high-speed calibration, broadband-row, and decoder diagnostics."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.fmcw import VELOCITY_STEP
from radar_diffusion.rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER
from radar_diffusion.rd_speed_calibration import (
    CALIBRATION_PROTOCOL,
    DECODER_NAMES,
    MASS_REGION_NAMES,
    PROB_BIN_LABELS,
    ROW_REGIME_NAMES,
    SpeedCalibrationAccumulator,
)
from tools.analyze_rd_speed_calibration import parse_checkpoint_specs


def _fast_pos_cols() -> np.ndarray:
    v = (np.arange(RD_DOPPLER_BINS) - RD_ZERO_DOPPLER) * VELOCITY_STEP
    return np.flatnonzero(v >= 2.0)


def _fast_neg_cols() -> np.ndarray:
    v = (np.arange(RD_DOPPLER_BINS) - RD_ZERO_DOPPLER) * VELOCITY_STEP
    return np.flatnonzero(v <= -2.0)


def _slow_cols() -> np.ndarray:
    v = (np.arange(RD_DOPPLER_BINS) - RD_ZERO_DOPPLER) * VELOCITY_STEP
    return np.flatnonzero(np.abs(v) < 0.2)


def test_mass_conservation_and_background_vs_signal_separation():
    pos_cols = _fast_pos_cols()
    slow_cols = _slow_cols()
    probs = np.zeros((2, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
    gt = np.zeros((2, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)

    # Background diffuse fast probability in p_0_0.01 far from fast GT row.
    probs[:, 10:30, pos_cols] = 0.002

    # Signal on fast GT row r=60: 5 GT cells and 15 other cells at p=0.15 (in p_0.10_0.25).
    gt_cols = pos_cols[:5]
    row_cols = pos_cols[:20]
    gt[:, 60, gt_cols] = True
    probs[:, 60, row_cols] = 0.15

    # Strong slow anchor on r=60.
    gt[:, 60, slow_cols[0]] = True
    probs[:, 60, slow_cols[0]] = 0.80

    acc = SpeedCalibrationAccumulator(seed=123)
    acc.update(probs, gt)
    rep = acc.report()

    assert rep['protocol'] == CALIBRATION_PROTOCOL
    assert rep['evaluated_frames'] == 2
    assert rep['non_empty_gt_frames'] == 2

    # Conservation across probability bins and mass regions for every bucket.
    for bname, b in rep['buckets'].items():
        pbin_exp_sum = sum(b['probability_bins'][p]['expected_mass_per_frame'] for p in PROB_BIN_LABELS)
        pbin_gt_sum = sum(b['probability_bins'][p]['gt_per_frame'] for p in PROB_BIN_LABELS)
        assert pbin_exp_sum == pytest.approx(b['mean_expected_cells'], rel=1e-6, abs=1e-6)
        assert pbin_gt_sum == pytest.approx(b['mean_gt_cells'], rel=1e-6, abs=1e-6)
        for plabel in PROB_BIN_LABELS:
            pb = b['probability_bins'][plabel]
            reg_sum = sum(pb['mass_by_region'][r]['mass_per_frame'] for r in MASS_REGION_NAMES)
            assert reg_sum == pytest.approx(pb['expected_mass_per_frame'], rel=1e-6, abs=1e-6)

    # Partition buckets sum exactly to global and cumulative buckets.
    part_names = [k for k, v in rep['buckets'].items() if v['kind'] == 'partition']
    assert sum(rep['buckets'][k]['mean_expected_cells'] for k in part_names) == pytest.approx(
        rep['buckets']['global']['mean_expected_cells'], rel=1e-6
    )
    assert sum(rep['buckets'][k]['gt_cells'] for k in part_names) == rep['buckets']['global']['gt_cells']
    assert rep['buckets']['abs_2_plus']['mean_expected_cells'] == pytest.approx(
        rep['buckets']['abs_ge_2']['mean_expected_cells'], rel=1e-6
    )
    assert (
        rep['buckets']['abs_1_2']['mean_expected_cells'] + rep['buckets']['abs_2_plus']['mean_expected_cells']
    ) == pytest.approx(rep['buckets']['abs_ge_1']['mean_expected_cells'], rel=1e-6)

    # Background mass vs signal mass separation in abs_2_plus.
    fast_b = rep['buckets']['abs_2_plus']
    p_low = fast_b['probability_bins']['p_0_0.01']
    p_mid = fast_b['probability_bins']['p_0.10_0.25']
    assert p_low['mass_by_region']['on_background']['fraction_of_pbin_mass'] == pytest.approx(1.0)
    assert p_mid['mass_by_region']['on_background']['fraction_of_pbin_mass'] == pytest.approx(0.0)
    assert p_mid['mean_pred_prob'] == pytest.approx(0.15, abs=1e-5)
    assert p_mid['empirical_positive_rate'] == pytest.approx(5.0 / 20.0, abs=1e-6)


def test_row_regimes_partition_narrowband_broadband_unipolar_and_bipolar():
    pos_cols = _fast_pos_cols()
    neg_cols = _fast_neg_cols()
    probs = np.zeros((1, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
    gt = np.zeros((1, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)

    # Row 20: bilateral narrowband (2 pos + 2 neg = 4 < 10) -> must remain narrowband.
    gt[0, 20, pos_cols[:2]] = True
    gt[0, 20, neg_cols[:2]] = True
    probs[0, 20, pos_cols[:2]] = 0.60
    probs[0, 20, neg_cols[:2]] = 0.60

    # Row 50: broadband unipolar (12 pos >= 10, no neg).
    gt[0, 50, pos_cols[:12]] = True
    probs[0, 50, pos_cols[:12]] = 0.15

    # Row 80: broadband bipolar (8 pos + 6 neg = 14 >= 10, both signs).
    gt[0, 80, pos_cols[:8]] = True
    gt[0, 80, neg_cols[:6]] = True
    probs[0, 80, pos_cols[:8]] = 0.12
    probs[0, 80, neg_cols[:6]] = 0.12
    # Place one primary-threshold hit 3 Doppler bins away from pos_cols[7] on row 80.
    probs[0, 80, pos_cols[10]] = 0.40

    acc = SpeedCalibrationAccumulator(broadband_min_vbins=10, primary_threshold=0.25, seed=7)
    acc.update(probs, gt)
    reg = acc.report()['fast_row_regimes']

    assert set(reg.keys()) == set(ROW_REGIME_NAMES)
    assert reg['narrowband']['gt_cells'] == 4
    assert reg['narrowband']['active_rows'] == 1
    assert reg['narrowband']['recall_at_primary']['exact'] == pytest.approx(1.0)
    assert reg['narrowband']['row_pred_primary_over_gt'] == pytest.approx(1.0)

    assert reg['broadband_unipolar']['gt_cells'] == 12
    assert reg['broadband_unipolar']['active_rows'] == 1
    assert reg['broadband_unipolar']['recall_at_primary']['exact'] == pytest.approx(0.0)
    assert reg['broadband_unipolar']['row_expected_over_gt'] == pytest.approx(0.15, abs=1e-5)
    assert reg['broadband_unipolar']['row_pred010_over_gt'] == pytest.approx(1.0)

    assert reg['broadband_bipolar']['gt_cells'] == 14
    assert reg['broadband_bipolar']['active_rows'] == 1
    assert reg['broadband_bipolar']['recall_at_primary']['exact'] == pytest.approx(0.0)
    assert reg['broadband_bipolar']['recall_at_primary']['r1_vfast'] == pytest.approx(1.0)
    assert reg['broadband_bipolar']['recall_at_primary']['r1_v5'] > 0.0
    assert reg['broadband_bipolar']['row_pred_primary_over_gt'] == pytest.approx(1.0 / 14.0)


def test_decoders_compare_threshold_truncation_vs_bernoulli_and_determinism():
    pos_cols = _fast_pos_cols()
    slow_cols = _slow_cols()
    n_frames = 40
    probs = np.zeros((n_frames, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
    gt = np.zeros((n_frames, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)

    # 4 confident slow GT cells at p=0.90.
    gt[:, 40:44, slow_cols[0]] = True
    probs[:, 40:44, slow_cols[0]] = 0.90

    # Diluted broadband fast row: 30 candidate fast bins at p=0.15 (expected=4.5), 5 GT cells.
    cand = pos_cols[:30]
    gt[:, 60, cand[:5]] = True
    probs[:, 60, cand] = 0.15

    acc1 = SpeedCalibrationAccumulator(seed=999)
    acc1.update(probs, gt)
    rep1 = acc1.report()

    acc2 = SpeedCalibrationAccumulator(seed=999)
    acc2.update(probs, gt)
    rep2 = acc2.report()
    assert rep1 == rep2

    assert set(rep1['decoders'].keys()) == set(DECODER_NAMES)

    d_t25 = rep1['decoders']['thresh_0.25']
    d_t10 = rep1['decoders']['thresh_0.10']
    d_hyb_t10 = rep1['decoders']['hybrid_slow025_fast_thresh010']
    d_hyb_b05 = rep1['decoders']['hybrid_slow025_fast_bern005']

    # Threshold 0.25 misses every diluted fast cell.
    assert d_t25['buckets']['abs_2_plus']['mean_predicted_cells'] == pytest.approx(0.0)
    assert d_t25['buckets']['abs_2_plus']['exact']['recall'] == pytest.approx(0.0)

    # Threshold 0.10 floods all 30 fast cells (6x over-prediction).
    assert d_t10['buckets']['abs_2_plus']['mean_predicted_cells'] == pytest.approx(30.0)
    assert d_hyb_t10['buckets']['abs_2_plus']['mean_predicted_cells'] == pytest.approx(30.0)

    # Hybrid Bernoulli(p >= 0.05) recovers ~4.5 fast cells per frame while preserving slow cells identically.
    assert d_hyb_b05['buckets']['abs_0_0.2'] == d_t25['buckets']['abs_0_0.2']
    fast_n = d_hyb_b05['buckets']['abs_2_plus']['mean_predicted_cells']
    assert 3.0 <= fast_n <= 6.0
    assert d_hyb_b05['discrete_doppler_mass_tv'] < d_t25['discrete_doppler_mass_tv']


def test_parse_checkpoint_specs_and_validation():
    parsed = parse_checkpoint_specs(['a=runs/a.pt', 'runs/b/last.pt'])
    assert parsed == [('a', Path('runs/a.pt')), ('last', Path('runs/b/last.pt'))]

    with pytest.raises(ValueError, match='Duplicate'):
        parse_checkpoint_specs(['a=x.pt', 'a=y.pt'])
    with pytest.raises(ValueError, match='Invalid'):
        parse_checkpoint_specs(['=x.pt'])
    with pytest.raises(ValueError, match='primary_threshold'):
        SpeedCalibrationAccumulator(primary_threshold=1.0)
    with pytest.raises(ValueError, match='broadband_min_vbins'):
        SpeedCalibrationAccumulator(broadband_min_vbins=0)
