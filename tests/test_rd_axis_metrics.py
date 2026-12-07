"""Axis diagnostics distinguish joint hits from separate, unrelated predictions."""

import numpy as np
import pytest

from radar_diffusion.rd_axis_metrics import AXIS_RADII, RDAxisCoverage


def _cases():
    gt = np.zeros((6, 128, 128), dtype=bool)
    pred = np.zeros_like(gt)
    gt[:5, 20, 100] = True
    gt[5, 0, 0] = True
    pred[0, 20, 64] = True  # Range support from a static return, wrong Doppler.
    pred[1, 25, 100] = True  # Correct Doppler, 5 range bins away.
    pred[2, 20, 64] = pred[2, 30, 100] = True  # Both axes supported, no joint hit.
    pred[3, 21, 99] = True  # One neighbor satisfies both axes.
    pred[5, 127, 127] = True  # Opposite corner must not wrap around.
    return pred, gt


def test_joint_coverage_grid_matches_brute_force_and_failure_partition():
    pred, gt = _cases()
    analysis = RDAxisCoverage()
    analysis.update(pred, gt)
    report = analysis.report(.25)
    all_points = report['buckets']['all']
    expected = np.zeros((len(AXIS_RADII), len(AXIS_RADII)), dtype=int)
    for f, r, v in zip(*np.nonzero(gt)):
        rp, vp = np.nonzero(pred[f])
        for i, dr in enumerate(AXIS_RADII):
            for j, dv in enumerate(AXIS_RADII):
                expected[i, j] += np.any((np.abs(rp - r) <= (128 if dr is None else dr))
                                         & (np.abs(vp - v) <= (128 if dv is None else dv)))
    np.testing.assert_array_equal(all_points['hit_counts'], expected)
    assert all_points['recall_grid'][1][1] == pytest.approx(1 / 6)
    assert {k: x['gt_cells'] for k, x in all_points['failure_partition'].items()} == dict(
        joint_within_1=1, range_support_only=1, doppler_support_only=1,
        both_axes_supported_but_not_joint=1, neither_axis_supported=2)
    assert sum(x['fraction'] for x in all_points['failure_partition'].values()) == pytest.approx(1.)
    assert all_points['range_1_support_from_fast_predictions'] == {'1': 1 / 6, '2': 1 / 6}
    # All six GT points happen to be fast; GT bucketing does not filter predictions first.
    assert report['buckets']['abs_ge_2']['hit_counts'] == all_points['hit_counts']


def test_nearest_distances_keep_no_candidates_separate_and_are_streamable():
    pred, gt = _cases()
    analysis = RDAxisCoverage()
    analysis.update(pred, gt)
    report = analysis.report(.25)
    distance = report['buckets']['all']['nearest_axis_distances']
    r = distance['range_given_doppler_1']
    assert r['candidate_gt_cells'] == 3 and r['no_candidate_gt_cells'] == 3
    assert r['mean_bins'] == pytest.approx(16 / 3)
    assert r['p50_bins'] == 5 and r['p90_bins'] == 10
    v = distance['doppler_given_range_1']
    assert v['candidate_fraction'] == .5
    assert v['mean_bins'] == pytest.approx(73 / 3)
    empty = report['buckets']['zero']
    assert empty['gt_cells'] == 0 and empty['recall_grid'][0][0] is None
    assert empty['nearest_axis_distances']['range_any_doppler']['p50_bins'] is None
    streamed = RDAxisCoverage()
    streamed.update(pred[:3], gt[:3])
    streamed.update(pred[3:], gt[3:])
    assert streamed.report(.25) == report


def test_empty_gt_and_missing_predictions_are_not_zero_distance_hits():
    analysis = RDAxisCoverage()
    empty = np.zeros((1, 128, 128), dtype=bool)
    analysis.update(empty, empty)
    gt = empty.copy()
    gt[0, 127, 127] = True
    analysis.update(empty, gt)
    report = analysis.report(.25)
    assert report['evaluated_frames'] == 2
    all_points = report['buckets']['all']
    assert all_points['recall_grid'][-1][-1] == 0.
    assert all_points['nearest_axis_distances']['range_any_doppler']['candidate_fraction'] == 0.
    assert all_points['nearest_axis_distances']['range_any_doppler']['p50_bins'] is None
