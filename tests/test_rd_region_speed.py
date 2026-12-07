"""Region attribution of measured RD returns and radial-speed window comparisons."""

import numpy as np
import pytest

from radar_diffusion.fmcw import VELOCITY_STEP
from radar_diffusion.rd_angle_parts import PART_NAMES
from radar_diffusion.rd_init import (RD_DOPPLER_BINS, RD_ZERO_DOPPLER, backproject_gt_rd,
                                     compute_vertex_velocity)
from radar_diffusion.rd_region_speed import (DISTANCE_HIST_STEP_M, RATIO_HIST_STEP,
                                             REGION_SPEED_PROTOCOL,
                                             RegionSpeedAccumulator,
                                             dominant_radial, histogram_edges, histogram_index,
                                             nearest_vertex, part_labels, point_rd_bins,
                                             quantile_from_counts, radial_unit, velocity_flavors)
from tools.analyze_rd_region_speed import _arguments


def test_velocity_flavors_match_the_stored_window_and_one_sided_differences():
    current = np.array([[0., 0., 0.], [1., 0., 0.]])
    previous = np.array([[-0.2, 0., 0.], [1., 0., 0.]])
    following = np.array([[0.4, 0., 0.], [1., 0., 0.]])
    prev_neighbor, next_neighbor = (0.1, previous), (0.2, following)
    flavors = velocity_flavors(current, prev_neighbor, next_neighbor)
    central, spread = compute_vertex_velocity(current, prev_neighbor, next_neighbor)
    np.testing.assert_allclose(flavors['central'], central)
    np.testing.assert_allclose(flavors['spread'], spread)
    np.testing.assert_allclose(flavors['forward'], (following - current) / 0.2)
    np.testing.assert_allclose(flavors['backward'], (current - previous) / 0.1)
    np.testing.assert_allclose(flavors['central'][0], (following - previous)[0] / 0.3)

    single = velocity_flavors(current, prev_neighbor, None)
    assert single['forward'] is None
    np.testing.assert_allclose(single['central'], (current - previous) / 0.1)
    np.testing.assert_allclose(single['spread'], np.zeros_like(current))
    with pytest.raises(ValueError, match='At least one valid temporal neighbor'):
        velocity_flavors(current, None, None)


def test_dominant_radial_keeps_the_sign_of_the_faster_side():
    assert dominant_radial(np.array([1.0, -0.5]), np.array([0.2, -2.0])).tolist() == [1.0, -2.0]
    with pytest.raises(ValueError, match='same shape'):
        dominant_radial(np.zeros(2), np.zeros(3))


def test_point_bins_match_backprojection_with_placeholders_and_out_of_grid_points():
    rng = np.random.default_rng(0)
    origin = np.array([2.4, 0.3, 2.275])
    rows = np.column_stack([rng.uniform(-1, 1, 60), rng.uniform(-1, 1, 60),
                            rng.uniform(0.2, 1.8, 60), rng.uniform(-3.5, 3.5, 60)])
    rows = np.vstack([rows, np.zeros((1, 4)), [[0.1, 0.1, 1.0, 9.0]]])
    valid = rows[(rows != 0.0).any(axis=1)]
    r_bin, v_bin, in_grid = point_rd_bins(valid[:, :3], valid[:, 3], origin)
    gt = backproject_gt_rd(rows, origin)
    cells, counts = np.unique(r_bin[in_grid] * RD_DOPPLER_BINS + v_bin[in_grid], return_counts=True)
    np.testing.assert_array_equal(cells, gt['cells'].astype(np.int64))
    np.testing.assert_array_equal(counts, gt['counts'].astype(np.int64))
    assert gt['placeholder_zero_rows'] == 1
    assert gt['out_of_bounds_points'] == 1
    assert in_grid.sum() == gt['in_bounds_points']

    direction, slant = radial_unit(valid[:, :3], origin)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), 1.0)
    np.testing.assert_allclose(slant, np.linalg.norm(valid[:, :3] - origin, axis=1))


def test_part_labels_follow_the_bone_protocol():
    joints = np.zeros((24, 3))
    joints[:, 2] = -10.0
    joints[20] = [1.0, 0., 0.]
    joints[22] = [1.2, 0., 0.]
    labels = part_labels(np.array([[1.1, 0., 0.], [1.1, 0., 5.0]]), joints)
    assert PART_NAMES[labels[0]] == 'left_hand'
    assert PART_NAMES[labels[1]] == 'unmatched'
    assert part_labels(np.zeros((0, 3)), joints).shape == (0,)


def test_nearest_vertex_returns_the_closest_vertex():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    index, distance = nearest_vertex(np.array([[0.9, 0.1, 0.], [2.5, 0., 0.]]), vertices)
    assert index.tolist() == [1, 2]
    np.testing.assert_allclose(distance, [np.hypot(0.1, 0.1), 0.5])
    assert nearest_vertex(np.zeros((0, 3)), vertices)[0].shape == (0,)


def test_histogram_quantiles_interpolate_and_clip_at_the_last_edge():
    edges = histogram_edges(0.5, 2.0)
    np.testing.assert_allclose(edges, [0.5, 1.0, 1.5, 2.0])
    assert histogram_index(np.array([0.1, 0.5, 2.0, 7.0]), edges).tolist() == [0, 1, 4, 4]
    assert quantile_from_counts(np.zeros(5, dtype=np.int64), edges, 0.5) is None
    assert quantile_from_counts(np.array([1, 1, 1, 1, 0]), edges, 0.5) == pytest.approx(1.0)
    assert quantile_from_counts(np.array([0, 0, 0, 0, 5]), edges, 0.9) == pytest.approx(2.0)


def _frame(labels, gt_bins, gt_radial, vr_central, vr_dominant, distance=0.01):
    size = len(labels)
    zeros = np.zeros(size)
    return dict(labels=np.asarray(labels), gt_bins=np.asarray(gt_bins), gt_radial=np.asarray(gt_radial),
                vr_central=np.asarray(vr_central), vr_forward=np.asarray(vr_dominant),
                vr_backward=np.asarray(vr_dominant), vr_dominant=np.asarray(vr_dominant),
                vr_spread=zeros, distance=np.full(size, distance))


def test_accumulator_buckets_coverage_and_ratio():
    hand, torso = PART_NAMES.index('left_hand'), PART_NAMES.index('torso')
    fast = 20 * VELOCITY_STEP
    accumulator = RegionSpeedAccumulator()
    accumulator.update(_frame([hand, hand, torso], [84, 84, 84], [fast, fast, fast],
                              [0.5 * fast] * 3, [fast] * 3))
    report = accumulator.report()
    assert report['gt_points'] == 3
    assert report['parts']['left_hand']['gt_points'] == 2
    bucket = report['parts']['left_hand']['buckets']['abs_1_2']
    assert bucket['gt_points'] == 2
    assert bucket['fraction_of_part'] == 1.0
    assert bucket['fraction_of_bucket'] == pytest.approx(2 / 3)
    assert bucket['coverage']['dominant']['tol0'] == 1.0
    assert bucket['coverage']['dominant_x1']['tol0'] == 1.0
    assert bucket['coverage']['central']['tol0'] == 0.0
    assert bucket['coverage']['central']['tol5'] == 0.0
    assert bucket['coverage']['dominant_x2']['tol0'] == 0.0
    assert bucket['ratio_gt_over_dominant']['p50'] == pytest.approx(1.0, abs=RATIO_HIST_STEP)
    assert bucket['nearest_vertex_distance_m']['p50'] == pytest.approx(0.01, abs=DISTANCE_HIST_STEP_M)
    assert bucket['over_15cm'] == 0.0
    assert bucket['over_30cm'] == 0.0
    far = RegionSpeedAccumulator()
    far.update(_frame([hand], [84], [fast], [fast], [fast], distance=0.35))
    far_bucket = far.report()['parts']['left_hand']['buckets']['abs_1_2']
    assert far_bucket['over_15cm'] == 1.0
    assert far_bucket['over_30cm'] == 1.0
    assert far_bucket['nearest_vertex_distance_m']['p50'] == pytest.approx(0.35, abs=DISTANCE_HIST_STEP_M)
    assert bucket['sign_agreement'] == 1.0
    assert report['parts']['left_hand']['buckets']['abs_ge_1']['gt_points'] == 2
    assert report['parts']['unmatched']['gt_points'] == 0
    assert report['parts']['unmatched']['buckets']['abs_1_2']['coverage']['dominant']['tol0'] is None


def test_accumulator_merge_matches_pooled_updates():
    hand = PART_NAMES.index('left_hand')
    fast = 40 * VELOCITY_STEP
    first = RegionSpeedAccumulator()
    second = RegionSpeedAccumulator()
    pooled = RegionSpeedAccumulator()
    frame = _frame([hand, hand], [104, 104], [fast, fast], [fast, fast], [fast, fast])
    first.update(frame)
    second.update(frame)
    pooled.update(frame)
    pooled.update(frame)
    first.merge(second)
    assert first.report() == pooled.report()
    assert first.metadata()['version'] == REGION_SPEED_PROTOCOL
    assert first.report()['parts']['left_hand']['buckets']['abs_2_plus']['coverage']['dominant']['tol0'] == 1.0


def test_accumulator_rejects_invalid_scales_and_tolerances():
    with pytest.raises(ValueError, match='Scales must be finite and positive'):
        RegionSpeedAccumulator(scales=(0.0, 1.0))
    with pytest.raises(ValueError, match='Tolerances must be nonnegative'):
        RegionSpeedAccumulator(tolerances=(-1,))
    with pytest.raises(ValueError, match='strictly increasing'):
        RegionSpeedAccumulator(edges=(2.0, 1.0))


def test_tool_arguments_reject_invalid_scales():
    base = ['--cache', 'a', '--data-root', 'b', '--smpl-model', 'c', '--output', 'd']
    with pytest.raises(SystemExit):
        _arguments(base + ['--scales', '0', '1'])
    with pytest.raises(SystemExit):
        _arguments(base + ['--max-frames-per-sequence', '-1'])
    assert _arguments(base).max_frames_per_sequence == 400
    assert _arguments(base).arm_gate_split is False
    assert _arguments(base + ['--arm-gate-split']).arm_gate_split is True
