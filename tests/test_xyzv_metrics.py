import json

import numpy as np
import pytest

from radar_diffusion.xyzv_metrics import evaluate_xyzv_pair, velocity_metrics
from radar_diffusion.evaluate_xyzv import summarize


def pair(points, velocity, reference_points=None, reference_velocity=None):
    return evaluate_xyzv_pair(np.asarray(points, float).reshape(-1, 3), np.asarray(velocity, float),
        np.asarray(points if reference_points is None else reference_points, float).reshape(-1, 3),
        np.asarray(velocity if reference_velocity is None else reference_velocity, float),
        np.array([[1., 0., 0.], [2., 0., 0.]]), np.zeros(3))


def test_joint_distribution_detects_wrong_location_velocity_despite_identical_histogram():
    xyz = [[1., 0., 0.], [2., 0., 0.]]
    result = pair(xyz, [1., -1.], xyz, [-1., 1.])
    assert result['velocity_w1_mps'] == 0.
    assert result['sign_mass_tv'] == 0.
    assert result['xyzv_mass_tv_10cm'] == 1.
    assert result['region_velocity_mass_tv'] == 1.
    assert result['range_velocity_mass_tv_25cm'] == 1.


def test_duplicates_retain_mass_and_counts_are_separate():
    xyz, v = [[1., 0., 0.], [2., 0., 0.]], [1., -1.]
    result = pair(xyz*3, v*3, xyz, v)
    assert result['xyzv_mass_tv_10cm'] == 0.
    assert result['velocity_w1_mps'] == 0.
    assert result['generated_points'] == 6 and result['reference_points'] == 2
    permuted = pair(xyz[::-1], v[::-1], xyz, v)
    assert permuted['xyzv_mass_tv_5cm'] == 0.


def test_missing_and_empty_are_reported_without_fake_zero_errors():
    result = pair([[1., 0., 0.]], [np.nan], [[1., 0., 0.]], [0.])
    assert result['generated_velocity_coverage'] == 0.
    assert result['velocity_w1_mps'] is None
    assert result['xyzv_mass_tv_10cm'] == 1.
    empty = pair([], [])
    assert empty['xyzv_mass_tv_10cm'] is None
    assert empty['generated_empty'] == 1.
    assert empty['generated_velocity_coverage'] is None
    assert pair([[1., 0., 0.]], [0.])['generated_velocity_coverage'] == 1.
    json.dumps(result, allow_nan=False)
    json.dumps(empty, allow_nan=False)


def test_sign_thresholds_and_sequence_macro_do_not_weight_long_sequences_more():
    result = velocity_metrics(np.array([-.2, .2]), np.array([0., 0.]))
    assert result['generated_static_fraction'] == 1. and result['sign_mass_tv'] == 0.
    rows = [dict(condition_id='a:1', sequence='a', action='walk', sample_id=i, score=0.) for i in range(3)]
    rows += [dict(condition_id='b:1', sequence='b', action='walk', sample_id=0, score=1.)]
    result = summarize(rows)
    assert result['sequence_macro']['score']['mean'] == pytest.approx(.5)
    assert result['condition_macro']['score']['mean'] == pytest.approx(.5)
