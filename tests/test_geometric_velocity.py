import json

import numpy as np
import pytest

from radar_diffusion.geometric_velocity import nearest_radial_velocity, surface_radial_velocity
from radar_diffusion.evaluate_geometric_velocity import distance_groups, new_totals, accumulate, finish
from radar_diffusion.video_render import _geometric_radial_velocities


def test_unrestricted_extrapolation_preserves_near_points_and_projects_at_query():
    points = np.array([[1.1, 0, 0], [10., 0, 0], [1., 1., 0]])
    before = points.copy()
    anchors, velocity = np.array([[1., 0, 0]]), np.array([[2., 0, 0]])
    old = nearest_radial_velocity(points, anchors, velocity, np.zeros(3), max_distance_m=.15)
    new = nearest_radial_velocity(points, anchors, velocity, np.zeros(3))
    assert old['valid'].tolist() == [True, False, False]
    assert np.isnan(old['velocity'][1:]).all()
    np.testing.assert_allclose(new['velocity'], [2., 2., np.sqrt(2.)])
    np.testing.assert_array_equal(new['velocity'][old['valid']], old['velocity'][old['valid']])
    np.testing.assert_array_equal(points, before)
    assert new['nearest_anchor'].tolist() == [0, 0, 0]
    toward = nearest_radial_velocity(points, anchors, velocity, np.zeros(3),
                                    positive_direction='toward', csv_units_per_mps=100.)
    np.testing.assert_allclose(toward['velocity'], -100 * new['velocity'])


def test_missing_geometry_sight_and_empty_cloud_are_not_zero_velocity():
    params = [np.array([[0., 0, 0], [1., 0, 0]]), np.array([[1., 0, 0]]),
              np.array([[2., 0, 0]]), np.zeros(3)]
    result = nearest_radial_velocity(*params)
    assert result['valid'].tolist() == [False, True]
    assert np.isnan(result['velocity'][0])
    empty = nearest_radial_velocity(np.empty((0, 3)), *params[1:])
    assert empty['velocity'].shape == (0,)
    absent = nearest_radial_velocity(params[0], np.empty((0, 3)), np.empty((0, 3)), params[3])
    assert not absent['valid'].any() and np.isnan(absent['velocity']).all()
    assert (absent['nearest_anchor'] == -1).all()


def test_surface_adapter_preserves_scaling_and_world_translation():
    surface = np.zeros((2, 22))
    surface[:, :3] = [[2., 0., 0.], [4., 0., 0.]]
    surface[:, 15:18] = [[1., -1., 0.], [2., -1., 0.]]
    surface[:, 18:21] = [[2., 0., 0.], [-3., 0., 0.]]
    points = np.array([[10., 2., 0.]])
    predicted = surface_radial_velocity(points, surface, .5)
    world = nearest_radial_velocity(points*.5 + [10., 20., 30.],
        surface[:, :3]*.5 + [10., 20., 30.], surface[:, 18:21], [10., 21., 30.])
    np.testing.assert_allclose(predicted['velocity'], world['velocity'])
    assert predicted['nearest_anchor'].tolist() == [1]
    with pytest.raises(ValueError, match='22D'):
        surface_radial_velocity(points, surface[:, :18], .5)


def test_distance_groups_and_coverage_do_not_score_missing_as_zero():
    membership = distance_groups(np.array([0., .15, .2, .30, .31]))
    assert membership['le_15cm'].tolist() == [True, True, False, False, False]
    assert membership['gt_15_le_30cm'].tolist() == [False, False, True, True, False]
    assert membership['gt_30cm'].tolist() == [False, False, False, False, True]
    totals = new_totals()
    accumulate(totals, np.array([1., 100.]), np.array([2., np.nan]), np.array([True, False]), .2)
    report = finish(totals)
    assert report['mae'] == 1. and report['coverage'] == .5
    assert report['moving_sign_accuracy'] == 1.
    assert finish(new_totals())['mae'] is None
    json.dumps(report, allow_nan=False)


def test_saved_video_can_color_far_points_without_retraining():
    data = dict(vertices=np.array([[[1., 0., 0.]], [[2., 0., 0.]]]),
        timestamps=np.array([0., 1.]), frame_indices=np.array([1, 2]),
        metadata={'radar_position_m': [0., 0., 0.]},
        gt_points=np.array([[5., 0., 0.], [5., 0., 0.]]), gt_offsets=np.array([0, 1, 2]),
        generated_points=np.tile([[6., 0., 0.]], (4, 1)), generated_offsets=np.array([0, 1, 2, 3, 4]))
    assert all(np.isnan(x).all() for x in _geometric_radial_velocities(data, .15))
    assert all(np.allclose(x, -1.) for x in _geometric_radial_velocities(data, None))
