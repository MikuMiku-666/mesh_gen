"""Regression checks for velocity sign, zero detections and fair lag controls."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from tools import audit_velocity_density as audit


def test_opposite_radial_directions_preserve_sign():
    centers = np.array([[[1., 0, 0]], [[.9, 0, 0]], [[1., 0, 0]]])
    radial, valid = audit.anchor_velocities(
        centers, np.ones(3, bool), np.ones(3), np.ones(3, bool),
        [0, 1, 2], np.array([0., .1, .2]), np.zeros(3), .25)
    assert valid.tolist() == [False, True, True]
    np.testing.assert_allclose(radial[1:, 0], [1., -1.])
    diagnostic = audit.paired_velocity_diagnostic(np.array([-2., 2.]), radial[1:, 0])
    assert diagnostic['signed']['pearson'] == pytest.approx(-1.)
    assert diagnostic['slope'] == pytest.approx(-2.)
    assert diagnostic['intercept'] == pytest.approx(0.)


def test_ball_overlap_and_unique_ownership_are_distinct():
    d2 = np.array([[.01**2, .02**2, 1.], [.02**2, .01**2, 2.]])
    ball, nearest, _, distances = audit.local_counts(d2, .1)
    assert ball.tolist() == [2., 2.]
    assert nearest.tolist() == [1., 1.]
    assert sum(nearest) == sum(distances < .1)
    empty = audit.local_counts(np.empty((2, 0)), .1)
    assert empty[0].tolist() == empty[1].tolist() == [0., 0.]


def test_lags_share_targets_without_wrapping_or_crossing_gaps():
    valid = np.array([False, True, True, True, False, True, True, True])
    targets = audit.common_lag_frames(valid, np.ones(8, bool), [-1, 0, 1])
    assert targets.tolist() == [2, 6]
    assert not len(audit.common_lag_frames(valid, np.ones(8, bool), [-30, 0, 30]))


def test_empty_frames_contribute_zero_occupancy_and_share():
    centers = np.tile(np.array([[[1., 0, 0], [1., 1., 0]]]), (3, 1, 1))
    points = [np.empty((0, 4)), np.empty((0, 4)), np.array([[1., 0, 0, -2.]])]
    report = audit.summarize_observations(
        centers, np.ones((3, 2)), np.arange(3)*.1, points,
        np.ones(3, bool), np.array([False, True, True]), np.zeros(3), [.1, .15], [0], .3, .1)
    assert report['common_target_frames'] == 2
    assert report['empty_target_frames'] == 1
    bucket = report['by_lag']['0']['by_radius']['0.1']['associations']['nearest']['speed_bins'][3]
    assert bucket['anchor_frames'] == 4
    assert bucket['detected_probability'] == pytest.approx(.25)
    assert bucket['point_count']['mean'] == pytest.approx(.25)
    assert bucket['frame_point_share']['mean'] == pytest.approx(.25)
    assert report['by_lag']['0']['point_velocity_diagnostic']['signed']['n'] == 1
    json.dumps(report, allow_nan=False)


def test_all_empty_or_no_common_frames_are_serializable():
    for lags in ([0], [-30, 0, 30]):
        report = audit.summarize_observations(
            np.ones((3, 2, 3)), np.zeros((3, 2)), np.arange(3)*.1,
            [np.empty((0, 4)) for _ in range(3)], np.ones(3, bool),
            np.array([False, True, True]), np.zeros(3), [.15], lags, .3, .1)
        json.dumps(report, allow_nan=False)
        assert report['associated_points'] == 0
        if len(lags) == 1:
            assert report['empty_target_frames'] == 2
            assert report['by_lag']['0']['by_radius']['0.15']['associations']['ball']['speed_bins'][0]['detected_probability'] == 0.
        else:
            assert report['common_target_frames'] == 0
            assert report['warning']


def test_zero_v_bin_is_exclusive():
    values = np.array([0., 1e-10, .2, .3, .7, 1.5])
    memberships = np.array(list(audit.masks_for_bins(audit.POINT_V_BINS, values)))
    assert memberships.sum(axis=0).tolist() == [1]*len(values)


def test_sequence_csv_empty_and_signed_v_end_to_end(tmp_path, monkeypatch):
    seq = tmp_path/'sequence'
    (seq/'smpl').mkdir(parents=True)
    (seq/'pointcloud').mkdir()
    (seq/'smpl'/'smpl.json').write_text(json.dumps({'frames': [{}, {}, {}]}))
    (seq/'pointcloud'/'pcdata_aligned.csv').write_text('0,1,0,0,-2\n0.1\n0.2,1,0,0,-2\n')
    centers = np.ones((3, 1, 3))
    centers[:, 0, :] = [[1., 0, 0], [.9, 0, 0], [1., 0, 0]]
    monkeypatch.setattr(audit, 'posed_geometry', lambda geom, frames: (
        centers, None, np.ones(3, bool), np.ones(3), np.ones(3, bool), [0, 1, 2]))
    args = SimpleNamespace(max_frames=100, max_gap=.25, radii=[.15], lags=[0],
                           association_radius=.3, moving_threshold=.1)
    report = audit.audit_sequence(SimpleNamespace(face_indices=np.array([1])), seq,
        'pointcloud/pcdata_aligned.csv', np.zeros(3), args)
    assert report['frames_sampled'] == 3
    assert report['empty_target_frames'] == 1
    assert report['target_frame_indices'] == [1, 2]
    json.dumps(report, allow_nan=False)
