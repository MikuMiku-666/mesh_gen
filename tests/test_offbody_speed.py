import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from radar_diffusion import offbody_speed
from radar_diffusion.fmcw import VELOCITY_STEP


def _report(tmp_path, monkeypatch):
    class Geometry:
        def __init__(self, _path, *, surface_points):
            self.metadata = {'asset_sha256': 'matching-asset'}

        def world_mesh(self, frame, *, projected_geometry):
            joints = np.zeros((24, 3))
            joints[offbody_speed.ARMS[0], 0] = np.arange(4) * .1
            return dict(vertices=joints.copy(), joints=joints)

    monkeypatch.setattr(offbody_speed, 'SMPLGeometry', Geometry)
    sequence = 'collection/normal_s_people1_fast_move_waving_001'
    path = tmp_path / sequence / 'smpl' / 'smpl.json'
    path.parent.mkdir(parents=True)
    content = json.dumps(dict(frames=[dict(frame_index=12), dict(frame_index=13)]))
    path.write_text(content, encoding='utf-8')
    arm = [[.10, .02, 0., 2.5]]
    cluster = [[.85 + .1 * i, .5, 0., -2.6] for i in range(5)]
    isolated = [[1.7, .5, 0., 2.7]]
    measured = np.array(arm + cluster + isolated)
    data = dict(frame_indices=np.array([12, 13]), label_valid=np.array([True, True]),
                offsets=np.array([0, len(measured), len(measured) + 1]),
                attributes=np.vstack((measured, [0., 0., 0., 0.])))
    index = dict(source_root=str(tmp_path), geometry={'asset_sha256': 'matching-asset'},
                 sequences={sequence: {'smpl_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}})
    base = SimpleNamespace(index=index, _load=lambda _: data)
    return offbody_speed.FastOffbodyReport(base, 'unused.pkl'), sequence, path, measured


def test_offbody_shapes_distinguish_clusters_from_isolated_points(tmp_path, monkeypatch):
    report, sequence, _, measured = _report(tmp_path, monkeypatch)
    radar = np.array([0., 0., 2.4])
    frame = report.prepare_frame(sequence, 12, radar)
    report.add_prediction(frame, measured[:, :3], measured[:, 3])
    fast = report.report()['overall']['fast_recall']
    assert [fast[name]['gt_points'] for name in ('near_arm', 'offbody', 'offbody_cluster')] == [1, 6, 5]
    assert all(row['joint_recall_5cm_1bin'] == 1. for row in fast.values())
    gt = report.report()['by_action']['move_waving']['gt']
    assert gt['points'] == 7
    assert gt['cluster_points'] == 5
    assert gt['points_per_cluster']['p50'] == 5
    assert sum(gt['cluster_signed_velocity_counts']) == 5
    assert sum(gt['cluster_slant_range_counts']) == 5


def test_offbody_counts_gt_once_and_joint_recall_per_draw(tmp_path, monkeypatch):
    report, sequence, _, measured = _report(tmp_path, monkeypatch)
    radar = np.array([0., 0., 2.4])
    frame = report.prepare_frame(sequence, 12, radar)
    report.add_prediction(frame, measured[:, :3], measured[:, 3])
    another_draw = measured[:, 3].copy()
    another_draw[1:6] *= -1.
    another_draw[0] += VELOCITY_STEP + .01
    repeated = report.prepare_frame(sequence, 12, radar)
    report.add_prediction(repeated, measured[:, :3], another_draw)
    empty = report.prepare_frame(sequence, 13, radar)
    report.add_prediction(empty, np.empty((0, 3)), np.empty(0))

    overall = report.report()['overall']
    assert overall['gt']['frames'] == 2
    assert overall['gt']['points'] == 7
    assert overall['gt']['cluster_frame_fraction'] == .5
    assert overall['generated']['frames'] == 3
    assert overall['generated']['cluster_frame_fraction'] == pytest.approx(2 / 3)
    assert overall['cluster_slant_range_w1_m'] == pytest.approx(0.)
    assert overall['cluster_signed_velocity_w1_mps'] > 0.
    cluster = overall['fast_recall']['offbody_cluster']
    assert cluster['gt_points'] == 10
    assert cluster['xyz_recall_5cm'] == 1.
    assert cluster['joint_recall_5cm_1bin'] == .5
    assert overall['fast_recall']['near_arm']['joint_recall_5cm_1bin'] == .5


def test_offbody_rejects_smpl_labels_that_differ_from_the_cache(tmp_path, monkeypatch):
    report, sequence, path, _ = _report(tmp_path, monkeypatch)
    path.write_text('{"frames": []}', encoding='utf-8')
    with pytest.raises(ValueError, match='cache-matched SMPL'):
        report.prepare_frame(sequence, 12, [0., 0., 2.4])
