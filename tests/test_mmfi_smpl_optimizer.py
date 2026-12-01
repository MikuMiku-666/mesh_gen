from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from radar_diffusion.data import smpl_features
from radar_diffusion.fit_mmfi_smpl import partition_sequences_by_subject
from radar_diffusion.geometry import SMPLGeometry, _load_asset
from radar_diffusion.mmfi_mount import LIDAR_FLOOR_PLANES
from radar_diffusion.mmfi_smpl_optimizer import (
    crop_lidar_floor_aware,
    fit_sequence_smpl_v2,
    initialize_sequence_frames,
    keypoints_to_lidar_axes,
    smpl_to_mmfi17,
)


_LOCAL_SMPL = Path(__file__).resolve().parents[1] / '.tmp_v4' / 'SMPL_NEUTRAL.pkl'
_SERVER_SMPL = Path('/mnt/data/lzy/workspace/mesh_gen/assets/smpl/SMPL_NEUTRAL.pkl')
SMPL_ASSET = _LOCAL_SMPL if _LOCAL_SMPL.is_file() else _SERVER_SMPL


def test_smpl_to_mmfi17_matches_neutral_mid_hip():
    if not SMPL_ASSET.is_file():
        pytest.skip('Neutral SMPL asset not present')
    asset = _load_asset(SMPL_ASSET)
    verts = torch.from_numpy(asset['v_template'][None]).float()
    joints = torch.from_numpy((asset['J_regressor'] @ asset['v_template'])[None]).float()
    mapped = smpl_to_mmfi17(joints, verts)
    assert mapped.shape == (1, 17, 3)
    expected_mid_hip = 0.5 * (joints[0, 1] + joints[0, 2])
    torch.testing.assert_close(mapped[0, 0], expected_mid_hip)


def test_crop_lidar_floor_aware_keeps_lower_legs_under_z_offset():
    a, b, c = LIDAR_FLOOR_PLANES['E01']
    x0, y0 = 3.0, 0.0
    floor_z = a * x0 + b * y0 + c
    # Floating RGB keypoints (+0.30 m above true LiDAR body)
    kp = np.zeros((1, 17, 3), dtype=np.float32)
    kp[0, :, 0] = x0
    kp[0, :, 1] = y0
    kp[0, :, 2] = np.linspace(floor_z + 0.40, floor_z + 1.95, 17)

    # True LiDAR points: ankle points at floor + 0.12 m, torso at floor + 1.0 m,
    # floor clutter at floor + 0.01 m, and distant wall outlier at x + 1.5 m.
    cloud = np.array([
        [x0, y0, floor_z + 0.12],
        [x0 + 0.05, y0 - 0.05, floor_z + 0.25],
        [x0, y0, floor_z + 1.00],
        [x0, y0, floor_z + 0.01],       # floor -> dropped
        [x0 + 1.5, y0, floor_z + 1.00], # background -> dropped
    ], dtype=np.float32)

    cropped, = crop_lidar_floor_aware([cloud], kp, 'E01/S01/A01', min_lidar_points=2)
    assert len(cropped) == 3
    np.testing.assert_allclose(cropped[:, 2], [floor_z + 0.12, floor_z + 0.25, floor_z + 1.00], atol=1e-5)


def test_partition_sequences_by_subject_covers_all_1080_disjointly():
    sequences = [
        f'E{(s - 1) // 10 + 1:02d}/S{s:02d}/A{a:02d}'
        for s in range(1, 41)
        for a in range(1, 28)
    ]
    shard0 = partition_sequences_by_subject(sequences, 2, 0)
    shard1 = partition_sequences_by_subject(sequences, 2, 1)
    assert len(shard0) == 20
    assert len(shard1) == 20
    s0 = [seq for _, seqs in shard0 for seq in seqs]
    s1 = [seq for _, seqs in shard1 for seq in seqs]
    assert len(s0) == 540 and len(s1) == 540
    assert set(s0).isdisjoint(set(s1))
    assert set(s0) | set(s1) == set(sequences)


def test_fit_sequence_smpl_v2_recovers_z_offset_and_valid_geometry():
    if not SMPL_ASSET.is_file():
        pytest.skip('Neutral SMPL asset not present locally')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    asset = _load_asset(SMPL_ASSET)
    geom = SMPLGeometry(SMPL_ASSET, surface_points=6)
    seq = 'E01/S01/A01'
    a, b, c = LIDAR_FLOOR_PLANES['E01']
    n = 16
    rng = np.random.default_rng(42)

    # Build a smooth standing/arm-raise sequence grounded on the E01 floor.
    root_rot = Rotation.from_euler('xyz', [np.pi / 2, 0.0, np.pi]).as_rotvec()
    x0, y0 = 3.0, 0.0
    floor_z = a * x0 + b * y0 + c
    # SMPL template lowest vertex y is -1.0708 in rest frame -> standing on floor_z
    th_base = np.array([x0, y0, floor_z + 1.08], dtype=np.float32)

    gt_frames = []
    for t in range(n):
        pose = np.zeros((24, 3), dtype=np.float32)
        pose[16, 2] = 0.25 * np.sin(2 * np.pi * t / n)
        pose[17, 2] = -0.25 * np.sin(2 * np.pi * t / n)
        gt_frames.append(dict(
            frame_index=t + 1,
            persons=[dict(
                id=0,
                poses=pose.reshape(-1).tolist(),
                shapes=[0.0] * 10,
                Rh=root_rot.tolist(),
                Th=th_base.tolist(),
            )],
        ))

    gt_verts = np.stack([geom.world_mesh(f)['vertices'] for f in gt_frames])
    gt_joints = np.stack([geom.world_mesh(f)['joints'] for f in gt_frames])
    gt_17 = smpl_to_mmfi17(torch.from_numpy(gt_joints), torch.from_numpy(gt_verts)).numpy()

    # Shift observed keypoints by +0.30 m in Z (simulating MM-Fi RGB-to-LiDAR offset)
    # and convert back through raw->lidar roundtrip to verify keypoints_to_lidar_axes.
    shifted_17 = gt_17 + np.array([0.0, 0.0, 0.30], dtype=np.float32)
    raw_kps = np.stack([-shifted_17[..., 1], -shifted_17[..., 2], shifted_17[..., 0]], axis=-1)
    labels = keypoints_to_lidar_axes(raw_kps)
    np.testing.assert_allclose(labels, shifted_17, atol=1e-5)

    # Sample synthetic LiDAR surface points + a few background outliers
    clouds = []
    for t in range(n):
        idx = rng.choice(len(gt_verts[t]), size=180, replace=False)
        pts = gt_verts[t][idx] + rng.normal(0.0, 0.005, size=(180, 3)).astype(np.float32)
        outliers = np.array([[x0 + 0.30, y0 + 0.30, floor_z + 0.80]], dtype=np.float32)
        clouds.append(np.concatenate([pts, outliers], axis=0))

    cropped = crop_lidar_floor_aware(clouds, labels, seq, min_lidar_points=20)
    init_frames, src = initialize_sequence_frames(asset, labels, cropped, seq, device, livehps_model=None)
    assert src == 'analytic'

    fitted, diag = fit_sequence_smpl_v2(
        asset, np.arange(1, n + 1), labels, cropped, seq, device,
        initial_frames=init_frames, fixed_shape=[0.0] * 10,
        coarse_steps=60, refine_steps=80, polish_steps=30, nn_refresh=2,
    )

    assert len(fitted) == n
    assert diag['kp_trans_m'][2] == pytest.approx(-0.30, abs=0.04)
    assert diag['aligned_joint_mean_m'] < 0.025
    assert diag['lidar_to_vertex_median_m'] < 0.025
    assert diag['joint_only_frames'] == []
    for frame in fitted:
        p = frame['persons'][0]
        assert p['poses'][:3] == [0.0, 0.0, 0.0]
        mesh = geom.world_mesh(frame)
        assert np.isfinite(mesh['vertices']).all()

    times = np.arange(1, n + 1) / 10.0
    feats, _, valid, _, _ = smpl_features(fitted, times, radar_position=(0.0, 0.0, 0.0))
    assert valid.all()
    assert np.isfinite(feats).all()
