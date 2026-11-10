from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
from scipy import sparse

from radar_diffusion import prepare_mmbody
from radar_diffusion.geometry import (
    GEOMETRY_VERSION,
    JOINT_FEATURE_DIM,
    SURFACE_FEATURE_DIM,
    SMPLGeometry,
    load_projected_geometry,
)


def _synthetic_smpl_asset(path, *, columns=8):
    """A tiny 24-joint LBS model with a grid of independent top faces."""
    face_count = columns * 6
    vertex_count = 24 + face_count * 3
    template = np.zeros((vertex_count, 3), dtype=np.float32)
    template[1] = [1.0, 0.0, 0.0]
    template[2] = [0.0, 1.0, 0.0]
    for joint in range(3, 24):
        template[joint] = [0.01 * joint, 0.25 + 0.005 * joint, 0.1]

    faces = np.empty((face_count, 3), dtype=np.int64)
    x_centers = np.linspace(-1.2, 1.2, columns)
    y_centers = np.linspace(-0.8, 0.8, 6)
    face_index = 0
    for y in y_centers:
        for x in x_centers:
            start = 24 + face_index * 3
            template[start:start + 3] = [
                [x - 0.04, y - 0.04, 0.5],
                [x + 0.04, y - 0.04, 0.5],
                [x - 0.04, y + 0.04, 0.5],
            ]
            faces[face_index] = [start, start + 1, start + 2]
            face_index += 1

    regressor = np.zeros((24, vertex_count), dtype=np.float32)
    regressor[np.arange(24), np.arange(24)] = 1.0
    weights = np.zeros((vertex_count, 24), dtype=np.float32)
    weights[:, 0] = 1.0
    parents = np.zeros(24, dtype=np.uint32)
    parents[1:] = np.arange(23, dtype=np.uint32)
    parents[0] = np.iinfo(np.uint32).max
    asset = {
        "v_template": template,
        "shapedirs": np.zeros((vertex_count, 3, 10), dtype=np.float32),
        "posedirs": np.zeros((vertex_count, 3, 207), dtype=np.float32),
        "J_regressor": regressor,
        "weights": weights,
        "f": faces,
        "kintree_table": np.stack([parents, np.arange(24, dtype=np.uint32)]),
    }
    with open(path, "wb") as stream:
        pickle.dump(asset, stream)
    return template, faces


def _frame(*, frame_index=0, identity=7, rh=(0.0, 0.0, 0.0), root_pose=(0.0, 0.0, 0.0), th=(0.0, 0.0, 0.0)):
    poses = np.zeros((24, 3), dtype=np.float32)
    poses[0] = root_pose
    person = {
        "poses": poses.reshape(1, 72).tolist(),
        "Rh": np.asarray(rh, dtype=np.float32).reshape(1, 3).tolist(),
        "shapes": np.zeros((1, 10), dtype=np.float32).tolist(),
        "Th": np.asarray(th, dtype=np.float32).reshape(1, 3).tolist(),
    }
    if identity is not None:
        person["id"] = identity
    return {"frame_index": frame_index, "persons": [person]}


def test_mmbody_projected_mesh_drives_surface_and_world_mesh(tmp_path, monkeypatch):
    model_path = tmp_path / 'SMPL_NEUTRAL.pkl'
    template, faces = _synthetic_smpl_asset(model_path)
    vertex_count = len(template)
    correspondence = tmp_path / 'transfer.pkl'
    # Reverse the selected source rows and put nonzero weights in the discarded normal block.
    transfer = sparse.coo_matrix((np.ones(2 * vertex_count),
        (np.tile(np.arange(vertex_count), 2),
         np.r_[np.arange(vertex_count)[::-1], 10475 + np.arange(vertex_count)])),
        shape=(vertex_count, 2 * 10475))
    correspondence.write_bytes(pickle.dumps({'mtx': transfer}))
    project, geometry_rows = prepare_mmbody._build_projector(model_path, correspondence)
    encoder = SMPLGeometry(model_path, surface_points=1, surface_velocity=True)
    pairs = []
    for index in range(2):
        mesh_path, radar_path = tmp_path / f'{index}.npz', tmp_path / f'{index}.npy'
        raw_vertices = np.tile([0., 3., 0.], (10475, 1))
        raw_vertices[:vertex_count] += template[::-1] + [index * .1, 0., 0.]
        joints = np.tile([index * .1, 3., 0.], (55, 1))
        np.savez(mesh_path, vertices=raw_vertices, joints=joints,
                 pose=np.zeros(69), shape=np.arange(16))
        np.save(radar_path, np.array([[0., 3., 0., 0., -.2]]))
        pairs.append((index, mesh_path, radar_path))
    output = tmp_path / 'converted'
    asset_sha = encoder.metadata['asset_sha256']
    prepare_mmbody._convert_sequence(pairs, output, project, identity=1, batch_size=1,
                                      fps=10., crop_margin=.5, geometry_rows=geometry_rows,
                                      asset_sha256=asset_sha)
    smpl_path = output / 'smpl/smpl.json'
    document = json.loads(smpl_path.read_text(encoding='utf-8'))
    projected = load_projected_geometry(smpl_path, document, asset_sha)
    frames = document['frames']
    assert frames[0]['persons'][0]['shapes'] == list(range(10))

    def unexpected_lbs(*args, **kwargs):
        raise AssertionError('Projected annotations invoked SMPL LBS')

    monkeypatch.setattr(encoder, '_forward', unexpected_lbs)
    with pytest.raises(ValueError, match='must be supplied together'):
        encoder.world_mesh(frames[0])
    mesh = encoder.world_mesh(frames[0], projected_geometry=projected[0])
    expected = (template + [0., 3., 0.]) @ prepare_mmbody.MMBODY_TO_V4.T
    np.testing.assert_allclose(mesh['vertices'], expected, atol=1e-6)
    np.testing.assert_array_equal(mesh['faces'], faces)
    np.testing.assert_allclose(mesh['joints'][22:], expected[22:24], atol=1e-6)
    encoded = encoder.encode(frames, [0., .1], radar_position=(0., 0., 0.), projected_geometry=projected)
    assert encoded['geometry_valid'].all()
    assert encoded['surface_velocity_valid'].tolist() == [False, True]
    sampled = mesh['vertices'][mesh['faces'][encoder.face_indices]].mean(axis=1)
    np.testing.assert_allclose(encoded['surface_features'][0, :, 15:18], sampled, atol=1e-6)
    np.testing.assert_allclose(encoded['surface_features'][1, :, 18:21], [[1., 0., 0.]], atol=2e-6)


def test_lbs_obeys_easymocap_root_pose_rh_and_th(tmp_path):
    model_path = tmp_path / "SMPL_NEUTRAL.pkl"
    _synthetic_smpl_asset(model_path)
    geometry = SMPLGeometry(model_path, surface_points=1)
    frame = _frame(root_pose=(0.0, 0.0, np.pi / 2), rh=(0.0, 0.0, np.pi / 2), th=(0.5, -0.2, 1.0))

    encoded = geometry.encode([frame], [0.0], radar_position=(0.0, 0.0, 2.1))

    assert encoded["geometry_valid"].tolist() == [True]
    joint1 = encoded["joint_features"][0, 1]
    # Joint 1 is (1, 0, 0); the LBS root turn and the separate Rh each apply
    # once, so it ends at Th + (-1, 0, 0).
    np.testing.assert_allclose(joint1[:3], [-1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(joint1[3:6], [-0.5, -0.2, -1.1], atol=1e-6)
    expected_ray = np.array([-0.5, -0.2, -1.1]) / np.sqrt(1.5)
    np.testing.assert_allclose(joint1[11:14], [-expected_ray[0], -expected_ray[1], expected_ray[2]], atol=1e-6)
    assert encoded["joint_features"].shape == (1, 24, JOINT_FEATURE_DIM)
    assert encoded["surface_features"].shape == (1, 1, SURFACE_FEATURE_DIM)


def test_surface_uses_posed_face_center_normal_and_signed_facing(tmp_path):
    model_path = tmp_path / "SMPL_NEUTRAL.pkl"
    vertices, _ = _synthetic_smpl_asset(model_path)
    geometry = SMPLGeometry(model_path, surface_points=1)
    face_id = geometry.face_indices[0]
    face_center = vertices[geometry._asset["faces"][face_id]].mean(axis=0)
    radar = face_center + np.array([0.0, 0.0, 2.0])

    facing = geometry.encode([_frame()], [0.0], radar_position=radar)
    feature = facing["surface_features"][0, 0]
    np.testing.assert_allclose(feature[3:6], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(feature[6:9], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(feature[9], 2.0, atol=1e-6)
    np.testing.assert_allclose(feature[10], 1.0, atol=1e-6)
    np.testing.assert_allclose(feature[11], 1.0, atol=1e-6)
    # The face center stays on the mesh; it is not projected onto the sensor.
    np.testing.assert_allclose(feature[15:18], [0.0, 0.0, -2.0], atol=1e-6)

    back_facing = geometry.encode(
        [_frame(root_pose=(np.pi, 0.0, 0.0))], [0.0], radar_position=radar
    )["surface_features"][0, 0]
    assert back_facing[10] < 0.0


def test_view_features_change_across_quadrants_for_fixed_radar(tmp_path):
    model_path = tmp_path / "SMPL_NEUTRAL.pkl"
    _synthetic_smpl_asset(model_path)
    geometry = SMPLGeometry(model_path, surface_points=4)
    frames = [
        _frame(frame_index=0, rh=(0.0, 0.0, 0.0)),
        _frame(frame_index=1, rh=(0.0, 0.0, np.pi)),
    ]

    encoded = geometry.encode(frames, [0.0, 0.1], radar_position=(0.0, 0.0, 2.1))

    first, opposite = encoded["joint_features"][:, 1]
    assert first[6] > 0.0 and opposite[6] < 0.0
    assert not np.allclose(first[3:14], opposite[3:14])
    assert not np.allclose(encoded["surface_features"][0], encoded["surface_features"][1])


def test_translating_body_and_sensor_together_preserves_features(tmp_path):
    model_path = tmp_path / "SMPL_NEUTRAL.pkl"
    _synthetic_smpl_asset(model_path)
    geometry = SMPLGeometry(model_path, surface_points=8)
    shift = np.array([4.0, -2.5, 1.25])
    base_frames = [
        _frame(frame_index=0, th=(0.2, 0.3, 0.4)),
        _frame(frame_index=1, th=(0.3, 0.3, 0.4)),
    ]
    moved_frames = [
        _frame(frame_index=0, th=np.array([0.2, 0.3, 0.4]) + shift),
        _frame(frame_index=1, th=np.array([0.3, 0.3, 0.4]) + shift),
    ]

    original = geometry.encode(base_frames, [0.0, 0.1], radar_position=(0.0, 0.0, 2.1))
    translated = geometry.encode(
        moved_frames,
        [0.0, 0.1],
        radar_position=np.array([0.0, 0.0, 2.1]) + shift,
    )

    np.testing.assert_allclose(translated["joint_features"], original["joint_features"], atol=1e-5)
    np.testing.assert_allclose(translated["surface_features"], original["surface_features"], atol=1e-5)
    np.testing.assert_array_equal(translated["geometry_valid"], original["geometry_valid"])


def test_missing_identity_disables_velocity_and_invalid_rows_stay_zero(tmp_path):
    model_path = tmp_path / "SMPL_NEUTRAL.pkl"
    _synthetic_smpl_asset(model_path)
    geometry = SMPLGeometry(model_path, surface_points=2)
    frames = [
        _frame(frame_index=0, identity=4, th=(0.0, 0.0, 0.0)),
        _frame(frame_index=1, identity=None, th=(0.1, 0.0, 0.0)),
        {"frame_index": 2, "persons": []},
        _frame(frame_index=3, identity=4, th=(0.3, 0.0, 0.0)),
        _frame(frame_index=4, identity=4, th=(0.4, 0.0, 0.0)),
    ]

    encoded = geometry.encode(frames, [0.0, 0.1, 0.2, 0.3, 0.4])

    np.testing.assert_array_equal(encoded["geometry_valid"], [True, True, False, True, True])
    assert np.any(encoded["joint_features"][1, :, :14] != 0.0)
    np.testing.assert_array_equal(encoded["joint_features"][:4, :, 14:17], 0.0)
    np.testing.assert_allclose(
        encoded["joint_features"][4, :, 14:17],
        np.tile([1.0, 0.0, 0.0], (24, 1)),
        atol=1e-5,
    )
    np.testing.assert_array_equal(encoded["joint_features"][2], 0.0)
    np.testing.assert_array_equal(encoded["surface_features"][2], 0.0)


def test_metadata_records_asset_digest_and_sampling_protocol(tmp_path):
    model_path = tmp_path / "SMPL_NEUTRAL.pkl"
    _synthetic_smpl_asset(model_path)
    geometry = SMPLGeometry(model_path, surface_points=7)

    metadata = json.loads(geometry.metadata_json())

    assert metadata["geometry_version"] == GEOMETRY_VERSION
    assert len(metadata["asset_sha256"]) == 64
    assert metadata["surface_sampling"]["method"].startswith("deterministic farthest-point")
    assert len(metadata["surface_sampling"]["face_indices"]) == 7


def test_surface_velocity_preserves_legacy_and_uses_toward_radar_sign(tmp_path):
    asset = tmp_path/'SMPL_NEUTRAL.pkl'
    vertices, _ = _synthetic_smpl_asset(asset)
    legacy = SMPLGeometry(asset, surface_points=1)
    moving = SMPLGeometry(asset, surface_points=1, surface_velocity=True)
    center = vertices[legacy._asset['faces'][legacy.face_indices[0]]].mean(0)
    sensor = center + [0., 0., 2.]
    frames = [_frame(frame_index=0), _frame(frame_index=1, th=(0., 0., .1)),
              _frame(frame_index=2, th=(0., 0., 0.))]
    times = [0., .1, .2]
    old = legacy.encode(frames, times, radar_position=sensor)
    new = moving.encode(frames, times, radar_position=sensor)
    assert new['surface_features'].shape == (3, 1, 22)
    np.testing.assert_array_equal(new['surface_features'][..., :18], old['surface_features'])
    np.testing.assert_array_equal(new['joint_features'], old['joint_features'])
    np.testing.assert_allclose(new['surface_features'][1:, 0, 18:21], [[0,0,1],[0,0,-1]], atol=1e-6)
    np.testing.assert_allclose(new['surface_features'][1:, 0, 21], [1,-1], atol=1e-6)
    assert new['surface_velocity_valid'].tolist() == [False, True, True]
    assert moving.metadata['surface_feature_dim'] == 22
    assert moving.metadata['geometry_version'] != legacy.metadata['geometry_version']


def test_surface_velocity_captures_rotation_with_stationary_translation(tmp_path):
    asset = tmp_path/'SMPL_NEUTRAL.pkl'
    vertices, _ = _synthetic_smpl_asset(asset)
    moving = SMPLGeometry(asset, surface_points=2, surface_velocity=True)
    neutral_centers = vertices[moving._asset['faces'][moving.face_indices]].mean(1)
    rotated = neutral_centers @ np.array([[0,1,0],[-1,0,0],[0,0,1]])
    frames = [_frame(frame_index=0), _frame(frame_index=1, rh=(0,0,np.pi/2))]
    result = moving.encode(frames, [0., .1])
    np.testing.assert_allclose(result['surface_features'][1, :, 18:21],
                               (rotated-neutral_centers)/.1, atol=1e-5)
    assert np.linalg.norm(result['surface_features'][1, :, 18:21]) > 1


def test_surface_unknown_velocity_is_flagged_instead_of_claiming_static(tmp_path):
    asset = tmp_path/'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset)
    moving = SMPLGeometry(asset, surface_points=2, surface_velocity=True)
    frames = [_frame(frame_index=0), _frame(frame_index=1, identity=None),
              _frame(frame_index=2), _frame(frame_index=4), _frame(frame_index=5),
              _frame(frame_index=6), _frame(frame_index=7)]
    result = moving.encode(frames, [0., .1, .2, .3, .9, .9, 1.])
    assert result['surface_velocity_valid'].tolist() == [False]*6+[True]
    np.testing.assert_array_equal(result['surface_features'][:6, :, 18:], 0.)
