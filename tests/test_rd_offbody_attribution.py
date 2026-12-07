"""Tests for RD-plane attribution of fast off-body radar returns (Diagnostic A)."""

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.rd_angle_parts import PART_NAMES
from radar_diffusion.rd_offbody_attribution import (
    OFFBODY_RD_PROTOCOL,
    TAXONOMY_CATEGORIES,
    OffbodyRDAccumulator,
    analyze_frame_offbody_rd,
)
import tools.analyze_rd_offbody_rd as cli_tool
from tools.analyze_rd_offbody_rd import _arguments


def _skeleton_and_mesh(right_arm_raised=True, left_arm_raised=False):
    """Minimal 24-joint SMPL skeleton and surface vertices around torso, head and arms."""
    joints = np.zeros((24, 3), dtype=np.float64)
    joints[0] = [0.0, 0.0, 0.9]   # pelvis
    joints[3] = [0.0, 0.0, 1.1]   # spine
    joints[12] = [0.0, 0.0, 1.45] # neck
    joints[15] = [0.0, 0.0, 1.65] # head
    joints[16] = [-0.20, 0.0, 1.40]  # left shoulder
    joints[17] = [0.20, 0.0, 1.40]   # right shoulder
    if left_arm_raised:
        joints[18] = [-0.40, 0.0, 1.40]
        joints[20] = [-0.60, 0.0, 1.40]
        joints[22] = [-0.75, 0.0, 1.40]
    else:
        joints[18] = [-0.22, 0.0, 1.15]
        joints[20] = [-0.22, 0.0, 0.90]
        joints[22] = [-0.22, 0.0, 0.75]
    if right_arm_raised:
        joints[19] = [0.40, 0.0, 1.40]
        joints[21] = [0.60, 0.0, 1.40]
        joints[23] = [0.75, 0.0, 1.40]
    else:
        joints[19] = [0.22, 0.0, 1.15]
        joints[21] = [0.22, 0.0, 0.90]
        joints[23] = [0.22, 0.0, 0.75]
    # Legs below pelvis
    joints[1] = [-0.10, 0.0, 0.85]
    joints[2] = [0.10, 0.0, 0.85]
    joints[4] = [-0.10, 0.0, 0.45]
    joints[5] = [0.10, 0.0, 0.45]
    joints[7] = [-0.10, 0.0, 0.10]
    joints[8] = [0.10, 0.0, 0.10]
    joints[10] = [-0.10, 0.05, 0.02]
    joints[11] = [0.10, 0.05, 0.02]

    # Sample dense vertices along torso/head and arm segments so nearest-vertex distance matches the pose.
    bones = [
        (0, 3), (3, 12), (12, 15),
        (16, 18), (18, 20), (20, 22),
        (17, 19), (19, 21), (21, 23),
        (1, 4), (4, 7), (2, 5), (5, 8),
    ]
    ts = np.linspace(0.0, 1.0, 11)[:, None]
    verts = [joints[a][None] * (1.0 - ts) + joints[b][None] * ts for a, b in bones]
    return joints, np.vstack(verts)


def _point_at_slant_range(origin, xy, target_range):
    """Place a point below the radar with the requested xy and exact slant range."""
    dx = xy[0] - origin[0]
    dy = xy[1] - origin[1]
    dz = -np.sqrt(max(target_range**2 - dx**2 - dy**2, 0.0))
    return np.array([xy[0], xy[1], origin[2] + dz], dtype=np.float64)


def test_same_side_rd_coincidence_and_tangential_geometry():
    origin = np.array([0.0, 0.0, 2.4])
    joints, verts = _skeleton_and_mesh(right_arm_raised=True, left_arm_raised=False)
    # Near right-hand fast point at [0.68, 0.0, 1.40]
    near_pt = np.array([0.68, 0.0, 1.40])
    r_near = float(np.linalg.norm(near_pt - origin))
    # Same-side off-body point at identical slant range, shifted +0.55 m in +Y (purely tangential).
    far_pt = _point_at_slant_range(origin, (0.68, 0.55), r_near)
    v_fast = -42 * VELOCITY_STEP  # ~ -2.54 m/s
    rows = np.array([
        [*near_pt, v_fast],
        [*far_pt, v_fast - VELOCITY_STEP],  # adjacent Doppler bin (|dv| = 1)
    ])
    res = analyze_frame_offbody_rd(rows, verts, joints, origin)
    assert res['fast_points'] == 2
    assert res['near15_fast_points'] == 1
    assert res['far_fast_points'] == 1
    assert res['multi_point_rd_cells'] == 0
    far = res['far']
    assert TAXONOMY_CATEGORIES[far['taxonomy'][0]] == 'rd_coincident_same_side'
    assert bool(far['hits_near15']['r0_v0'][0]) is False
    assert bool(far['hits_near15']['r1_v1'][0]) is True
    assert bool(far['hits_near_arm']['r1_v1'][0]) is True
    assert bool(far['opposite_side'][0]) is False
    assert bool(far['comp_has_near15'][0]) is True
    assert far['tangential_ratio_mesh'][0] >= 0.90
    assert PART_NAMES[far['match_near_part'][0]] == 'right_hand'


def test_opposite_side_symmetric_limb_flagged_separately():
    origin = np.array([0.0, 0.0, 2.4])
    # Right arm raised and matched; left arm hangs down while real echo sits on the left side.
    joints, verts = _skeleton_and_mesh(right_arm_raised=True, left_arm_raised=False)
    near_right = np.array([0.68, 0.0, 1.40])
    far_left = np.array([-0.68, 0.0, 1.40])  # symmetric left side, > 0.45 m from hanging left arm
    v_fast = 40 * VELOCITY_STEP
    rows = np.array([
        [*near_right, v_fast],
        [*far_left, v_fast + VELOCITY_STEP],
    ])
    res = analyze_frame_offbody_rd(rows, verts, joints, origin)
    far = res['far']
    assert TAXONOMY_CATEGORIES[far['taxonomy'][0]] == 'rd_coincident_opposite_side'
    assert bool(far['hits_near15']['r1_v1'][0]) is True
    assert bool(far['opposite_side'][0]) is True


def test_rd_connected_broader_chain_and_r1_v5():
    origin = np.array([0.0, 0.0, 2.4])
    joints, verts = _skeleton_and_mesh(right_arm_raised=True, left_arm_raised=False)
    near_pt = np.array([0.68, 0.0, 1.40])
    r_near = float(np.linalg.norm(near_pt - origin))
    # Bridge points sit at ~0.20 m from mesh (neither near15 nor far30).
    bridge_pt = _point_at_slant_range(origin, (0.68, 0.20), r_near)
    far_pt_a = _point_at_slant_range(origin, (0.68, 0.50), r_near)
    far_pt_b = _point_at_slant_range(origin, (0.68, 0.55), r_near)
    v0 = -36 * VELOCITY_STEP
    rows = np.array([
        [*near_pt, v0],
        [*bridge_pt, v0 - 1 * VELOCITY_STEP],
        [*bridge_pt, v0 - 2 * VELOCITY_STEP],
        [*bridge_pt, v0 - 3 * VELOCITY_STEP],
        [*far_pt_a, v0 - 4 * VELOCITY_STEP],   # outside r2_v2, inside r1_v5 and RD component
        [*bridge_pt, v0 - 5 * VELOCITY_STEP],
        [*far_pt_b, v0 - 6 * VELOCITY_STEP],   # outside r1_v5, still inside same 8-connected component
    ])
    res = analyze_frame_offbody_rd(rows, verts, joints, origin)
    far = res['far']
    assert res['far_fast_points'] == 2
    assert [TAXONOMY_CATEGORIES[c] for c in far['taxonomy']] == [
        'rd_connected_broader', 'rd_connected_broader'
    ]
    assert far['matched_r2_v2'].tolist() == [False, False]
    assert far['hits_near15']['r1_v5'].tolist() == [True, False]
    assert far['comp_has_near15'].tolist() == [True, True]


def test_same_range_broadband_bipolar_and_wide_unipolar_leakage():
    origin = np.array([0.0, 0.0, 2.4])
    joints, verts = _skeleton_and_mesh(right_arm_raised=False, left_arm_raised=False)
    head_pt = np.array([0.0, 0.0, 1.65])
    r_head = float(np.linalg.norm(head_pt - origin))  # 0.75 m
    far_a = _point_at_slant_range(origin, (0.45, 0.0), r_head)
    far_b = _point_at_slant_range(origin, (-0.45, 0.0), r_head)

    # Frame 1: bipolar fast points at head range with only a slow head anchor.
    rows_bipolar = np.array([
        [*head_pt, 0.0],
        [*far_a, 40 * VELOCITY_STEP],
        [*far_b, -40 * VELOCITY_STEP],
    ])
    res1 = analyze_frame_offbody_rd(rows_bipolar, verts, joints, origin)
    far1 = res1['far']
    assert [TAXONOMY_CATEGORIES[c] for c in far1['taxonomy']] == [
        'same_range_broadband_or_slow_anchor', 'same_range_broadband_or_slow_anchor'
    ]
    assert far1['row_has_near15_slow'].all()
    assert far1['row_bipolar_fast'].all()

    # Frame 2: unipolar broadband (>=10 unique fast Doppler bins) at head range.
    rows_wide = [[*head_pt, 0.0]] + [[*far_a, -(35 + k) * VELOCITY_STEP] for k in range(12)]
    res2 = analyze_frame_offbody_rd(np.asarray(rows_wide), verts, joints, origin)
    far2 = res2['far']
    assert all(TAXONOMY_CATEGORIES[c] == 'same_range_broadband_or_slow_anchor' for c in far2['taxonomy'])
    assert not far2['row_bipolar_fast'].any()
    assert (far2['row_unique_fast_vbins'] == 12).all()


def test_rd_isolated_offbody_clustered_and_closer_than_arm():
    origin = np.array([0.0, 0.0, 2.4])
    # Arms hang down (slant ranges >= ~1.02 m from origin); high raised real arm sits near z=1.95 m.
    joints, verts = _skeleton_and_mesh(right_arm_raised=False, left_arm_raised=False)
    cluster = np.array([
        [0.45 + 0.04 * i, 0.0, 1.95, -(36 + i) * VELOCITY_STEP] for i in range(6)
    ])
    isolated = np.array([[1.40, 1.20, 0.80, -45 * VELOCITY_STEP]])
    rows = np.vstack([cluster, isolated])
    res = analyze_frame_offbody_rd(rows, verts, joints, origin)
    assert res['far_fast_points'] == 7
    assert res['clustered_far_points'] == 6
    assert res['isolated_far_points'] == 1
    far = res['far']
    assert all(TAXONOMY_CATEGORIES[c] == 'rd_isolated_offbody' for c in far['taxonomy'])
    assert far['is_clustered'].sum() == 6
    assert far['closer_than_arm_min'][:6].all()
    assert bool(far['closer_than_arm_min'][6]) is False
    assert (far['abs_dr_arm_range_m'][:6] > 2.0 * RANGE_STEP).all()

    acc = OffbodyRDAccumulator()
    acc.update(res)
    rep = acc.report()
    assert rep['far_fraction_of_fast'] == 1.0
    assert rep['clustered_fraction_of_far'] == pytest.approx(6 / 7)
    all_tax = rep['subsets']['all_far']['taxonomy']
    assert sum(v['fraction'] for v in all_tax.values()) == pytest.approx(1.0)
    assert all_tax['rd_isolated_offbody']['fraction'] == 1.0
    assert rep['subsets']['clustered_far']['geometry']['closer_than_arm_min_fraction'] == 1.0
    assert rep['subsets']['isolated_far']['geometry']['closer_than_arm_min_fraction'] == 0.0


def test_accumulator_merge_empty_frames_and_cli_validation():
    origin = np.array([0.0, 0.0, 2.4])
    joints, verts = _skeleton_and_mesh(right_arm_raised=True, left_arm_raised=False)
    near_pt = np.array([0.68, 0.0, 1.40])
    r_near = float(np.linalg.norm(near_pt - origin))
    far_pt = _point_at_slant_range(origin, (0.68, 0.55), r_near)
    v_fast = -42 * VELOCITY_STEP

    frame_empty = analyze_frame_offbody_rd(np.zeros((2, 4)), verts, joints, origin)
    frame_slow = analyze_frame_offbody_rd(np.array([[*near_pt, 0.1], [*near_pt, 0.1]]), verts, joints, origin)
    frame_fast = analyze_frame_offbody_rd(np.array([[*near_pt, v_fast], [*far_pt, v_fast - VELOCITY_STEP]]),
                                          verts, joints, origin)
    assert frame_empty['in_grid_points'] == 0 and frame_empty['placeholder_rows'] == 2
    assert frame_slow['multi_point_rd_cells'] == 1 and frame_slow['max_points_per_rd_cell'] == 2

    a, b, pooled = OffbodyRDAccumulator(), OffbodyRDAccumulator(), OffbodyRDAccumulator()
    a.update(frame_empty)
    a.update(frame_slow)
    b.update(frame_fast)
    for fr in (frame_empty, frame_slow, frame_fast):
        pooled.update(fr)
    a.merge(b)
    assert a.report() == pooled.report()
    assert a.report(compact=True) == pooled.report(compact=True)
    assert a.metadata()['version'] == OFFBODY_RD_PROTOCOL

    # loose_near_m clamps cleanly when offbody_m == 0.25.
    tight = OffbodyRDAccumulator(offbody_m=0.25)
    assert tight.loose_near_m == 0.25
    with pytest.raises(ValueError, match='near_m <= loose_near_m <= offbody_m'):
        OffbodyRDAccumulator(near_m=0.35, offbody_m=0.30)

    base_args = ['--cache', 'c', '--smpl-model', 'm', '--output', 'o']
    parsed = _arguments(base_args + ['--offbody-m', '0.25', '--arm-gate-split'])
    assert parsed.offbody_m == 0.25 and parsed.arm_gate_split is True
    with pytest.raises(SystemExit):
        _arguments(base_args + ['--arm-gate-split', '--exclude-arm-gate'])
    with pytest.raises(SystemExit):
        _arguments(base_args + ['--fast-mps', '0'])

    # Accumulators must survive spawn-worker pickling cleanly.
    restored = pickle.loads(pickle.dumps(a))
    assert restored.report() == a.report()


def test_cli_end_to_end_arm_gate_split_and_smpl_sha_check(tmp_path, monkeypatch):
    joints, verts = _skeleton_and_mesh(right_arm_raised=True, left_arm_raised=False)

    class _StubGeometry:
        def __init__(self, _path, *, surface_points=1, surface_velocity=False):
            self.metadata = {'asset_sha256': 'stub-smpl-asset'}

        def world_mesh(self, _frame, *, projected_geometry=None):
            return dict(vertices=verts.copy(), joints=joints.copy())

    monkeypatch.setattr(cli_tool, 'SMPLGeometry', _StubGeometry)
    monkeypatch.setattr(cli_tool, 'load_projected_geometry', lambda *_args, **_kwargs: None)

    seq = 'normal_s_people1_fast_move_waving_001'
    data_root = tmp_path / 'data_root'
    cache_root = tmp_path / 'cache_root'
    out_dir = tmp_path / 'outputs'
    smpl_path = data_root / seq / 'smpl' / 'smpl.json'
    smpl_path.parent.mkdir(parents=True)
    smpl_bytes = json.dumps(dict(frames=[dict(frame_index=0), dict(frame_index=1)])).encode('utf-8')
    smpl_path.write_bytes(smpl_bytes)
    smpl_sha = hashlib.sha256(smpl_bytes).hexdigest()

    origin = np.array([0.0, 0.0, 2.4])
    near_pt = np.array([0.68, 0.0, 1.40])
    r_near = float(np.linalg.norm(near_pt - origin))
    far_pt = _point_at_slant_range(origin, (0.68, 0.55), r_near)
    v_fast = -42 * VELOCITY_STEP
    # Frame 0: one near-arm fast point + one same-side off-body point.
    # Frame 1: no fast points (slow torso point only).
    attrs = np.array([
        [*near_pt, v_fast],
        [*far_pt, v_fast - VELOCITY_STEP],
        [0.0, 0.0, 1.2, 0.05],
    ], dtype=np.float32)
    seq_file = Path('sequences') / f'{seq}.npz'
    npz_path = cache_root / seq_file
    npz_path.parent.mkdir(parents=True)
    np.savez(
        npz_path,
        frame_indices=np.array([0, 1], dtype=np.int64),
        timestamps=np.array([0.0, 0.066], dtype=np.float64),
        centers=np.array([0, 1], dtype=np.int64),
        label_valid=np.array([True, True]),
        radar_valid=np.array([True, True]),
        attributes=attrs,
        offsets=np.array([0, 2, 3], dtype=np.int64),
    )
    npz_sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()
    index = dict(
        version='test',
        source_root=str(data_root),
        geometry=dict(asset_sha256='stub-smpl-asset'),
        splits=dict(val=[seq]),
        sequences={seq: dict(file=str(seq_file).replace('\\', '/'), sha256=npz_sha, smpl_sha256=smpl_sha)},
    )
    (cache_root / 'index.json').write_text(json.dumps(index), encoding='utf-8')
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    smpl_model.write_bytes(b'stub')
    origins_path = tmp_path / 'origins.json'
    origins_path.write_text(json.dumps({seq: dict(origin=origin.tolist())}), encoding='utf-8')
    output = out_dir / 'diag_a.json'

    rc = cli_tool.main([
        '--cache', str(cache_root),
        '--smpl-model', str(smpl_model),
        '--origins', str(origins_path),
        '--split', 'val',
        '--arm-gate-split',
        '--workers', '1',
        '--output', str(output),
    ])
    assert rc == 0
    report = json.loads(output.read_text(encoding='utf-8'))
    assert report['version'] == OFFBODY_RD_PROTOCOL
    val = report['splits']['val']
    assert val['frames'] == 2
    assert val['far_fast_points'] == 1
    assert val['subsets']['all_far']['taxonomy']['rd_coincident_same_side']['fraction'] == 1.0
    assert val['by_arm_gate']['clean']['frames'] + val['by_arm_gate']['flagged']['frames'] == 2
    assert 'move_waving' in val['by_action']

    # Tampered SMPL labels must be rejected via smpl_sha256 verification.
    smpl_path.write_text('{"frames": []}', encoding='utf-8')
    with pytest.raises(ValueError, match='SMPL file SHA256 differs'):
        cli_tool.main([
            '--cache', str(cache_root),
            '--smpl-model', str(smpl_model),
            '--origins', str(origins_path),
            '--split', 'val',
            '--workers', '1',
            '--output', str(out_dir / 'diag_a_bad.json'),
        ])
