"""Unit tests for SMPL first-hit RD_init, GT_RD backprojection, parallel cache, and RD detector."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from radar_diffusion.evaluate_rd_detector import PROTOCOL, main as eval_rd_main
from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.physics_condition import prepare_training_cache
from radar_diffusion.prepare import prepare_cache
from radar_diffusion.prepare_v2 import augment_cache
from radar_diffusion.rd_init import (
    RD_DOPPLER_BINS,
    RD_ZERO_DOPPLER,
    backproject_gt_rd,
    compute_frame_rd_init,
    load_radar1_origins,
    scatter_rd_init,
)
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.train_rd_detector import main as train_rd_main
from test_geometry import _synthetic_smpl_asset
from test_physics_training_cache import fixture
from tools.audit_rd_coverage import main as audit_rd_main
from tools.prepare_physics_cache import main as prepare_physics_main
from tools.prepare_rd_cache import main as prepare_rd_main


def test_load_radar1_origins_csv_and_json(tmp_path: Path):
    csv_path = tmp_path / 'radar1_height_lookup.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'status', 'radar1_x_m', 'radar1_y_m', 'radar1_z_m'])
        writer.writerow(['seq_a', 'verified_csv_origin', '0', '0', '2.404'])
        writer.writerow(['seq_b', 'verified_csv_origin', '0', '0', '2.275'])
        writer.writerow(['seq_bad', 'empty_csv', '0', '0', '2.404'])

    origins = load_radar1_origins(csv_path, ['seq_a', 'seq_b'])
    assert origins['seq_a'] == pytest.approx((0.0, 0.0, 2.404))
    assert origins['seq_b'] == pytest.approx((0.0, 0.0, 2.275))
    with pytest.raises(ValueError, match='Missing verified Radar 1 origin'):
        load_radar1_origins(csv_path, ['seq_a', 'seq_bad'])

    json_path = tmp_path / 'origins.json'
    json_path.write_text(json.dumps({'seq_a': {'origin': [0.0, 0.0, 2.404]}, 'seq_b': [0.0, 0.0, 2.275]}))
    origins_j = load_radar1_origins(json_path, ['seq_a', 'seq_b'])
    assert origins_j == origins


def test_backproject_gt_rd_exact_lattice_and_placeholders():
    for height, r_bin, v_bin in ((2.404, 35, 52), (2.275, 42, 79)):
        origin = np.array([0.0, 0.0, height])
        r = r_bin * RANGE_STEP
        v = (v_bin - RD_ZERO_DOPPLER) * VELOCITY_STEP
        # Point directly below boresight (-Z) and a second point on an angled ray in the same bin.
        pt1 = [0.0, 0.0, height - r, v]
        pt2 = [0.6 * r, 0.0, height - 0.8 * r, v]
        placeholder = [0.0, 0.0, 0.0, 0.0]
        oob = [0.0, 0.0, height - 10.0, 0.0]
        rows = np.array([pt1, placeholder, pt2, oob], dtype=np.float32)

        res = backproject_gt_rd(rows, origin)
        expected_cell = r_bin * RD_DOPPLER_BINS + v_bin
        assert res['placeholder_zero_rows'] == 1
        assert res['raw_valid_points'] == 3
        assert res['in_bounds_points'] == 2
        assert res['out_of_bounds_points'] == 1
        assert res['cells'].tolist() == [expected_cell]
        assert res['counts'].tolist() == [2]
        assert res['max_range_bin_residual'] < 1e-5
        assert res['max_doppler_bin_residual'] < 1e-5


def test_compute_frame_rd_init_doppler_sign_ground_and_3d_anchors():
    origin = np.array([0.0, 0.0, 2.404], dtype=np.float64)
    th = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Front-facing square patch centered at (0, 0, 1.2) with upward (+Z) normal facing the radar.
    vertices = np.array([
        [-0.25, -0.25, 1.2],
        [0.25, -0.25, 1.2],
        [0.25, 0.25, 1.2],
        [-0.25, 0.25, 1.2],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    spread = np.zeros_like(vertices)

    # Moving downward (-Z) increases distance from top-down radar -> positive CSV radial velocity (v_bin > 64).
    vel_receding = np.broadcast_to([0.0, 0.0, -1.2], vertices.shape).copy()
    init_rec = compute_frame_rd_init(
        vertices, faces, vel_receding, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
    )
    assert len(init_rec['cells']) > 0
    assert init_rec['direct_ray_counts'].dtype == np.uint32
    np.testing.assert_array_equal(init_rec['direct_ray_counts'] > 0, init_rec['features'][:, 0] > 0.5)
    assert (init_rec['direct_ray_counts'] > 1).any()
    v_bins_rec = init_rec['cells'] % RD_DOPPLER_BINS
    assert (v_bins_rec > RD_ZERO_DOPPLER).all()

    # Moving upward (+Z) decreases distance to radar -> negative CSV radial velocity (v_bin < 64).
    vel_approaching = np.broadcast_to([0.0, 0.0, 1.2], vertices.shape).copy()
    init_app = compute_frame_rd_init(
        vertices, faces, vel_approaching, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
    )
    v_bins_app = init_app['cells'] % RD_DOPPLER_BINS
    assert (v_bins_app < RD_ZERO_DOPPLER).all()

    # Check 3D anchor offset (pos - th) has z around 1.2 - 1.0 = +0.2 m.
    np.testing.assert_allclose(init_app['anchors'][:, 2].astype(np.float64), 0.2, atol=0.02)

    # Enabling ground bounce adds non-zero channel-7 energy at longer effective range bins (with downward normal).
    faces_both = np.vstack([faces, faces[:, ::-1]])
    init_gnd = compute_frame_rd_init(
        vertices, faces_both, vel_approaching, spread, th, origin,
        supersample=1, ground_bounce=True, ground_supersample=1, raster_backend='numpy',
    )
    grid = scatter_rd_init(init_gnd['cells'], init_gnd['features'])
    assert grid[7].sum() > 0.0


def _write_test_origins(index: dict, path: Path) -> Path:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'status', 'radar1_x_m', 'radar1_y_m', 'radar1_z_m'])
        for split, z_val in (('train', 2.404), ('val', 2.275), ('test', 2.404)):
            for seq in index['splits'].get(split, ()):
                writer.writerow([seq, 'verified_csv_origin', '0.0', '0.0', str(z_val)])
    return path


def test_parallel_rd_cache_builder_and_coverage_audit(fixture, tmp_path: Path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    data_root = tmp_path / 'source'
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    origins = _write_test_origins(index, tmp_path / 'origins.csv')

    rd_serial = tmp_path / 'rd_w1'
    rd_parallel = tmp_path / 'rd_w2'
    common = [
        '--cache', str(cache),
        '--data-root', str(data_root),
        '--smpl-model', str(smpl_model),
        '--origins', str(origins),
        '--split', 'train', 'val',
        '--supersample', '1',
        '--raster-backend', 'numpy',
    ]
    assert prepare_rd_main([*common, '--workers', '1', '--chunk-frames', '4', '--output', str(rd_serial)]) == 0
    assert prepare_rd_main([*common, '--workers', '2', '--chunk-frames', '3', '--output', str(rd_parallel)]) == 0

    idx1 = json.loads((rd_serial / 'index.json').read_text(encoding='utf-8'))
    idx2 = json.loads((rd_parallel / 'index.json').read_text(encoding='utf-8'))
    assert idx1['preparation_signature'] == idx2['preparation_signature']
    for name in idx1['sequences']:
        with np.load(rd_serial / idx1['sequences'][name]['file']) as z1, np.load(
                rd_parallel / idx2['sequences'][name]['file']) as z2:
            for key in ('init_offsets', 'init_cells', 'init_features', 'init_anchors', 'init_direct_ray_counts',
                        'gt_offsets', 'gt_cells', 'gt_counts'):
                np.testing.assert_array_equal(z1[key], z2[key])

    audit_out = tmp_path / 'audit.json'
    assert audit_rd_main([
        '--rd-cache', str(rd_serial),
        '--cache', str(cache),
        '--split', 'train', 'val',
        '--radii', '0', '1', '2',
        '--output', str(audit_out),
    ]) == 0
    audit = json.loads(audit_out.read_text(encoding='utf-8'))
    assert 'candidate_coverage' in audit['splits']['train']
    assert 'radius_1' in audit['splits']['train']['candidate_coverage']
    train = audit['splits']['train']
    multiplicity = train['cell_multiplicity']
    assert multiplicity['exact_smpl_count_sequences'] == train['sequences']
    assert sum(multiplicity['all']['gt_points_per_detected_cell'].values()) == train['gt_cells']
    assert multiplicity['all']['gt_multi_point_cell_fraction'] == train['multi_point_cell_fraction']
    assert np.asarray(multiplicity['high_speed']['joint_cell_counts']).sum() <= np.asarray(
        multiplicity['all']['joint_cell_counts']).sum()


def test_rd_detector_train_resume_and_evaluate_end_to_end(fixture, tmp_path: Path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    data_root = tmp_path / 'source'
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    origins = _write_test_origins(index, tmp_path / 'origins.csv')
    rd_cache = tmp_path / 'rd_cache'

    assert prepare_rd_main([
        '--cache', str(cache),
        '--data-root', str(data_root),
        '--smpl-model', str(smpl_model),
        '--origins', str(origins),
        '--split', 'train', 'val',
        '--supersample', '1',
        '--workers', '1',
        '--raster-backend', 'numpy',
        '--output', str(rd_cache),
    ]) == 0

    run_dir = tmp_path / 'rd_detector_run'
    train_args = [
        '--cache', str(cache),
        '--rd-cache', str(rd_cache),
        '--output', str(run_dir),
        '--device', 'cpu',
        '--allow-partial-rd',
        '--clip-frames', '2',
        '--context-frames', '0',
        '--cond-width', '24',
        '--cond-heads', '3',
        '--base-channels', '16',
        '--channel-mults', '1', '1', '2', '2',
        '--norm-groups', '8',
        '--bottleneck-heads', '4',
        '--batch-size', '2',
        '--validation-clips', '2',
        '--lr-schedule', 'constant',
        '--warmup-steps', '0',
        '--eval-every', '2',
        '--full-eval-every', '3',
        '--save-every', '2',
        '--log-every', '1',
    ]
    assert train_rd_main([*train_args, '--steps', '2']) == 0
    ckpt1 = load_checkpoint_file(run_dir / 'last.pt')
    assert ckpt1['protocol'] == PROTOCOL
    assert ckpt1['step'] == 2
    assert (run_dir / 'best_loss.pt').is_file()
    assert ckpt1['full_validation_best'] == {}
    assert not (run_dir / 'validation_full.jsonl').exists()

    assert train_rd_main([*train_args, '--steps', '4', '--resume', str(run_dir / 'last.pt')]) == 0
    ckpt2 = load_checkpoint_file(run_dir / 'last.pt')
    assert ckpt2['step'] == 4
    full_reports = [
        json.loads(line) for line in (run_dir / 'validation_full.jsonl').read_text(encoding='utf-8').splitlines()
    ]
    assert [report['step'] for report in full_reports] == [3, 4]
    assert set(ckpt2['full_validation_best']) == {'loss', 'ap', 'f1'}
    best_full_report = max(full_reports, key=lambda report: report['at_selected_threshold']['exact']['f1'])
    best_full_path = run_dir / 'best_full_f1.pt'
    best_full = load_checkpoint_file(best_full_path)
    assert best_full['step'] == best_full_report['step']
    assert best_full['selected_threshold'] == best_full_report['selected_threshold']

    eval_json = tmp_path / 'eval_val.json'
    assert eval_rd_main([
        '--cache', str(cache),
        '--rd-cache', str(rd_cache),
        '--checkpoint', str(best_full_path),
        '--split', 'val',
        '--max-clips', '0',
        '--batch-size', '2',
        '--device', 'cpu',
        '--allow-partial-rd',
        '--speed-bin-edges', '0.2', '1', '2',
        '--rd-axis-analysis', '--threshold', str(best_full['selected_threshold']),
        '--output', str(eval_json),
    ]) == 0
    report = json.loads(eval_json.read_text(encoding='utf-8'))
    assert report['protocol'] == PROTOCOL
    assert report['evaluated_frames'] == best_full_report['evaluated_frames']
    assert report['at_selected_threshold']['exact']['f1'] == pytest.approx(ckpt2['full_validation_best']['f1'])
    assert 'adaptive_expected_topk' in report
    assert 'rd_init_direct_baseline' in report
    speed = report['speed_buckets']
    assert speed['evaluated_frames'] == report['evaluated_frames']
    partition = [b for b in speed['buckets'].values() if b['kind'] == 'partition']
    assert sum(b['bce_norm']['total'] for b in partition) == pytest.approx(report['losses']['bce_norm'])
    assert sum(b['gt_cell_fraction'] for b in partition) == pytest.approx(1.)
    assert all('threshold_sweep' in b for b in partition)
    axes = report['rd_axis_analysis']
    assert axes['evaluated_frames'] == report['evaluated_frames']
    assert axes['buckets']['all']['gt_cells'] == speed['gt_cells']
    assert axes['buckets']['all']['recall_grid'][0][0] == pytest.approx(
        report['at_selected_threshold']['exact']['recall'])


def test_holdout_per_sequence_origins_and_nested_one_radar_paths(tmp_path: Path):
    """Verify full 2026-11-29 pipeline: radar_origins_file + 1radar/dataset/<seq> + flat <seq>."""
    import shutil
    from test_data import build_fake_dataset

    root, _, split_path = build_fake_dataset(tmp_path / 'fake')
    manifest = json.loads(split_path.read_text(encoding='utf-8'))
    train_flat = manifest['splits']['train'][0]
    train_nested = f'1radar/dataset/{train_flat}'
    val_seq = manifest['splits']['val'][0]
    shutil.copytree(root / train_flat, root / train_nested)

    origins_map = {
        train_flat: {'origin': [0.0, 0.0, 2.404]},
        train_nested: {'origin': [0.0, 0.0, 2.233]},
        val_seq: {'origin': [0.0, 0.0, 2.275]},
    }
    origins_json = split_path.with_name('radar1_origins_test.json')
    origins_json.write_text(json.dumps(origins_map), encoding='utf-8')
    manifest['radar_position_m'] = [0.0, 0.0, 2.1]
    manifest['radar_origins_file'] = origins_json.name
    manifest['splits'] = {'train': [train_flat, train_nested], 'val': [val_seq]}
    split_path.write_text(json.dumps(manifest), encoding='utf-8')

    cache_dir = tmp_path / 'holdout_cache'
    prepare_cache(root, split_path, cache_dir / 'base')
    smpl_asset = tmp_path / 'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(smpl_asset, columns=8)
    augment_cache(
        cache_dir / 'base', root, smpl_asset, cache_dir / 'surface_velocity',
        surface_points=6, surface_velocity=True,
    )
    assert prepare_physics_main([
        '--base-cache', str(cache_dir / 'base'),
        '--root', str(root),
        '--smpl-model', str(smpl_asset),
        '--geometry-cache', str(cache_dir / 'surface_velocity'),
        '--output', str(cache_dir / 'visibility'),
        '--surface-points', '6',
        '--supersample', '1',
    ]) == 0
    prepare_training_cache(
        cache_dir / 'surface_velocity', cache_dir / 'visibility', cache_dir / 'training',
    )

    rd_cache = tmp_path / 'rd_holdout_cache'
    assert prepare_rd_main([
        '--cache', str(cache_dir / 'training'),
        '--data-root', str(root),
        '--smpl-model', str(smpl_asset),
        '--origins', str(origins_json),
        '--split', 'train', 'val',
        '--supersample', '1',
        '--workers', '1',
        '--raster-backend', 'numpy',
        '--output', str(rd_cache),
    ]) == 0

    rd_index = json.loads((rd_cache / 'index.json').read_text(encoding='utf-8'))
    assert rd_index['sequences'][train_flat]['radar_origin_m'] == pytest.approx([0.0, 0.0, 2.404])
    assert rd_index['sequences'][train_nested]['radar_origin_m'] == pytest.approx([0.0, 0.0, 2.233])
    assert rd_index['sequences'][val_seq]['radar_origin_m'] == pytest.approx([0.0, 0.0, 2.275])
    assert (rd_cache / 'sequences' / f'{train_nested}.npz').is_file()



def test_rd_detector_plateau_stop_uses_full_validation(fixture, tmp_path: Path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    data_root = tmp_path / 'source'
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    origins = _write_test_origins(index, tmp_path / 'origins.csv')
    rd_cache = tmp_path / 'rd_cache'
    assert prepare_rd_main([
        '--cache', str(cache), '--data-root', str(data_root), '--smpl-model', str(smpl_model),
        '--origins', str(origins), '--split', 'train', 'val', '--supersample', '1',
        '--workers', '1', '--raster-backend', 'numpy', '--output', str(rd_cache),
    ]) == 0
    run_dir = tmp_path / 'plateau'
    assert train_rd_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--output', str(run_dir), '--device', 'cpu',
        '--allow-partial-rd', '--clip-frames', '2', '--context-frames', '0', '--cond-width', '24',
        '--cond-heads', '3', '--base-channels', '16', '--channel-mults', '1', '1', '2', '2',
        '--norm-groups', '8', '--bottleneck-heads', '4', '--batch-size', '2', '--validation-clips', '2',
        '--lr-schedule', 'constant', '--warmup-steps', '0', '--eval-every', '1', '--full-eval-every', '1',
        '--save-every', '1', '--log-every', '1', '--steps', '6',
        '--stop-after-plateau', '1', '--plateau-min-delta', '1e9',
    ]) == 0
    assert load_checkpoint_file(run_dir / 'last.pt')['step'] == 2
    full = (run_dir / 'validation_full.jsonl').read_text(encoding='utf-8').strip().splitlines()
    assert len(full) == 2
