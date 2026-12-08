"""Unit tests for 10-channel velocity-split + Doppler-wrapped SMPL RD_init caches."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from radar_diffusion.fmcw import VELOCITY_STEP
from radar_diffusion.physics_condition import prepare_training_cache
from radar_diffusion.rd_detector import RadarRDDetectorConfig
from radar_diffusion.rd_init import (
    RD_DOPPLER_BINS,
    RD_FEATURE_NAMES,
    RD_FEATURE_NAMES_VSPLIT,
    RD_RANGE_BINS,
    RD_ZERO_DOPPLER,
    PairedRDClips,
    compute_frame_rd_init,
    find_temporal_neighbor,
    scatter_rd_init,
)
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.train_rd_detector import main as train_rd_main, rd_clip_dataset
from test_physics_training_cache import fixture  # noqa: F401
from tools.prepare_rd_cache import main as prepare_rd_main


def _write_test_origins(index: dict, path: Path) -> Path:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sequence', 'status', 'radar1_x_m', 'radar1_y_m', 'radar1_z_m'])
        for split, z_val in (('train', 2.404), ('val', 2.275), ('test', 2.404)):
            for seq in index['splits'].get(split, ()):
                writer.writerow([seq, 'verified_csv_origin', '0.0', '0.0', str(z_val)])
    return path


def _square_patch():
    origin = np.array([0.0, 0.0, 2.404], dtype=np.float64)
    th = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    vertices = np.array([
        [-0.25, -0.25, 1.2],
        [0.25, -0.25, 1.2],
        [0.25, 0.25, 1.2],
        [-0.25, 0.25, 1.2],
    ], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    spread = np.zeros_like(vertices)
    return origin, th, vertices, faces, spread


def test_find_temporal_neighbor_skips_short_dt_and_respects_breaks():
    # Frames 0..5: bunched 15ms steps around frame 3, normal 66ms elsewhere.
    timestamps = np.array([0.000, 0.066, 0.081, 0.096, 0.111, 0.177], dtype=np.float64)
    frame_indices = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    identities = np.zeros(6, dtype=np.int64)
    posed = {i: np.full((2, 3), float(i), dtype=np.float64) for i in range(6)}

    # With min_dt=0.0, immediately picks adjacent frame (dt=15ms).
    nb0 = find_temporal_neighbor(
        3, -1, posed_vertices=posed, timestamps=timestamps,
        frame_indices=frame_indices, identities=identities,
        total_frames=6, max_gap=0.25, min_dt=0.0, max_steps=4,
    )
    assert nb0 is not None
    assert nb0[0] == pytest.approx(0.015)
    assert nb0[1][0, 0] == pytest.approx(2.0)

    # With min_dt=0.035, skips frame 2 (15ms) and frame 1 (30ms) -> stops at frame 0 (96ms).
    nb_back = find_temporal_neighbor(
        3, -1, posed_vertices=posed, timestamps=timestamps,
        frame_indices=frame_indices, identities=identities,
        total_frames=6, max_gap=0.25, min_dt=0.035, max_steps=4,
    )
    assert nb_back is not None
    assert nb_back[0] == pytest.approx(0.096)
    assert nb_back[1][0, 0] == pytest.approx(0.0)

    # Forward from frame 3: frame 4 is 15ms, frame 5 is 81ms >= 35ms -> picks frame 5.
    nb_fwd = find_temporal_neighbor(
        3, +1, posed_vertices=posed, timestamps=timestamps,
        frame_indices=frame_indices, identities=identities,
        total_frames=6, max_gap=0.25, min_dt=0.035, max_steps=4,
    )
    assert nb_fwd is not None
    assert nb_fwd[0] == pytest.approx(0.081)
    assert nb_fwd[1][0, 0] == pytest.approx(5.0)

    # Identity change between frame 4 and 5 blocks stepping into frame 5 (falls back to frame 4).
    identities_split = np.array([0, 0, 0, 0, 0, 1], dtype=np.int64)
    nb_id = find_temporal_neighbor(
        3, +1, posed_vertices=posed, timestamps=timestamps,
        frame_indices=frame_indices, identities=identities_split,
        total_frames=6, max_gap=0.25, min_dt=0.035, max_steps=4,
    )
    assert nb_id is not None
    assert nb_id[0] == pytest.approx(0.015)
    assert nb_id[1][0, 0] == pytest.approx(4.0)

    # Non-contiguous frame_indices gap immediately stops traversal.
    frame_indices_gap = np.array([0, 1, 2, 3, 10, 11], dtype=np.int64)
    nb_gap = find_temporal_neighbor(
        3, +1, posed_vertices=posed, timestamps=timestamps,
        frame_indices=frame_indices_gap, identities=identities,
        total_frames=6, max_gap=0.25, min_dt=0.035, max_steps=4,
    )
    assert nb_gap is None


def test_compute_frame_rd_init_vsplit_turnaround_and_aliasing_wrap():
    origin, th, vertices, faces, spread = _square_patch()

    # Turnaround frame: central velocity cancels to ~0, backward=+2.8 m/s (receding, -Z),
    # forward=-2.6 m/s (approaching, +Z).
    vel_central = np.zeros_like(vertices)
    vel_back = np.broadcast_to([0.0, 0.0, -2.8], vertices.shape).copy()
    vel_fwd = np.broadcast_to([0.0, 0.0, +2.6], vertices.shape).copy()

    legacy = compute_frame_rd_init(
        vertices, faces, vel_central, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
    )
    vsplit = compute_frame_rd_init(
        vertices, faces, vel_central, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
        vertex_velocity_back=vel_back,
        vertex_velocity_fwd=vel_fwd,
        split_velocity_channels=True,
        doppler_wrap_max_mps=8.0,
    )
    assert legacy['features'].shape[1] == len(RD_FEATURE_NAMES) == 8
    assert vsplit['features'].shape[1] == len(RD_FEATURE_NAMES_VSPLIT) == 10

    g_legacy = scatter_rd_init(legacy['cells'], legacy['features'])
    g_vsplit = scatter_rd_init(vsplit['cells'], vsplit['features'])
    assert g_legacy.shape == (8, RD_RANGE_BINS, RD_DOPPLER_BINS)
    assert g_vsplit.shape == (10, RD_RANGE_BINS, RD_DOPPLER_BINS)

    # Legacy 0..7 channels are preserved identically when central velocities are within Nyquist.
    np.testing.assert_allclose(g_vsplit[:8], g_legacy, atol=1e-6)
    # Central hits stay near zero Doppler (bin 64).
    assert g_vsplit[0, :, 60:69].sum() > 0.0
    assert g_vsplit[0, :, :31].sum() == 0.0
    assert g_vsplit[0, :, 98:].sum() == 0.0
    # Channel 8 (vback) lights up positive fast Doppler (|v| >= 2 m/s, bin >= 98).
    assert g_vsplit[8, :, 98:].sum() > 0.0
    assert g_vsplit[8, :, :64].sum() == 0.0
    # Channel 9 (vfwd) lights up negative fast Doppler (|v| >= 2 m/s, bin <= 30).
    assert g_vsplit[9, :, :31].sum() > 0.0
    assert g_vsplit[9, :, 64:].sum() == 0.0

    # Aliased speed (+4.5 m/s receding -> wraps past bin 127 onto negative fast edge ~bin 10).
    vel_alias = np.broadcast_to([0.0, 0.0, -4.5], vertices.shape).copy()
    no_wrap = compute_frame_rd_init(
        vertices, faces, vel_alias, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
        split_velocity_channels=True, doppler_wrap_max_mps=None,
    )
    assert len(no_wrap['cells']) == 0
    assert no_wrap['features'].shape == (0, 10)

    wrapped = compute_frame_rd_init(
        vertices, faces, vel_alias, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
        vertex_velocity_back=vel_alias,
        split_velocity_channels=True, doppler_wrap_max_mps=8.0,
    )
    assert len(wrapped['cells']) > 0
    g_wrap = scatter_rd_init(wrapped['cells'], wrapped['features'])
    expected_bin = (int(round(4.5 / VELOCITY_STEP)) + RD_ZERO_DOPPLER) % RD_DOPPLER_BINS
    assert expected_bin < 20
    assert g_wrap[0, :, max(0, expected_bin - 3):expected_bin + 4].sum() > 0.0
    assert g_wrap[8, :, max(0, expected_bin - 3):expected_bin + 4].sum() > 0.0
    # Missing forward velocity leaves channel 9 cleanly zeroed.
    assert g_wrap[9].sum() == 0.0

    # Unphysical glitch > doppler_wrap_max_mps (9.5 m/s > 8.0 m/s) is dropped cleanly.
    vel_glitch = np.broadcast_to([0.0, 0.0, -9.5], vertices.shape).copy()
    glitched = compute_frame_rd_init(
        vertices, faces, vel_glitch, spread, th, origin,
        supersample=1, ground_bounce=False, raster_backend='numpy',
        vertex_velocity_back=vel_glitch,
        split_velocity_channels=True, doppler_wrap_max_mps=8.0,
    )
    assert len(glitched['cells']) == 0
    assert glitched['features'].shape == (0, 10)


def test_prepare_vsplit_cache_chunk_invariant_and_detector_train_auto_channels(fixture, tmp_path: Path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    data_root = tmp_path / 'source'
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    origins = _write_test_origins(index, tmp_path / 'origins.csv')

    rd_w1 = tmp_path / 'rd_vsplit_w1'
    rd_w2 = tmp_path / 'rd_vsplit_w2'
    rd_legacy = tmp_path / 'rd_legacy'
    common = [
        '--cache', str(cache),
        '--data-root', str(data_root),
        '--smpl-model', str(smpl_model),
        '--origins', str(origins),
        '--split', 'train', 'val',
        '--supersample', '1',
        '--raster-backend', 'numpy',
    ]
    vsplit_flags = [
        '--split-velocity-channels',
        '--velocity-min-dt-ms', '35.0',
        '--doppler-wrap-max-mps', '8.0',
    ]

    # Guard: --velocity-min-dt-ms without --split-velocity-channels must fail CLI parsing.
    with pytest.raises(SystemExit):
        prepare_rd_main([*common, '--velocity-min-dt-ms', '35.0', '--output', str(tmp_path / 'bad')])

    assert prepare_rd_main([*common, *vsplit_flags, '--workers', '1', '--chunk-frames', '4', '--output', str(rd_w1)]) == 0
    assert prepare_rd_main([*common, *vsplit_flags, '--workers', '2', '--chunk-frames', '3', '--output', str(rd_w2)]) == 0
    assert prepare_rd_main([*common, '--workers', '1', '--chunk-frames', '4', '--output', str(rd_legacy)]) == 0

    idx1 = json.loads((rd_w1 / 'index.json').read_text(encoding='utf-8'))
    idx2 = json.loads((rd_w2 / 'index.json').read_text(encoding='utf-8'))
    idx_leg = json.loads((rd_legacy / 'index.json').read_text(encoding='utf-8'))
    assert tuple(idx1['rd_feature_names']) == RD_FEATURE_NAMES_VSPLIT
    assert tuple(idx_leg['rd_feature_names']) == RD_FEATURE_NAMES
    assert idx1['preparation_signature'] == idx2['preparation_signature']
    assert idx1['preparation_signature'] != idx_leg['preparation_signature']
    assert idx1['raycast']['split_velocity_channels'] is True
    assert idx1['raycast']['velocity_min_dt_ms'] == 35.0
    assert idx1['raycast']['doppler_wrap_max_mps'] == 8.0
    assert 'split_velocity_channels' not in idx_leg['raycast']

    # Chunk-invariance check across different worker counts and chunk boundaries.
    for name in idx1['sequences']:
        with np.load(rd_w1 / idx1['sequences'][name]['file']) as z1, np.load(
                rd_w2 / idx2['sequences'][name]['file']) as z2:
            assert z1['init_features'].shape[1] == 10
            for key in ('init_offsets', 'init_cells', 'init_features', 'init_anchors', 'init_direct_ray_counts',
                        'gt_offsets', 'gt_cells', 'gt_counts'):
                np.testing.assert_array_equal(z1[key], z2[key])

    # PairedRDClips yields [F, 10, 128, 128] rd_init tensors.
    cfg_ds = RadarRDDetectorConfig(
        feature_dim=index['feature_dim'], window=index['window'],
        clip_frames=2, context_frames=0, in_rd_channels=10,
    )
    ds = rd_clip_dataset(cache, rd_w1, 'train', cfg_ds, seed=0, stride=1, preload=True, allow_partial=True)
    assert isinstance(ds, PairedRDClips)
    assert ds.in_rd_channels == 10
    sample = ds[0]
    assert sample['rd_init'].shape == (2, 10, RD_RANGE_BINS, RD_DOPPLER_BINS)
    assert float(sample['rd_init'][:, 8:].sum()) > 0.0

    # train_rd_detector auto-configures in_rd_channels=10 and works with circular + row-attn + cal losses.
    run_dir = tmp_path / 'run_vsplit'
    train_args = [
        '--cache', str(cache),
        '--rd-cache', str(rd_w1),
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
        '--full-eval-every', '2',
        '--save-every', '2',
        '--log-every', '1',
        '--doppler-circular',
        '--doppler-row-attn',
        '--doppler-row-attn-heads', '4',
        '--bce-norm-constant', '128.0',
        '--fast-row-count-weight', '0.15',
        '--fast-row-speed-mps', '2.0',
        '--fast-row-norm', '4.0',
    ]
    assert train_rd_main([*train_args, '--steps', '2']) == 0
    ckpt = load_checkpoint_file(run_dir / 'last.pt')
    assert ckpt['identity']['model']['in_rd_channels'] == 10

    # Resuming a 10-channel checkpoint against an 8-channel legacy cache must be rejected.
    bad_args = [
        *train_args[:2],
        '--rd-cache', str(rd_legacy),
        *train_args[4:],
        '--steps', '3',
        '--resume', str(run_dir / 'last.pt'),
    ]
    with pytest.raises(ValueError, match='in_rd_channels'):
        train_rd_main(bad_args)
