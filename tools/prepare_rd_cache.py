"""Build a verified sparse SMPL first-hit RD_init + measured GT_RD cache in parallel.

Supports both multi-sequence and intra-sequence frame-chunk parallelism across
CPU worker processes while preserving deterministic per-sequence outputs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import FEATURE_VERSION, smpl_features
from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.geometry import (
    MMBODY_PROJECTED_FEATURE_VERSION,
    SMPLGeometry,
    load_projected_geometry,
)
from radar_diffusion.prepare import _json_write, _outside_source
from radar_diffusion.rd_init import (
    CELL_ANCHOR_NAMES,
    RD_CACHE_VERSION,
    RD_DOPPLER_BINS,
    RD_FEATURE_NAMES,
    RD_FEATURE_NAMES_VSPLIT,
    RD_RANGE_BINS,
    RD_ZERO_DOPPLER,
    backproject_gt_rd,
    compute_frame_rd_init,
    compute_vertex_velocity,
    file_sha256,
    find_temporal_neighbor,
    load_radar1_origins,
    resolve_raster_backend,
)
from radar_diffusion.train import cache_manifest


_WORKER_STATE = None
_WORKER_SEQ_CACHE: dict[str, tuple] = {}


@contextmanager
def _cache_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.preparation.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f'Another RD cache builder is writing {output}') from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f'Another RD cache builder is writing {output}') from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _write_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f'.tmp-{os.getpid()}')
    try:
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _parse_person_identities(frames: list[dict]) -> np.ndarray:
    identities = np.full(len(frames), -1, dtype=np.int64)
    for i, frame in enumerate(frames):
        try:
            persons = frame.get('persons', ())
            if len(persons) == 1 and persons[0].get('id') is not None:
                val = float(persons[0]['id'])
                if math.isfinite(val) and val == int(val):
                    identities[i] = int(val)
        except (TypeError, ValueError, KeyError):
            continue
    return identities


def _init_worker(state: dict) -> None:
    global _WORKER_STATE, _WORKER_SEQ_CACHE
    _WORKER_STATE = dict(state)
    _WORKER_STATE['encoder'] = SMPLGeometry(state['smpl_model'], surface_points=6, surface_velocity=False)
    _WORKER_SEQ_CACHE = {}


def _load_worker_sequence(name: str) -> tuple:
    if name not in _WORKER_SEQ_CACHE:
        _WORKER_SEQ_CACHE.clear()
        state = _WORKER_STATE
        smpl_path = state['data_root'] / name / 'smpl' / 'smpl.json'
        document = json.loads(smpl_path.read_text(encoding='utf-8-sig'))
        encoder = state['encoder']
        projected = load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
        frames = document['frames']
        identities = _parse_person_identities(frames)

        base_path = state['cache_root'] / state['cache_index']['sequences'][name]['file']
        with np.load(base_path, allow_pickle=False) as z:
            base = {
                k: z[k].copy()
                for k in (
                    'frame_indices', 'timestamps', 'centers', 'label_valid',
                    'radar_valid', 'translations', 'attributes', 'offsets',
                )
            }
        _WORKER_SEQ_CACHE[name] = (frames, projected, identities, base)
    return _WORKER_SEQ_CACHE[name]


def _process_chunk(task: tuple[str, int, int]) -> tuple[str, int, int, dict]:
    name, start, stop = task
    state = _WORKER_STATE
    encoder: SMPLGeometry = state['encoder']
    raycast = state['raycast']
    origin = np.asarray(state['origins'][name], dtype=np.float64)
    max_gap = float(state['max_gap_seconds'])
    window = int(state['window'])

    frames, projected, identities, base = _load_worker_sequence(name)
    frame_indices = base['frame_indices']
    timestamps = base['timestamps']
    label_valid = base['label_valid']
    radar_valid = base['radar_valid']
    translations = base['translations']
    attributes = base['attributes']
    offsets = base['offsets']
    total_frames = len(frames)

    # Decode posed vertices once for [max(0, start-pad) .. min(T, stop+pad)] so boundary
    # velocity differences require no duplicate SMPL skinning and remain chunk-invariant.
    split_velocity = bool(raycast.get('split_velocity_channels', False))
    velocity_min_dt = float(raycast.get('velocity_min_dt_ms', 0.0)) / 1000.0
    doppler_wrap_max = raycast.get('doppler_wrap_max_mps')
    num_features = len(RD_FEATURE_NAMES_VSPLIT if split_velocity else RD_FEATURE_NAMES)
    neighbor_pad = 4 if (split_velocity and velocity_min_dt > 0.0) else 1
    lo = max(0, start - neighbor_pad)
    hi = min(total_frames, stop + neighbor_pad)
    posed_vertices: dict[int, np.ndarray] = {}
    for idx in range(lo, hi):
        if not label_valid[idx]:
            continue
        try:
            mesh = (
                encoder.world_mesh(frames[idx])
                if projected is None
                else encoder.world_mesh(frames[idx], projected_geometry=projected[idx])
            )
            verts = np.asarray(mesh['vertices'], dtype=np.float64)
            if np.isfinite(verts).all():
                posed_vertices[idx] = verts
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, IndexError):
            continue

    faces = encoder.faces
    count = stop - start
    init_valid = np.zeros(count, dtype=bool)
    gt_valid = np.zeros(count, dtype=bool)
    raw_valid_points = np.zeros(count, dtype=np.int32)
    placeholder_rows = np.zeros(count, dtype=np.int32)
    out_of_bounds_points = np.zeros(count, dtype=np.int32)
    max_r_res = 0.0
    max_v_res = 0.0

    init_cells_parts: list[np.ndarray] = []
    init_feat_parts: list[np.ndarray] = []
    init_anchor_parts: list[np.ndarray] = []
    init_ray_count_parts: list[np.ndarray] = []
    init_counts = np.zeros(count, dtype=np.int64)

    gt_cells_parts: list[np.ndarray] = []
    gt_count_parts: list[np.ndarray] = []
    gt_counts = np.zeros(count, dtype=np.int64)

    for offset_idx, f_idx in enumerate(range(start, stop)):
        if radar_valid[f_idx] and np.isfinite(timestamps[f_idx]):
            rows = attributes[offsets[f_idx]:offsets[f_idx + 1]]
            gt = backproject_gt_rd(rows, origin)
            gt_valid[offset_idx] = True
            raw_valid_points[offset_idx] = gt['raw_valid_points']
            placeholder_rows[offset_idx] = gt['placeholder_zero_rows']
            out_of_bounds_points[offset_idx] = gt['out_of_bounds_points']
            max_r_res = max(max_r_res, gt['max_range_bin_residual'])
            max_v_res = max(max_v_res, gt['max_doppler_bin_residual'])
            gt_counts[offset_idx] = len(gt['cells'])
            if len(gt['cells']):
                gt_cells_parts.append(gt['cells'])
                gt_count_parts.append(gt['counts'])

        if f_idx not in posed_vertices or not np.isfinite(timestamps[f_idx]):
            continue

        prev_neighbor = None
        if (f_idx > 0 and (f_idx - 1) in posed_vertices
                and identities[f_idx] == identities[f_idx - 1]
                and frame_indices[f_idx] == frame_indices[f_idx - 1] + 1):
            dt_prev = float(timestamps[f_idx] - timestamps[f_idx - 1])
            if math.isfinite(dt_prev) and 0.0 < dt_prev <= max_gap:
                prev_neighbor = (dt_prev, posed_vertices[f_idx - 1])

        next_neighbor = None
        if (f_idx + 1 < total_frames and (f_idx + 1) in posed_vertices
                and identities[f_idx + 1] == identities[f_idx]
                and frame_indices[f_idx + 1] == frame_indices[f_idx] + 1):
            dt_next = float(timestamps[f_idx + 1] - timestamps[f_idx])
            if math.isfinite(dt_next) and 0.0 < dt_next <= max_gap:
                next_neighbor = (dt_next, posed_vertices[f_idx + 1])

        vel_back = None
        vel_fwd = None
        if prev_neighbor is None and next_neighbor is None:
            if window == 1:
                vel = np.zeros_like(posed_vertices[f_idx])
                vel_spread = np.zeros_like(vel)
            else:
                continue
        else:
            vel, vel_spread = compute_vertex_velocity(posed_vertices[f_idx], prev_neighbor, next_neighbor)
            if split_velocity:
                if velocity_min_dt > 0.0:
                    prev_s = find_temporal_neighbor(
                        f_idx, -1,
                        posed_vertices=posed_vertices,
                        timestamps=timestamps,
                        frame_indices=frame_indices,
                        identities=identities,
                        total_frames=total_frames,
                        max_gap=max_gap,
                        min_dt=velocity_min_dt,
                        max_steps=neighbor_pad,
                    )
                    next_s = find_temporal_neighbor(
                        f_idx, +1,
                        posed_vertices=posed_vertices,
                        timestamps=timestamps,
                        frame_indices=frame_indices,
                        identities=identities,
                        total_frames=total_frames,
                        max_gap=max_gap,
                        min_dt=velocity_min_dt,
                        max_steps=neighbor_pad,
                    )
                else:
                    prev_s = prev_neighbor
                    next_s = next_neighbor
                if prev_s is not None:
                    vel_back = (posed_vertices[f_idx] - prev_s[1]) / prev_s[0]
                if next_s is not None:
                    vel_fwd = (next_s[1] - posed_vertices[f_idx]) / next_s[0]

        rd_init = compute_frame_rd_init(
            posed_vertices[f_idx],
            faces,
            vel,
            vel_spread,
            translations[f_idx],
            origin,
            angle_limit_deg=raycast['angle_limit_deg'],
            angle_step_deg=raycast['angle_step_deg'],
            supersample=raycast['supersample'],
            ground_bounce=raycast['ground_bounce'],
            ground_supersample=raycast['ground_supersample'],
            floor_z=raycast['floor_z'],
            ground_plane_normal=raycast.get('ground_plane_normal'),
            antenna_cosine_exponent=raycast['antenna_cosine_exponent'],
            specular_power=raycast['specular_power'],
            specular_weight=raycast['specular_weight'],
            raster_backend=state['raster_backend'],
            native_cache_dir=state['native_cache_dir'],
            vertex_velocity_back=vel_back,
            vertex_velocity_fwd=vel_fwd,
            split_velocity_channels=split_velocity,
            doppler_wrap_max_mps=doppler_wrap_max,
        )
        init_valid[offset_idx] = True
        init_counts[offset_idx] = len(rd_init['cells'])
        if len(rd_init['cells']):
            init_cells_parts.append(rd_init['cells'])
            init_feat_parts.append(rd_init['features'])
            init_anchor_parts.append(rd_init['anchors'])
            init_ray_count_parts.append(rd_init['direct_ray_counts'])

    payload = dict(
        init_valid=init_valid,
        gt_valid=gt_valid,
        raw_valid_points=raw_valid_points,
        placeholder_rows=placeholder_rows,
        out_of_bounds_points=out_of_bounds_points,
        max_range_bin_residual=max_r_res,
        max_doppler_bin_residual=max_v_res,
        init_counts=init_counts,
        init_cells=(np.concatenate(init_cells_parts) if init_cells_parts else np.empty(0, dtype=np.uint16)),
        init_features=(
            np.concatenate(init_feat_parts)
            if init_feat_parts
            else np.empty((0, num_features), dtype=np.float16)
        ),
        init_anchors=(
            np.concatenate(init_anchor_parts)
            if init_anchor_parts
            else np.empty((0, len(CELL_ANCHOR_NAMES)), dtype=np.float16)
        ),
        init_direct_ray_counts=(np.concatenate(init_ray_count_parts)
                                if init_ray_count_parts else np.empty(0, dtype=np.uint32)),
        gt_counts_per_frame=gt_counts,
        gt_cells=(np.concatenate(gt_cells_parts) if gt_cells_parts else np.empty(0, dtype=np.uint16)),
        gt_counts=(np.concatenate(gt_count_parts) if gt_count_parts else np.empty(0, dtype=np.uint16)),
    )
    return name, start, stop, payload


def _verify_sequence_inputs(
    name: str,
    cache_root: Path,
    cache_index: dict,
    data_root: Path,
    encoder: SMPLGeometry,
) -> tuple[Path, str, str, dict[str, np.ndarray]]:
    smpl_path = data_root / name / 'smpl' / 'smpl.json'
    if not smpl_path.is_file():
        raise FileNotFoundError(f'Missing SMPL file for {name}: {smpl_path}')
    smpl_bytes = smpl_path.read_bytes()
    smpl_hash = hashlib.sha256(smpl_bytes).hexdigest()
    document = json.loads(smpl_bytes.decode('utf-8-sig'))
    base_fv = cache_index.get('feature_version', FEATURE_VERSION).split('+', 1)[0]
    if document.get('feature_version', FEATURE_VERSION) != base_fv:
        raise ValueError(f'{name}: SMPL feature_version differs from training cache')
    load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
    frames = document['frames']

    base_path = cache_root / cache_index['sequences'][name]['file']
    base_hash = file_sha256(base_path)
    with np.load(base_path, allow_pickle=False) as z:
        meta = {
            k: z[k].copy()
            for k in (
                'frame_indices', 'timestamps', 'centers', 'label_valid',
                'radar_valid', 'features', 'translations',
            )
        }
    if len(frames) != len(meta['frame_indices']):
        raise ValueError(f'{name}: SMPL frame count {len(frames)} != cached {len(meta["frame_indices"])}')

    base_pos = cache_index.get('physics', {}).get('base_radar_position_m', cache_index['radar_position_m'])
    base_pos = cache_index['sequences'][name].get('radar_position_m', base_pos)
    regenerated, translations, valid, _, source_indices = smpl_features(
        frames, meta['timestamps'], base_pos, cache_index.get('max_gap_seconds', 0.25)
    )
    if (not np.array_equal(source_indices, meta['frame_indices'])
            or not np.array_equal(valid, meta['label_valid'])
            or not np.allclose(regenerated, meta['features'], atol=2e-5, rtol=2e-5)
            or not np.array_equal(translations, meta['translations'])):
        raise ValueError(f'{name}: source SMPL no longer matches training cache; rebuild base cache first')
    return smpl_path, smpl_hash, base_hash, meta


def _summarize_sequence_npz(path: Path, rel_file: str) -> dict:
    digest = file_sha256(path)
    with np.load(path, allow_pickle=False) as z:
        centers = z['centers']
        init_offsets = z['init_offsets']
        init_cells = z['init_cells']
        init_features = z['init_features']
        gt_offsets = z['gt_offsets']
        gt_cells = z['gt_cells']
        raw_pts = z['raw_valid_points']
        oob_pts = z['out_of_bounds_points']
        origin = z['radar_origin_m'].tolist()
        max_r_res = float(z['max_range_bin_residual'])
        max_v_res = float(z['max_doppler_bin_residual'])
        total_frames = int(len(z['frame_indices']))

        if not (z['init_valid'][centers].all() and z['gt_valid'][centers].all()):
            raise ValueError(f'{path}: accepted centers are missing valid RD_init or GT_RD')

        gt_total = 0
        init_direct_total = 0
        init_all_total = 0
        exact_direct_hits = 0
        exact_all_hits = 0
        for c in centers:
            g0, g1 = int(gt_offsets[c]), int(gt_offsets[c + 1])
            i0, i1 = int(init_offsets[c]), int(init_offsets[c + 1])
            g_c = gt_cells[g0:g1]
            i_c = init_cells[i0:i1]
            direct_mask = init_features[i0:i1, 0] > 0.5
            i_dir = i_c[direct_mask]
            gt_total += len(g_c)
            init_direct_total += len(i_dir)
            init_all_total += len(i_c)
            if len(g_c) and len(i_c):
                exact_all_hits += int(np.isin(g_c, i_c, assume_unique=True).sum())
            if len(g_c) and len(i_dir):
                exact_direct_hits += int(np.isin(g_c, i_dir, assume_unique=True).sum())

    return dict(
        file=rel_file,
        sha256=digest,
        radar_origin_m=[float(x) for x in origin],
        frames=total_frames,
        accepted_centers=int(len(centers)),
        accepted_raw_points=int(raw_pts[centers].sum()),
        accepted_out_of_bounds_points=int(oob_pts[centers].sum()),
        accepted_gt_cells=gt_total,
        accepted_init_direct_cells=init_direct_total,
        accepted_init_total_cells=init_all_total,
        exact_direct_hits=exact_direct_hits,
        exact_total_hits=exact_all_hits,
        exact_direct_recall=(exact_direct_hits / gt_total if gt_total else None),
        exact_total_recall=(exact_all_hits / gt_total if gt_total else None),
        max_range_bin_residual=max_r_res,
        max_doppler_bin_residual=max_v_res,
    )


def _assemble_and_save_sequence(
    out_path: Path,
    meta: dict[str, np.ndarray],
    chunks: list[tuple[int, int, dict]],
    *,
    signature: str,
    smpl_hash: str,
    base_hash: str,
    origin: tuple[float, float, float],
    num_features: int = len(RD_FEATURE_NAMES),
) -> None:
    chunks = sorted(chunks, key=lambda item: item[0])
    total = len(meta['frame_indices'])
    cursor = 0
    for start, stop, _ in chunks:
        if start != cursor:
            raise RuntimeError(f'Disjoint or missing chunk range: expected {cursor}, got {start}')
        cursor = stop
    if cursor != total:
        raise RuntimeError(f'Incomplete chunks: ended at {cursor}, expected {total}')

    init_valid = np.concatenate([c['init_valid'] for _, _, c in chunks])
    gt_valid = np.concatenate([c['gt_valid'] for _, _, c in chunks])
    raw_valid_points = np.concatenate([c['raw_valid_points'] for _, _, c in chunks])
    placeholder_rows = np.concatenate([c['placeholder_rows'] for _, _, c in chunks])
    out_of_bounds_points = np.concatenate([c['out_of_bounds_points'] for _, _, c in chunks])
    init_counts = np.concatenate([c['init_counts'] for _, _, c in chunks])
    gt_counts_frame = np.concatenate([c['gt_counts_per_frame'] for _, _, c in chunks])

    init_offsets = np.r_[0, np.cumsum(init_counts, dtype=np.int64)]
    gt_offsets = np.r_[0, np.cumsum(gt_counts_frame, dtype=np.int64)]

    init_cells_list = [c['init_cells'] for _, _, c in chunks if len(c['init_cells'])]
    init_feat_list = [c['init_features'] for _, _, c in chunks if len(c['init_features'])]
    init_anchor_list = [c['init_anchors'] for _, _, c in chunks if len(c['init_anchors'])]
    gt_cells_list = [c['gt_cells'] for _, _, c in chunks if len(c['gt_cells'])]
    gt_counts_list = [c['gt_counts'] for _, _, c in chunks if len(c['gt_counts'])]

    init_cells = np.concatenate(init_cells_list) if init_cells_list else np.empty(0, dtype=np.uint16)
    init_features = (
        np.concatenate(init_feat_list)
        if init_feat_list
        else np.empty((0, num_features), dtype=np.float16)
    )
    init_anchors = (
        np.concatenate(init_anchor_list)
        if init_anchor_list
        else np.empty((0, len(CELL_ANCHOR_NAMES)), dtype=np.float16)
    )
    init_direct_ray_counts = np.concatenate([c['init_direct_ray_counts'] for _, _, c in chunks])
    gt_cells = np.concatenate(gt_cells_list) if gt_cells_list else np.empty(0, dtype=np.uint16)
    gt_counts = np.concatenate(gt_counts_list) if gt_counts_list else np.empty(0, dtype=np.uint16)

    if not (init_valid[meta['centers']].all() and gt_valid[meta['centers']].all()):
        raise ValueError(f'{out_path}: accepted centers do not all have valid RD_init and GT_RD')
    if not (np.isfinite(init_features).all() and np.isfinite(init_anchors).all()):
        raise ValueError(f'{out_path}: nonfinite RD_init features or anchors')

    max_r_res = max((c['max_range_bin_residual'] for _, _, c in chunks), default=0.0)
    max_v_res = max((c['max_doppler_bin_residual'] for _, _, c in chunks), default=0.0)

    _write_npz_atomic(
        out_path,
        signature=np.asarray(signature),
        smpl_sha256=np.asarray(smpl_hash),
        base_sha256=np.asarray(base_hash),
        radar_origin_m=np.asarray(origin, dtype=np.float64),
        frame_indices=meta['frame_indices'],
        timestamps=meta['timestamps'],
        centers=meta['centers'],
        label_valid=meta['label_valid'],
        radar_valid=meta['radar_valid'],
        init_valid=init_valid,
        gt_valid=gt_valid,
        raw_valid_points=raw_valid_points,
        placeholder_rows=placeholder_rows,
        out_of_bounds_points=out_of_bounds_points,
        max_range_bin_residual=np.asarray(max_r_res, dtype=np.float64),
        max_doppler_bin_residual=np.asarray(max_v_res, dtype=np.float64),
        init_offsets=init_offsets,
        init_cells=init_cells,
        init_features=init_features,
        init_anchors=init_anchors,
        init_direct_ray_counts=init_direct_ray_counts,
        gt_offsets=gt_offsets,
        gt_cells=gt_cells,
        gt_counts=gt_counts,
    )


def _arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True,
                        help='Existing training/base cache directory')
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Read-only compact dataset root containing <seq>/smpl/smpl.json')
    parser.add_argument('--smpl-model', type=Path, required=True,
                        help='Path to SMPL_NEUTRAL.pkl')
    parser.add_argument('--origins', type=Path, default=None,
                        help='Path to radar1_height_lookup.csv or calibration JSON '
                             '(default: <data-root>/radar1_height_lookup.csv)')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output RD cache directory')
    parser.add_argument('--split', nargs='+', choices=('train', 'val', 'test'),
                        default=['train', 'val', 'test'])
    parser.add_argument('--sequence', action='append',
                        help='Optional specific sequence key(s) for partial/smoke preparation')
    parser.add_argument('--workers', type=int, default=min(32, os.cpu_count() or 1),
                        help='Parallel CPU worker processes (default: min(32, cpu_count))')
    parser.add_argument('--chunk-frames', type=int, default=128,
                        help='Frames per parallel task chunk (default: 128)')
    parser.add_argument('--supersample', type=int, default=4,
                        help='Direct angular first-hit sub-beams per degree (default: 4 -> 0.25 deg)')
    parser.add_argument('--ground-bounce', action=argparse.BooleanOptionalAction, default=True,
                        help='Include 1-bounce floor reflection channel (default: enabled)')
    parser.add_argument('--ground-supersample', type=int, default=1,
                        help='Floor mirror angular sub-beams per degree (default: 1 -> 1.0 deg)')
    parser.add_argument('--floor-z', type=float, default=0.0)
    parser.add_argument('--ground-plane-normal', type=float, nargs=3,
                        help='Unit upward normal for a floor using a different vertical axis')
    parser.add_argument('--angle-limit-deg', type=float, default=80.0)
    parser.add_argument('--angle-step-deg', type=float, default=1.0)
    parser.add_argument('--antenna-cosine-exponent', type=float, default=2.0)
    parser.add_argument('--specular-power', type=float, default=16.0)
    parser.add_argument('--specular-weight', type=float, default=0.5)
    parser.add_argument('--raster-backend', choices=('auto', 'native', 'numpy'), default='auto')
    parser.add_argument('--native-cache-dir', type=Path, default=None)
    parser.add_argument('--split-velocity-channels', action=argparse.BooleanOptionalAction, default=False,
                        help='Append backward/forward one-sided log-area channels (10 channels total)')
    parser.add_argument('--velocity-min-dt-ms', type=float, default=0.0,
                        help='Minimum temporal span in ms for split one-sided velocities (e.g. 35.0)')
    parser.add_argument('--doppler-wrap-max-mps', type=float, default=0.0,
                        help='Wrap Doppler bins modulo 128 for |vr| <= this speed in m/s (0 disables)')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.ground_plane_normal is not None and not np.isclose(np.linalg.norm(args.ground_plane_normal), 1.):
        parser.error('--ground-plane-normal must be a unit vector')
    if (args.workers < 1 or args.chunk_frames < 1 or args.supersample < 1
            or args.ground_supersample < 1
            or not all(math.isfinite(x) for x in (
                args.floor_z, args.angle_limit_deg, args.angle_step_deg,
                args.antenna_cosine_exponent, args.specular_power, args.specular_weight,
                args.velocity_min_dt_ms, args.doppler_wrap_max_mps,
            ))
            or args.angle_step_deg <= 0 or not 0 < args.angle_limit_deg < 90
            or args.antenna_cosine_exponent < 0 or args.specular_power < 0 or args.specular_weight < 0
            or args.velocity_min_dt_ms < 0 or args.doppler_wrap_max_mps < 0):
        parser.error('Invalid worker, chunk, angular grid, velocity, or scattering arguments')
    if args.velocity_min_dt_ms > 0 and not args.split_velocity_channels:
        parser.error('--velocity-min-dt-ms requires --split-velocity-channels')
    return args


def main(argv=None) -> int:
    args = _arguments(argv)
    cache_root = args.cache.resolve()
    data_root = args.data_root.resolve()
    smpl_model = args.smpl_model.resolve()
    output = args.output.resolve()
    origins_path = (args.origins if args.origins is not None else data_root / 'radar1_height_lookup.csv').resolve()

    _outside_source(data_root, output)
    _outside_source(cache_root, output)
    if not smpl_model.is_file():
        raise FileNotFoundError(f'SMPL model not found: {smpl_model}')

    cache_index = json.loads((cache_root / 'index.json').read_text(encoding='utf-8'))
    cache_fp = cache_manifest(cache_root, cache_index)['fingerprint']
    encoder = SMPLGeometry(smpl_model, surface_points=6, surface_velocity=False)
    backend = resolve_raster_backend(args.raster_backend)
    native_cache_dir = args.native_cache_dir.resolve() if args.native_cache_dir is not None else None
    if backend == 'native':
        # Compile once before spawning workers so all workers load the shared .so directly.
        from radar_diffusion.physics_visibility_native import _load_library
        _load_library(native_cache_dir)

    all_splits = [s for s in ('train', 'val', 'test') if s in cache_index['splits']]
    requested_splits = [s for s in args.split if s in cache_index['splits']]
    available = {s: list(cache_index['splits'][s]) for s in requested_splits}
    available_flat = [name for names in available.values() for name in names]
    if args.sequence:
        chosen = set(args.sequence)
        unknown = sorted(chosen - set(available_flat))
        if unknown:
            raise ValueError(f'Unknown sequence(s) for selected splits: {", ".join(unknown[:5])}')
        selected_by_split = {s: [n for n in names if n in chosen] for s, names in available.items()}
    else:
        selected_by_split = available
    selected_sequences = [n for names in selected_by_split.values() for n in names]
    if not selected_sequences:
        raise ValueError('No sequences selected for RD cache preparation')

    partial = bool(args.sequence) or set(requested_splits) != set(all_splits) or bool(cache_index.get('partial'))
    origins = load_radar1_origins(origins_path, selected_sequences)

    raycast = dict(
        angle_limit_deg=float(args.angle_limit_deg),
        angle_step_deg=float(args.angle_step_deg),
        supersample=int(args.supersample),
        ground_bounce=bool(args.ground_bounce),
        ground_supersample=int(args.ground_supersample),
        floor_z=float(args.floor_z),
        antenna_cosine_exponent=float(args.antenna_cosine_exponent),
        specular_power=float(args.specular_power),
        specular_weight=float(args.specular_weight),
    )
    if args.ground_plane_normal is not None:
        raycast['ground_plane_normal'] = args.ground_plane_normal
    if args.split_velocity_channels:
        raycast['split_velocity_channels'] = True
    if args.velocity_min_dt_ms > 0.0:
        raycast['velocity_min_dt_ms'] = float(args.velocity_min_dt_ms)
    if args.doppler_wrap_max_mps > 0.0:
        raycast['doppler_wrap_max_mps'] = float(args.doppler_wrap_max_mps)
    rd_feature_names = RD_FEATURE_NAMES_VSPLIT if args.split_velocity_channels else RD_FEATURE_NAMES
    grid_spec = dict(
        range_bins=RD_RANGE_BINS,
        doppler_bins=RD_DOPPLER_BINS,
        zero_doppler_bin=RD_ZERO_DOPPLER,
        range_step_m=RANGE_STEP,
        velocity_step_mps=VELOCITY_STEP,
    )
    signature = hashlib.sha256(json.dumps(dict(
        version=RD_CACHE_VERSION,
        training_cache_fingerprint=cache_fp,
        smpl_asset_sha256=encoder.metadata['asset_sha256'],
        grid=grid_spec,
        raycast=raycast,
        rd_feature_names=list(rd_feature_names),
        cell_anchor_names=list(CELL_ANCHOR_NAMES),
    ), sort_keys=True).encode('utf-8')).hexdigest()

    for env_key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[env_key] = '1'

    with _cache_lock(output):
        index_path = output / 'index.json'
        if index_path.is_file() and not args.overwrite:
            old_index = json.loads(index_path.read_text(encoding='utf-8'))
            if old_index.get('preparation_signature') != signature:
                raise ValueError('Output already holds an RD cache with a different configuration; '
                                 'choose a new output directory or pass --overwrite')

        verified_meta: dict[str, tuple[str, str, dict[str, np.ndarray]]] = {}
        pending_sequences: list[str] = []
        for name in tqdm(selected_sequences, desc='Verifying SMPL & cache alignment', unit='seq', dynamic_ncols=True):
            _, smpl_hash, base_hash, meta = _verify_sequence_inputs(
                name, cache_root, cache_index, data_root, encoder
            )
            verified_meta[name] = (smpl_hash, base_hash, meta)
            seq_npz = output / 'sequences' / f'{name}.npz'
            reused = False
            if seq_npz.is_file() and not args.overwrite:
                with np.load(seq_npz, allow_pickle=False) as z:
                    if (str(z['signature']) == signature
                            and str(z['smpl_sha256']) == smpl_hash
                            and str(z['base_sha256']) == base_hash
                            and np.allclose(z['radar_origin_m'], origins[name], atol=1e-9)):
                        reused = True
                    else:
                        raise ValueError(f'{name}: existing RD sequence NPZ differs from current inputs; '
                                         'choose a new output directory or pass --overwrite')
            if not reused:
                pending_sequences.append(name)

        tasks: list[tuple[str, int, int]] = []
        expected_chunks: dict[str, int] = {}
        for name in pending_sequences:
            total_frames = len(verified_meta[name][2]['frame_indices'])
            seq_tasks = [
                (name, start, min(total_frames, start + args.chunk_frames))
                for start in range(0, total_frames, args.chunk_frames)
            ]
            expected_chunks[name] = len(seq_tasks)
            tasks.extend(seq_tasks)

        if tasks:
            worker_state = dict(
                cache_root=cache_root,
                cache_index=cache_index,
                data_root=data_root,
                smpl_model=smpl_model,
                origins=origins,
                raycast=raycast,
                raster_backend=backend,
                native_cache_dir=native_cache_dir,
                max_gap_seconds=cache_index.get('max_gap_seconds', 0.25),
                window=cache_index['window'],
            )
            collected: dict[str, list[tuple[int, int, dict]]] = {name: [] for name in pending_sequences}
            worker_count = min(args.workers, len(tasks))
            print(
                f'RD cache preparation: {len(pending_sequences)} pending sequence(s), '
                f'{len(tasks)} frame chunk(s), {worker_count} worker(s), backend={backend}',
                flush=True,
            )
            if worker_count == 1:
                _init_worker(worker_state)
                for task in tqdm(tasks, desc='Ray-casting RD chunks', unit='chunk', dynamic_ncols=True):
                    name, start, stop, payload = _process_chunk(task)
                    collected[name].append((start, stop, payload))
                    if len(collected[name]) == expected_chunks[name]:
                        smpl_hash, base_hash, meta = verified_meta[name]
                        _assemble_and_save_sequence(
                            output / 'sequences' / f'{name}.npz',
                            meta,
                            collected.pop(name),
                            signature=signature,
                            smpl_hash=smpl_hash,
                            base_hash=base_hash,
                            origin=origins[name],
                            num_features=len(rd_feature_names),
                        )
            else:
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    mp_context=multiprocessing.get_context('spawn'),
                    initializer=_init_worker,
                    initargs=(worker_state,),
                ) as pool:
                    futures = {pool.submit(_process_chunk, task): task for task in tasks}
                    try:
                        for future in tqdm(as_completed(futures), total=len(futures),
                                           desc='Ray-casting RD chunks', unit='chunk', dynamic_ncols=True):
                            name, start, stop, payload = future.result()
                            collected[name].append((start, stop, payload))
                            if len(collected[name]) == expected_chunks[name]:
                                smpl_hash, base_hash, meta = verified_meta[name]
                                _assemble_and_save_sequence(
                                    output / 'sequences' / f'{name}.npz',
                                    meta,
                                    collected.pop(name),
                                    signature=signature,
                                    smpl_hash=smpl_hash,
                                    base_hash=base_hash,
                                    origin=origins[name],
                                    num_features=len(rd_feature_names),
                                )
                    except BaseException:
                        for future in futures:
                            future.cancel()
                        raise

        seq_summaries = {}
        for name in selected_sequences:
            rel_file = f'sequences/{name}.npz'
            seq_summaries[name] = _summarize_sequence_npz(output / rel_file, rel_file)

        split_stats = {}
        for split, names in selected_by_split.items():
            if not names:
                continue
            gt_cells_sum = sum(seq_summaries[n]['accepted_gt_cells'] for n in names)
            dir_hits_sum = sum(seq_summaries[n]['exact_direct_hits'] for n in names)
            all_hits_sum = sum(seq_summaries[n]['exact_total_hits'] for n in names)
            centers_sum = sum(seq_summaries[n]['accepted_centers'] for n in names)
            split_stats[split] = dict(
                sequences=len(names),
                accepted_centers=centers_sum,
                accepted_gt_cells=gt_cells_sum,
                mean_gt_cells_per_frame=(gt_cells_sum / centers_sum if centers_sum else 0.0),
                mean_init_direct_cells_per_frame=(
                    sum(seq_summaries[n]['accepted_init_direct_cells'] for n in names) / centers_sum
                    if centers_sum else 0.0
                ),
                mean_init_total_cells_per_frame=(
                    sum(seq_summaries[n]['accepted_init_total_cells'] for n in names) / centers_sum
                    if centers_sum else 0.0
                ),
                exact_direct_recall=(dir_hits_sum / gt_cells_sum if gt_cells_sum else None),
                exact_total_recall=(all_hits_sum / gt_cells_sum if gt_cells_sum else None),
                out_of_bounds_points=sum(seq_summaries[n]['accepted_out_of_bounds_points'] for n in names),
                max_range_bin_residual=max(seq_summaries[n]['max_range_bin_residual'] for n in names),
                max_doppler_bin_residual=max(seq_summaries[n]['max_doppler_bin_residual'] for n in names),
            )

        out_index = dict(
            version=RD_CACHE_VERSION,
            partial=partial,
            preparation_signature=signature,
            training_cache_reference=os.path.relpath(cache_root, output).replace('\\', '/'),
            training_cache_fingerprint=cache_fp,
            smpl_asset_sha256=encoder.metadata['asset_sha256'],
            origins_file=str(origins_path),
            origins_sha256=file_sha256(origins_path),
            raster_backend_used=backend,
            grid=grid_spec,
            raycast=raycast,
            rd_feature_names=list(rd_feature_names),
            cell_anchor_names=list(CELL_ANCHOR_NAMES),
            splits=selected_by_split,
            summary_by_split=split_stats,
            sequences=seq_summaries,
        )
        _json_write(index_path, out_index)
        print(json.dumps(split_stats, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
