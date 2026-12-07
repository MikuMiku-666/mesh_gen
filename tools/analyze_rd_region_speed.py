"""Attribute measured RD returns to SMPL body parts and compare radial-speed windows.

Read-only: reads the training cache, the compact SMPL labels and the verified radar origins,
and never writes to the dataset or to any cache.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.geometry import SMPLGeometry, load_projected_geometry
from radar_diffusion.prepare import _json_write, _outside_source
from radar_diffusion.rd_angle_parts import ARM_GATE, arm_consistency_flags
from radar_diffusion.rd_init import RD_DOPPLER_BINS, backproject_gt_rd, load_radar1_origins
from radar_diffusion.rd_region_speed import (DEFAULT_SCALES, DEFAULT_TOLERANCES,
                                             RegionSpeedAccumulator, dominant_radial,
                                             nearest_vertex, part_labels, point_rd_bins,
                                             radial_unit, velocity_flavors)
from radar_diffusion.rd_speed_metrics import DEFAULT_SPEED_EDGES
from radar_diffusion.train import cache_manifest


_WORKER_STATE: dict = {}
_VERTEX_CACHE_LIMIT = 16


def _identities(frames):
    identities = np.full(len(frames), -1, dtype=np.int64)
    for i, frame in enumerate(frames):
        try:
            persons = frame.get('persons', ())
            if len(persons) == 1 and persons[0].get('id') is not None:
                value = float(persons[0]['id'])
                if math.isfinite(value) and value == int(value):
                    identities[i] = int(value)
        except (TypeError, ValueError, KeyError):
            continue
    return identities


def _init_worker(state):
    global _WORKER_STATE
    _WORKER_STATE = dict(state)
    _WORKER_STATE['encoder'] = SMPLGeometry(state['smpl_model'], surface_points=6,
                                            surface_velocity=False)


def _process_sequence(name):
    state = _WORKER_STATE
    encoder = state['encoder']
    smpl_path = state['data_root'] / name / 'smpl' / 'smpl.json'
    document = json.loads(smpl_path.read_text(encoding='utf-8-sig'))
    projected = load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
    frames = document['frames']
    identities = _identities(frames)
    base_path = state['cache_root'] / state['cache_index']['sequences'][name]['file']
    with np.load(base_path, allow_pickle=False) as z:
        base = {key: z[key].copy() for key in (
            'frame_indices', 'timestamps', 'centers', 'label_valid', 'radar_valid',
            'translations', 'attributes', 'offsets')}
    if len(frames) != len(base['frame_indices']):
        raise ValueError(f'{name}: SMPL frame count {len(frames)} != cached {len(base["frame_indices"])}')

    origin = np.asarray(state['origins'][name], dtype=np.float64)
    max_gap = float(state['max_gap_seconds'])
    centers = np.unique(base['centers'].astype(np.int64))
    if state['max_frames'] and len(centers) > state['max_frames']:
        picks = np.unique(np.linspace(0, len(centers) - 1, state['max_frames']).round().astype(np.int64))
        centers = centers[picks]

    posed: dict[int, dict] = {}

    def mesh(index):
        if index not in posed:
            if len(posed) >= _VERTEX_CACHE_LIMIT:
                posed.pop(next(iter(posed)))
            if not base['label_valid'][index]:
                posed[index] = None
            else:
                try:
                    posed[index] = encoder.world_mesh(
                        frames[index], projected_geometry=None if projected is None else projected[index])
                except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, IndexError):
                    posed[index] = None
        return posed[index]

    def neighbor(index, step):
        other = index + step
        if other < 0 or other >= len(frames):
            return None
        # Same neighbour rule as tools/prepare_rd_cache.py, so windows stay comparable.
        if (identities[other] != identities[index]
                or base['frame_indices'][other] != base['frame_indices'][index] + step):
            return None
        dt = float(base['timestamps'][other] - base['timestamps'][index]) * step
        if not (math.isfinite(dt) and 0.0 < dt <= max_gap):
            return None
        other_mesh = mesh(other)
        return None if other_mesh is None else (dt, np.asarray(other_mesh['vertices'], dtype=np.float64))

    keys = ('flagged', 'clean') if state['arm_gate_split'] else ('all',)
    accumulators = {key: RegionSpeedAccumulator(state['edges'], state['scales'], state['tolerances'])
                    for key in keys}
    gate_enabled = bool(state['arm_gate_split'] or state['exclude_arm_gate'])
    without_velocity = 0
    gate_skipped = 0

    for frame_index in centers:
        if not base['radar_valid'][frame_index] or not np.isfinite(base['timestamps'][frame_index]):
            continue
        rows = base['attributes'][base['offsets'][frame_index]:base['offsets'][frame_index + 1]]
        gt = backproject_gt_rd(rows, origin)
        nonzero = (rows != 0.0).any(axis=1)
        valid_rows = np.asarray(rows[nonzero], dtype=np.float64)
        r_bin, v_bin, in_grid = point_rd_bins(valid_rows[:, :3], valid_rows[:, 3], origin)
        if in_grid.any():
            linear = r_bin[in_grid] * RD_DOPPLER_BINS + v_bin[in_grid]
            cells, counts = np.unique(linear, return_counts=True)
            if not (np.array_equal(cells, gt['cells'].astype(np.int64))
                    and np.array_equal(counts, gt['counts'].astype(np.int64))):
                raise ValueError(f'{name}: per-point bins disagree with backproject_gt_rd at frame {frame_index}')

        current = mesh(frame_index)
        if current is None:
            without_velocity += 1
            continue
        points = valid_rows[in_grid][:, :3]
        flagged = False
        if gate_enabled and len(points):
            flags, _ = arm_consistency_flags(
                torch.as_tensor(points, dtype=torch.float32).reshape(1, -1, 3),
                torch.ones(1, len(points), dtype=torch.bool),
                torch.as_tensor(np.asarray(current['joints'], dtype=np.float32)).reshape(1, -1, 3))
            flagged = bool(flags.any())
        if flagged and state['exclude_arm_gate']:
            gate_skipped += 1
            continue

        previous = neighbor(frame_index, -1)
        following = neighbor(frame_index, +1)
        if previous is None and following is None:
            without_velocity += 1
            continue
        accumulator = accumulators[('flagged' if flagged else 'clean') if state['arm_gate_split'] else 'all']
        if previous is None or following is None:
            accumulator.single_sided_frames += 1

        vertices = np.asarray(current['vertices'], dtype=np.float64)
        flavors = velocity_flavors(vertices, previous, following)
        forward = flavors['forward'] if flavors['forward'] is not None else flavors['backward']
        backward = flavors['backward'] if flavors['backward'] is not None else flavors['forward']
        index, distance = nearest_vertex(points, vertices)
        direction, _ = radial_unit(points, origin)

        def radial(velocity):
            return np.einsum('ij,ij->i', np.asarray(velocity, dtype=np.float64)[index], direction)

        vr_forward = radial(forward)
        vr_backward = radial(backward)
        accumulator.frames += 1
        accumulator.raw_points += gt['raw_valid_points']
        accumulator.placeholder_rows += gt['placeholder_zero_rows']
        accumulator.out_of_bounds_points += gt['out_of_bounds_points']
        accumulator.update(dict(
            labels=part_labels(points, current['joints']),
            gt_bins=v_bin[in_grid],
            gt_radial=valid_rows[in_grid][:, 3],
            vr_central=radial(flavors['central']),
            vr_forward=vr_forward,
            vr_backward=vr_backward,
            vr_dominant=dominant_radial(vr_forward, vr_backward),
            vr_spread=np.abs(radial(flavors['spread'])),
            distance=distance))

    summary = dict(frames={key: value.frames for key, value in accumulators.items()},
                   gt_points={key: int(value.points.sum()) for key, value in accumulators.items()},
                   out_of_bounds_points={key: value.out_of_bounds_points
                                         for key, value in accumulators.items()},
                   single_sided_frames={key: value.single_sided_frames
                                        for key, value in accumulators.items()},
                   frames_without_velocity=without_velocity, arm_gate_frames=gate_skipped)
    return name, accumulators, summary


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True,
                        help='Existing training cache directory holding attributes/offsets/centers')
    parser.add_argument('--data-root', type=Path, required=True,
                        help='Read-only compact dataset root containing <seq>/smpl/smpl.json')
    parser.add_argument('--smpl-model', type=Path, required=True, help='Path to SMPL_NEUTRAL.pkl')
    parser.add_argument('--origins', type=Path, default=None,
                        help='Radar1 origin table (default: <data-root>/radar1_height_lookup.csv)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--sequence', action='append', help='Optional sequence key(s) for smoke runs')
    parser.add_argument('--max-frames-per-sequence', type=int, default=400,
                        help='Uniformly sampled accepted centers per sequence; 0 uses every center')
    parser.add_argument('--speed-bin-edges', type=float, nargs='+', default=list(DEFAULT_SPEED_EDGES))
    parser.add_argument('--scales', type=float, nargs='+', default=list(DEFAULT_SCALES))
    parser.add_argument('--tolerances', type=int, nargs='+', default=list(DEFAULT_TOLERANCES))
    parser.add_argument('--exclude-arm-gate', action='store_true',
                        help='Drop frames flagged by the SMPL arm consistency gate')
    parser.add_argument('--arm-gate-split', action='store_true',
                        help='Report frames flagged by the SMPL arm consistency gate as a separate group')
    parser.add_argument('--workers', type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.max_frames_per_sequence < 0 or args.workers < 1:
        parser.error('--max-frames-per-sequence must be nonnegative and --workers at least 1')
    try:
        RegionSpeedAccumulator(args.speed_bin_edges, args.scales, args.tolerances)
    except ValueError as error:
        parser.error(str(error))
    return args


def _summary_line(summary, top):
    return dict(frames=summary['frames'], gt_points=summary['gt_points'],
                unmatched_fraction=summary['unmatched_fraction'],
                parts={name: dict(
                    gt_point_fraction=part['gt_point_fraction'],
                    high_speed_share=part['buckets'][top]['fraction_of_bucket'],
                    central_tol0=part['buckets'][top]['coverage']['central']['tol0'],
                    dominant_tol0=part['buckets'][top]['coverage']['dominant']['tol0'],
                    ratio_p50=part['buckets'][top]['ratio_gt_over_dominant']['p50'])
                    for name, part in summary['parts'].items()})


def main(argv=None):
    args = _arguments(argv)
    cache_root = args.cache.resolve()
    data_root = args.data_root.resolve()
    smpl_model = args.smpl_model.resolve()
    output = args.output.resolve()
    origins_path = (args.origins if args.origins is not None
                    else data_root / 'radar1_height_lookup.csv').resolve()
    _outside_source(data_root, output)
    _outside_source(cache_root, output)
    if not smpl_model.is_file():
        raise FileNotFoundError(f'SMPL model not found: {smpl_model}')

    cache_index = json.loads((cache_root / 'index.json').read_text(encoding='utf-8'))
    fingerprint = cache_manifest(cache_root, cache_index)['fingerprint']
    requested = [split for split in dict.fromkeys(args.split) if cache_index.get('splits', {}).get(split)]
    if len(requested) != len(dict.fromkeys(args.split)):
        raise ValueError('No sequences in one of the requested splits')
    selected_by_split = {split: list(cache_index['splits'][split]) for split in requested}
    if args.sequence:
        chosen = set(args.sequence)
        available = {name for names in selected_by_split.values() for name in names}
        unknown = sorted(chosen - available)
        if unknown:
            raise ValueError(f'Unknown sequence(s) for selected splits: {", ".join(unknown[:5])}')
        selected_by_split = {split: [name for name in names if name in chosen]
                             for split, names in selected_by_split.items()}
    selected_sequences = [name for names in selected_by_split.values() for name in names]
    if not selected_sequences:
        raise ValueError('No sequences selected for region speed analysis')
    origins = load_radar1_origins(origins_path, selected_sequences)

    encoder = SMPLGeometry(smpl_model, surface_points=6, surface_velocity=False)
    for env_key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[env_key] = '1'
    worker_state = dict(
        cache_root=cache_root, cache_index=cache_index, data_root=data_root, smpl_model=smpl_model,
        origins=origins, max_gap_seconds=cache_index.get('max_gap_seconds', 0.25),
        max_frames=args.max_frames_per_sequence, edges=tuple(args.speed_bin_edges),
        scales=tuple(args.scales), tolerances=tuple(args.tolerances),
        exclude_arm_gate=bool(args.exclude_arm_gate), arm_gate_split=bool(args.arm_gate_split))

    results = {}
    worker_count = min(args.workers, len(selected_sequences))
    print(f'Region speed analysis: {len(selected_sequences)} sequence(s), {worker_count} worker(s)',
          flush=True)
    if worker_count == 1:
        _init_worker(worker_state)
        for name in tqdm(selected_sequences, desc='Analyzing sequences', unit='seq', dynamic_ncols=True):
            results[name] = _process_sequence(name)[1:]
    else:
        with ProcessPoolExecutor(max_workers=worker_count, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=_init_worker, initargs=(worker_state,)) as pool:
            futures = {pool.submit(_process_sequence, name): name for name in selected_sequences}
            try:
                for future in tqdm(as_completed(futures), total=len(futures), desc='Analyzing sequences',
                                   unit='seq', dynamic_ncols=True):
                    name, accumulators, summary = future.result()
                    results[name] = (accumulators, summary)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    keys = ('flagged', 'clean') if args.arm_gate_split else ('all',)
    report = RegionSpeedAccumulator(args.speed_bin_edges, args.scales, args.tolerances).metadata() | dict(
        training_cache=str(cache_root), training_cache_fingerprint=fingerprint,
        smpl_asset_sha256=encoder.metadata['asset_sha256'], origins_file=str(origins_path),
        arm_gate=dict(enabled=bool(args.arm_gate_split or args.exclude_arm_gate),
                      split=bool(args.arm_gate_split), exclude=bool(args.exclude_arm_gate),
                      thresholds=ARM_GATE),
        frame_selection='Unique accepted centers, uniformly subsampled per sequence when limited; '
                        'frames without a valid temporal neighbour are excluded from every total',
        splits={})
    for split, names in selected_by_split.items():
        groups = {key: RegionSpeedAccumulator(args.speed_bin_edges, args.scales, args.tolerances)
                  for key in keys}
        actions: dict[str, RegionSpeedAccumulator] = {}
        for name in names:
            accumulators, _ = results[name]
            for key in keys:
                groups[key].merge(accumulators[key])
            merged = RegionSpeedAccumulator(args.speed_bin_edges, args.scales, args.tolerances)
            for key in keys:
                merged.merge(accumulators[key])
            match = re.search(r'_people\d+_(?:fast|slow)_(.+)_\d+$', Path(name).name)
            action = match.group(1) if match else 'unknown'
            actions.setdefault(action, RegionSpeedAccumulator(
                args.speed_bin_edges, args.scales, args.tolerances)).merge(merged)
        pooled = RegionSpeedAccumulator(args.speed_bin_edges, args.scales, args.tolerances)
        for key in keys:
            pooled.merge(groups[key])
        pooled.frames_without_velocity = sum(results[name][1]['frames_without_velocity'] for name in names)
        pooled.arm_gate_frames = sum(results[name][1]['arm_gate_frames'] for name in names)
        entry = pooled.report() | dict(
            sequences=len(names),
            per_sequence={name: results[name][1] for name in names},
            by_action={action: value.report(compact=True) for action, value in sorted(actions.items())})
        if args.arm_gate_split:
            entry['by_arm_gate'] = {key: value.report() for key, value in groups.items()}
        report['splits'][split] = entry
    _json_write(output, report)

    top = f'abs_ge_{max(args.speed_bin_edges):g}'
    for split, summary in report['splits'].items():
        print(json.dumps(dict(split=split, pooled=_summary_line(summary, top)), indent=2), flush=True)
        for key, group in summary.get('by_arm_gate', {}).items():
            print(json.dumps(dict(split=split, arm_gate=key, **_summary_line(group, top)), indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
