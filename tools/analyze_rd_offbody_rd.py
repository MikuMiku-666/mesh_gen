"""Diagnose whether fast off-body radar returns share RD neighborhoods with near-body echoes.

Read-only: reads an existing training cache, cache-matched SMPL labels and verified radar
origins, and never modifies the dataset or any cache.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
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
from radar_diffusion.rd_init import backproject_gt_rd, load_radar1_origins
from radar_diffusion.rd_offbody_attribution import (
    DEFAULT_BROADBAND_MIN_VBINS, DEFAULT_CLOSER_MARGIN_M, DEFAULT_FAST_MPS,
    DEFAULT_LATERAL_MIN_M, DEFAULT_NEAR_ARM_M, DEFAULT_NEAR_M, DEFAULT_OFFBODY_M,
    OffbodyRDAccumulator, analyze_frame_offbody_rd,
)
from radar_diffusion.rd_region_speed import point_rd_bins
from radar_diffusion.splits import parse_sequence_name
from radar_diffusion.train import cache_manifest


_WORKER_STATE: dict = {}


def _action_name(sequence: str) -> str:
    leaf = Path(sequence).name
    try:
        return parse_sequence_name(leaf)['action']
    except ValueError:
        match = re.search(r'_people\d+_(?:fast|slow)_(.+)_\d+$', leaf)
        return match.group(1) if match else 'unknown'


def _init_worker(state: dict) -> None:
    global _WORKER_STATE
    _WORKER_STATE = dict(state)
    _WORKER_STATE['encoder'] = SMPLGeometry(state['smpl_model'], surface_points=1,
                                            surface_velocity=False)


def _new_accumulator(state: dict) -> OffbodyRDAccumulator:
    return OffbodyRDAccumulator(
        fast_mps=state['fast_mps'],
        offbody_m=state['offbody_m'],
        near_m=state['near_m'],
        loose_near_m=state['loose_near_m'],
        near_arm_m=state['near_arm_m'],
        lateral_min_m=state['lateral_min_m'],
        broadband_min_vbins=state['broadband_min_vbins'],
        closer_margin_m=state['closer_margin_m'],
    )


def _process_sequence(name: str):
    state = _WORKER_STATE
    encoder = state['encoder']
    seq_record = state['cache_index']['sequences'][name]
    smpl_path = state['data_root'] / name / 'smpl' / 'smpl.json'
    payload = smpl_path.read_bytes()
    expected_sha = seq_record.get('smpl_sha256')
    if expected_sha and hashlib.sha256(payload).hexdigest() != expected_sha:
        raise ValueError(f'{name}: SMPL file SHA256 differs from training cache ({smpl_path})')
    document = json.loads(payload.decode('utf-8-sig'))
    projected = load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
    frames = document['frames']

    base_path = state['cache_root'] / seq_record['file']
    with np.load(base_path, allow_pickle=False) as z:
        base = {key: z[key].copy() for key in (
            'frame_indices', 'timestamps', 'centers', 'label_valid', 'radar_valid',
            'attributes', 'offsets')}
    if len(frames) != len(base['frame_indices']):
        raise ValueError(f'{name}: SMPL frame count {len(frames)} != cached {len(base["frame_indices"])}')

    origin = np.asarray(state['origins'][name], dtype=np.float64)
    centers = np.unique(base['centers'].astype(np.int64))
    if state['max_frames'] and len(centers) > state['max_frames']:
        picks = np.unique(np.linspace(0, len(centers) - 1, state['max_frames']).round().astype(np.int64))
        centers = centers[picks]

    keys = ('flagged', 'clean') if state['arm_gate_split'] else ('all',)
    accumulators = {key: _new_accumulator(state) for key in keys}
    gate_enabled = bool(state['arm_gate_split'] or state['exclude_arm_gate'])
    fast_mps = float(state['fast_mps'])
    without_mesh = 0
    gate_skipped = 0

    for frame_index in centers:
        if not base['radar_valid'][frame_index] or not np.isfinite(base['timestamps'][frame_index]):
            continue
        if not base['label_valid'][frame_index]:
            without_mesh += 1
            continue
        rows = base['attributes'][base['offsets'][frame_index]:base['offsets'][frame_index + 1]]
        nonzero = (rows != 0.0).any(axis=1)
        valid_rows = np.asarray(rows[nonzero], dtype=np.float64)
        _, _, in_grid = point_rd_bins(valid_rows[:, :3], valid_rows[:, 3], origin)
        in_rows = valid_rows[in_grid]
        has_fast = bool(len(in_rows) and (np.abs(in_rows[:, 3]) >= fast_mps).any())

        # When arm_gate is disabled and a frame has no fast points, skip LBS mesh evaluation
        # while still recording exact frame and RD occupancy totals.
        if not gate_enabled and not has_fast:
            gt = backproject_gt_rd(rows, origin)
            gt_counts = gt['counts'].astype(np.int64)
            accumulators['all'].update(dict(
                raw_valid_points=gt['raw_valid_points'],
                placeholder_rows=gt['placeholder_zero_rows'],
                out_of_bounds_points=gt['out_of_bounds_points'],
                in_grid_points=int(len(in_rows)),
                occupied_rd_cells=int(len(gt_counts)),
                multi_point_rd_cells=int((gt_counts > 1).sum()),
                max_points_per_rd_cell=int(gt_counts.max()) if len(gt_counts) else 0,
                fast_points=0, near15_fast_points=0, mid_fast_points=0,
                far_fast_points=0, clustered_far_points=0, isolated_far_points=0,
                far=None,
            ))
            continue

        try:
            current = encoder.world_mesh(
                frames[frame_index],
                projected_geometry=None if projected is None else projected[frame_index],
            )
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, IndexError):
            without_mesh += 1
            continue

        flagged = False
        if gate_enabled and len(in_rows):
            flags, _ = arm_consistency_flags(
                torch.as_tensor(in_rows[:, :3], dtype=torch.float32).reshape(1, -1, 3),
                torch.ones(1, len(in_rows), dtype=torch.bool),
                torch.as_tensor(np.asarray(current['joints'], dtype=np.float32)).reshape(1, -1, 3),
            )
            flagged = bool(flags.any())
        if flagged and state['exclude_arm_gate']:
            gate_skipped += 1
            continue

        target_key = ('flagged' if flagged else 'clean') if state['arm_gate_split'] else 'all'
        accumulator = accumulators[target_key]
        frame_result = analyze_frame_offbody_rd(
            rows,
            current['vertices'],
            current['joints'],
            origin,
            fast_mps=state['fast_mps'],
            offbody_m=state['offbody_m'],
            near_m=state['near_m'],
            loose_near_m=accumulator.loose_near_m,
            near_arm_m=state['near_arm_m'],
            lateral_min_m=state['lateral_min_m'],
            broadband_min_vbins=state['broadband_min_vbins'],
            closer_margin_m=state['closer_margin_m'],
        )
        accumulator.update(frame_result)

    summary = dict(
        frames={key: value.frames for key, value in accumulators.items()},
        fast_points={key: value.fast_points for key, value in accumulators.items()},
        far_fast_points={key: value.far_fast_points for key, value in accumulators.items()},
        clustered_far_points={key: value.clustered_far_points for key, value in accumulators.items()},
        frames_without_mesh=without_mesh,
        arm_gate_frames=gate_skipped,
    )
    return name, accumulators, summary


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True,
                        help='Existing training cache directory holding attributes/offsets/centers')
    parser.add_argument('--data-root', type=Path, default=None,
                        help='Read-only compact dataset root (default: training cache source_root)')
    parser.add_argument('--smpl-model', type=Path, required=True, help='Path to SMPL_NEUTRAL.pkl')
    parser.add_argument('--origins', type=Path, default=None,
                        help='Radar1 origin table (default: <data-root>/radar1_height_lookup.csv)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--sequence', action='append', help='Optional sequence key(s) for focused runs')
    parser.add_argument('--max-frames-per-sequence', type=int, default=0,
                        help='Uniformly sampled accepted centers per sequence; 0 uses every center')
    parser.add_argument('--fast-mps', type=float, default=DEFAULT_FAST_MPS)
    parser.add_argument('--offbody-m', type=float, default=DEFAULT_OFFBODY_M)
    parser.add_argument('--near-m', type=float, default=DEFAULT_NEAR_M)
    parser.add_argument('--loose-near-m', type=float, default=None,
                        help='Loose near-body threshold in meters (default: min(0.25, offbody_m))')
    parser.add_argument('--near-arm-m', type=float, default=DEFAULT_NEAR_ARM_M)
    parser.add_argument('--lateral-min-m', type=float, default=DEFAULT_LATERAL_MIN_M)
    parser.add_argument('--broadband-min-vbins', type=int, default=DEFAULT_BROADBAND_MIN_VBINS)
    parser.add_argument('--closer-margin-m', type=float, default=DEFAULT_CLOSER_MARGIN_M)
    parser.add_argument('--exclude-arm-gate', action='store_true',
                        help='Drop frames flagged by the SMPL arm consistency gate')
    parser.add_argument('--arm-gate-split', action='store_true',
                        help='Report frames flagged by the SMPL arm consistency gate separately')
    parser.add_argument('--workers', type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args(argv)
    if args.max_frames_per_sequence < 0 or args.workers < 1:
        parser.error('--max-frames-per-sequence must be nonnegative and --workers at least 1')
    if args.exclude_arm_gate and args.arm_gate_split:
        parser.error('--exclude-arm-gate and --arm-gate-split cannot be used together')
    try:
        OffbodyRDAccumulator(
            fast_mps=args.fast_mps, offbody_m=args.offbody_m, near_m=args.near_m,
            loose_near_m=args.loose_near_m, near_arm_m=args.near_arm_m,
            lateral_min_m=args.lateral_min_m, broadband_min_vbins=args.broadband_min_vbins,
            closer_margin_m=args.closer_margin_m,
        )
    except ValueError as error:
        parser.error(str(error))
    return args


def _summary_line(summary: dict) -> dict:
    all_far = summary['subsets']['all_far']
    clustered = summary['subsets']['clustered_far']
    return dict(
        frames=summary['frames'],
        fast_points=summary['fast_points'],
        far_fast_points=summary['far_fast_points'],
        far_fraction_of_fast=summary['far_fraction_of_fast'],
        clustered_fraction_of_far=summary['clustered_fraction_of_far'],
        multi_point_rd_cell_fraction=summary['multi_point_rd_cell_fraction'],
        all_far_taxonomy={k: v['fraction'] for k, v in all_far['taxonomy'].items()},
        all_far_near15_r1_v1=all_far['rd_coincidence']['near15_fast_same_sign']['r1_v1'],
        all_far_near15_r2_v2=all_far['rd_coincidence']['near15_fast_same_sign']['r2_v2'],
        all_far_near25_r2_v2=all_far['rd_coincidence']['near25_fast_same_sign']['r2_v2'],
        all_far_near_arm_r2_v2=all_far['rd_coincidence']['near_arm_fast_same_sign']['r2_v2'],
        all_far_rd_comp_has_near15=all_far['rd_component']['has_near15_fraction'],
        all_far_tangential_ge_0_9=all_far['geometry']['tangential_ratio_ge_0_9'],
        all_far_closer_than_arm_min=all_far['geometry']['closer_than_arm_min_fraction'],
        clustered_far_taxonomy={k: v['fraction'] for k, v in clustered['taxonomy'].items()},
    )


def main(argv=None):
    args = _arguments(argv)
    cache_root = args.cache.resolve()
    cache_index = json.loads((cache_root / 'index.json').read_text(encoding='utf-8'))
    raw_data_root = args.data_root if args.data_root is not None else cache_index.get('source_root')
    if not raw_data_root:
        raise ValueError('Supply --data-root for a training cache without source_root')
    data_root = Path(raw_data_root).resolve()
    smpl_model = args.smpl_model.resolve()
    output = args.output.resolve()
    origins_path = (args.origins if args.origins is not None
                    else data_root / 'radar1_height_lookup.csv').resolve()
    _outside_source(data_root, output)
    _outside_source(cache_root, output)
    if not smpl_model.is_file():
        raise FileNotFoundError(f'SMPL model not found: {smpl_model}')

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
        raise ValueError('No sequences selected for off-body RD attribution analysis')
    origins = load_radar1_origins(origins_path, selected_sequences)

    encoder = SMPLGeometry(smpl_model, surface_points=1, surface_velocity=False)
    expected_asset = cache_index.get('geometry', {}).get('asset_sha256')
    if expected_asset and encoder.metadata['asset_sha256'] != expected_asset:
        raise ValueError('SMPL model SHA256 does not match the training cache geometry asset')

    for env_key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[env_key] = '1'
    worker_state = dict(
        cache_root=cache_root, cache_index=cache_index, data_root=data_root,
        smpl_model=smpl_model, origins=origins, max_frames=args.max_frames_per_sequence,
        fast_mps=args.fast_mps, offbody_m=args.offbody_m, near_m=args.near_m,
        loose_near_m=args.loose_near_m, near_arm_m=args.near_arm_m,
        lateral_min_m=args.lateral_min_m, broadband_min_vbins=args.broadband_min_vbins,
        closer_margin_m=args.closer_margin_m,
        exclude_arm_gate=bool(args.exclude_arm_gate), arm_gate_split=bool(args.arm_gate_split),
    )

    results = {}
    worker_count = min(args.workers, len(selected_sequences))
    print(f'Off-body RD attribution: {len(selected_sequences)} sequence(s), {worker_count} worker(s)',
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
                for future in tqdm(as_completed(futures), total=len(futures),
                                   desc='Analyzing sequences', unit='seq', dynamic_ncols=True):
                    name, accumulators, summary = future.result()
                    results[name] = (accumulators, summary)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise

    keys = ('flagged', 'clean') if args.arm_gate_split else ('all',)
    template = _new_accumulator(worker_state)
    report = template.metadata() | dict(
        training_cache=str(cache_root),
        training_cache_fingerprint=fingerprint,
        smpl_asset_sha256=encoder.metadata['asset_sha256'],
        origins_file=str(origins_path),
        arm_gate=dict(
            enabled=bool(args.arm_gate_split or args.exclude_arm_gate),
            split=bool(args.arm_gate_split),
            exclude=bool(args.exclude_arm_gate),
            thresholds=ARM_GATE,
        ),
        frame_selection=(
            'Unique accepted centers with valid radar, finite timestamp and valid SMPL mesh '
            '(uniformly subsampled per sequence when --max-frames-per-sequence > 0); '
            'does not require temporal neighbours'
        ),
        splits={},
    )
    for split, names in selected_by_split.items():
        groups = {key: _new_accumulator(worker_state) for key in keys}
        actions: dict[str, OffbodyRDAccumulator] = {}
        for name in names:
            accumulators, _ = results[name]
            merged = _new_accumulator(worker_state)
            for key in keys:
                groups[key].merge(accumulators[key])
                merged.merge(accumulators[key])
            action = _action_name(name)
            actions.setdefault(action, _new_accumulator(worker_state)).merge(merged)
        pooled = _new_accumulator(worker_state)
        for key in keys:
            pooled.merge(groups[key])
        pooled.frames_without_mesh = sum(results[name][1]['frames_without_mesh'] for name in names)
        pooled.arm_gate_frames = sum(results[name][1]['arm_gate_frames'] for name in names)
        entry = pooled.report() | dict(
            sequences=len(names),
            per_sequence={name: results[name][1] for name in names},
            by_action={action: value.report(compact=True) for action, value in sorted(actions.items())},
        )
        if args.arm_gate_split:
            entry['by_arm_gate'] = {key: value.report() for key, value in groups.items()}
        report['splits'][split] = entry

    _json_write(output, report)

    for split, summary in report['splits'].items():
        print(json.dumps(dict(split=split, pooled=_summary_line(summary)), indent=2), flush=True)
        for key, group in summary.get('by_arm_gate', {}).items():
            print(json.dumps(dict(split=split, arm_gate=key, **_summary_line(group)), indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
