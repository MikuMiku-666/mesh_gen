"""Fit full-sequence SMPL motions to packed MM-Fi LiDAR and keypoint sequences."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from .fit_mmfi_livehps import load_livehps
from .geometry import _digest_file, _load_asset
from .mmfi_smpl_optimizer import (
    FPS,
    SHAPE_ACTIONS,
    crop_lidar_floor_aware,
    estimate_subject_shape,
    fit_sequence_smpl_v2,
    initialize_sequence_frames,
    keypoints_to_lidar_axes,
)
from .pack_mmfi_lidar import LIDAR_FILE, LIDAR_PROTOCOL, read_sequence
from .prepare import _outside_source
from .prepare_mmfi import FRAMES
from .train import resolve_device


FIT_PROTOCOL = 'mmfi_livehps_lidar_kp_smpl_v2'


def _atomic_json_write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
        encoding='utf-8',
    )
    temporary.replace(path)


def partition_sequences_by_subject(sequences, num_shards: int, shard_index: int):
    """Deterministically assign whole subjects (all 27 actions each) to one shard."""
    if num_shards < 1 or not (0 <= shard_index < num_shards):
        raise ValueError(f'Invalid shard specification: {shard_index}/{num_shards}')
    by_subject = defaultdict(list)
    for name in sorted(set(sequences)):
        subject_key = name.rsplit('/', 1)[0]
        by_subject[subject_key].append(name)
    subjects = sorted(by_subject)
    return [(subj, by_subject[subj]) for idx, subj in enumerate(subjects) if idx % num_shards == shard_index]


def _resolve_subject_filter(subject_args, available):
    available_subjects = sorted({name.rsplit('/', 1)[0] for name in available})
    by_short = {subj.split('/', 1)[1]: subj for subj in available_subjects}
    selected = set()
    for raw in subject_args:
        if raw in available_subjects:
            selected.add(raw)
        elif raw in by_short:
            selected.add(by_short[raw])
        else:
            raise ValueError(f'Unknown MM-Fi subject: {raw}')
    return [name for name in available if name.rsplit('/', 1)[0] in selected]


def _is_valid_fit(destination: Path, name: str, provenance: dict, expected_frame_ids: list[int]) -> bool:
    if not destination.is_file():
        return False
    previous = json.loads(destination.read_text(encoding='utf-8'))
    if (previous.get('sequence') != name or previous.get('provenance') != provenance
            or [frame['frame_index'] for frame in previous.get('frames', [])] != expected_frame_ids):
        raise ValueError(f'Incompatible or incomplete previous fit: {destination}')
    return True


def _select_shape_sequences(subject_sequences):
    by_action = {name.rsplit('/', 1)[1]: name for name in subject_sequences}
    chosen = [by_action[act] for act in SHAPE_ACTIONS if act in by_action]
    if not chosen:
        chosen = list(subject_sequences[:6])
    elif len(chosen) < min(6, len(subject_sequences)):
        for name in subject_sequences:
            if name not in chosen:
                chosen.append(name)
            if len(chosen) >= 6:
                break
    return chosen


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--smpl-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--livehps-repo', type=Path)
    parser.add_argument('--livehps-checkpoint', type=Path)
    parser.add_argument('--no-livehps', action='store_true')
    parser.add_argument('--sequence', action='append', help='MM-Fi sequence ID such as E01/S01/A01')
    parser.add_argument('--subject', action='append', help='MM-Fi subject ID such as S01 or E01/S01')
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--coarse-steps', type=int, default=120)
    parser.add_argument('--refine-steps', type=int, default=200)
    parser.add_argument('--polish-steps', type=int, default=80)
    parser.add_argument('--shape-steps', type=int, default=180)
    parser.add_argument('--nn-refresh', type=int, default=4)
    parser.add_argument('--min-lidar-points', type=int, default=20)
    parser.add_argument('--livehps-batch-size', type=int, default=8)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args(argv)

    if min(args.coarse_steps, args.refine_steps, args.polish_steps, args.shape_steps,
           args.nn_refresh, args.min_lidar_points, args.livehps_batch_size, args.num_shards) < 1:
        parser.error('Step counts, thresholds, batch size, and num-shards must be positive')
    if not (0 <= args.shard_index < args.num_shards):
        parser.error('--shard-index must be in [0, --num-shards)')
    if not args.no_livehps and (args.livehps_repo is None or args.livehps_checkpoint is None):
        parser.error('Provide --livehps-repo and --livehps-checkpoint, or pass --no-livehps')

    _outside_source(args.root, args.output)
    source = args.root / LIDAR_FILE
    with h5py.File(source, 'r') as pack:
        if (pack.attrs.get('protocol') != LIDAR_PROTOCOL or pack.attrs.get('frames_per_sequence') != FRAMES
                or pack.attrs.get('sequence_count') != 1080):
            raise ValueError(f'{source}: incomplete MM-Fi LiDAR archive')
        available = sorted(
            f'{scene}/{subject}/{action}'
            for scene, subjects in pack.items()
            for subject, actions in subjects.items()
            for action in actions
        )
        if len(available) != 1080:
            raise ValueError(f'{source}: expected 1080 sequences, found {len(available)}')
        lidar_sha = str(pack.attrs['point_record_sha256'])

    if args.sequence and args.subject:
        parser.error('Specify either --sequence or --subject, not both')
    if args.sequence:
        requested = sorted(set(args.sequence))
        unknown = sorted(set(requested) - set(available))
        if unknown:
            parser.error(f'Unknown MM-Fi sequences: {unknown}')
    elif args.subject:
        try:
            requested = _resolve_subject_filter(args.subject, available)
        except ValueError as error:
            parser.error(str(error))
    else:
        requested = available

    livehps_sha = None if args.no_livehps else _digest_file(args.livehps_checkpoint)
    provenance = dict(
        protocol=FIT_PROTOCOL,
        lidar_path=str(source.resolve()),
        lidar_point_record_sha256=lidar_sha,
        smpl_asset_sha256=_digest_file(args.smpl_model),
        initialization='analytic' if args.no_livehps else 'livehps',
        livehps_checkpoint_sha256=livehps_sha,
        coarse_steps=args.coarse_steps,
        refine_steps=args.refine_steps,
        polish_steps=args.polish_steps,
        shape_steps=args.shape_steps,
        nn_refresh=args.nn_refresh,
        min_lidar_points=args.min_lidar_points,
        fps=FPS,
        frames_per_sequence=FRAMES,
        shape_policy='subject_shared_multi_action_v2',
    )

    manifest = args.output / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != provenance:
            raise ValueError(f'Fitting configuration differs from {manifest}')
    else:
        _atomic_json_write(manifest, provenance)

    shard_groups = partition_sequences_by_subject(requested, args.num_shards, args.shard_index)
    total_sequences = sum(len(seqs) for _, seqs in shard_groups)
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    asset = _load_asset(args.smpl_model)
    livehps_model = None if args.no_livehps else load_livehps(args.livehps_repo, args.livehps_checkpoint, device)

    frame_ids = np.arange(1, FRAMES + 1)
    expected_ids = frame_ids.tolist()
    failures = {}
    done_count = 0
    print(
        f'MM-Fi SMPL fit v2: shard {args.shard_index}/{args.num_shards}, '
        f'{len(shard_groups)} subjects, {total_sequences} sequences on {device} '
        f'(init={provenance["initialization"]})',
        flush=True,
    )

    for subj_idx, (subject_key, seq_list) in enumerate(shard_groups, 1):
        pending = []
        for name in seq_list:
            dest = args.output / name / 'smpl/smpl.json'
            if _is_valid_fit(dest, name, provenance, expected_ids):
                done_count += 1
            else:
                pending.append(name)
        if not pending:
            print(f'[{subj_idx}/{len(shard_groups)}] {subject_key}: all {len(seq_list)} sequences already complete', flush=True)
            continue

        shape_cache = args.output / 'subjects' / f'{subject_key.replace("/", "_")}_shape.json'
        cached_inputs = {}

        if shape_cache.is_file():
            shape_doc = json.loads(shape_cache.read_text(encoding='utf-8'))
            if shape_doc.get('provenance') != provenance or shape_doc.get('subject') != subject_key:
                raise ValueError(f'Incompatible subject shape cache: {shape_cache}')
            subject_betas = shape_doc['betas']
            shape_diag = shape_doc['diagnostics']
        else:
            t_shape = time.time()
            shape_seqs = _select_shape_sequences(seq_list)
            samples = []
            for seq_name in shape_seqs:
                clouds, raw_kps = read_sequence(source, seq_name)
                labels = keypoints_to_lidar_axes(raw_kps)
                cropped = crop_lidar_floor_aware(clouds, labels, seq_name, min_lidar_points=args.min_lidar_points)
                init_frames, init_src = initialize_sequence_frames(
                    asset, labels, cropped, seq_name, device,
                    livehps_model=livehps_model, livehps_batch_size=args.livehps_batch_size,
                )
                cached_inputs[seq_name] = (labels, cropped, init_frames, init_src)
                samples.append((seq_name, labels, cropped, init_frames))
            subject_betas, shape_diag = estimate_subject_shape(
                asset, samples, device,
                steps=args.shape_steps,
                min_lidar_points=args.min_lidar_points,
                nn_refresh=args.nn_refresh,
            )
            _atomic_json_write(shape_cache, dict(
                subject=subject_key,
                provenance=provenance,
                betas=subject_betas,
                diagnostics=shape_diag,
            ))
            print(
                f'[{subj_idx}/{len(shard_groups)}] {subject_key}: estimated subject shape from '
                f'{len(samples)} actions ({shape_diag["frames_used"]} frames), '
                f'betas_norm={shape_diag["betas_norm"]:.2f} in {time.time() - t_shape:.1f}s',
                flush=True,
            )

        for name in pending:
            done_count += 1
            dest = args.output / name / 'smpl/smpl.json'
            t0 = time.time()
            try:
                if name in cached_inputs:
                    labels, cropped, init_frames, init_src = cached_inputs.pop(name)
                else:
                    clouds, raw_kps = read_sequence(source, name)
                    labels = keypoints_to_lidar_axes(raw_kps)
                    cropped = crop_lidar_floor_aware(clouds, labels, name, min_lidar_points=args.min_lidar_points)
                    init_frames, init_src = initialize_sequence_frames(
                        asset, labels, cropped, name, device,
                        livehps_model=livehps_model, livehps_batch_size=args.livehps_batch_size,
                    )

                fitted, fit_diag = fit_sequence_smpl_v2(
                    asset, frame_ids, labels, cropped, name, device,
                    initial_frames=init_frames,
                    fixed_shape=subject_betas,
                    coarse_steps=args.coarse_steps,
                    refine_steps=args.refine_steps,
                    polish_steps=args.polish_steps,
                    nn_refresh=args.nn_refresh,
                    min_lidar_points=args.min_lidar_points,
                )
                fit_diag['init_source'] = init_src
                _atomic_json_write(dest, dict(
                    sequence=name,
                    provenance=provenance,
                    frames=fitted,
                    subject_shape_diagnostics=shape_diag,
                    diagnostics=fit_diag,
                ))
                elapsed = time.time() - t0
                lidar_med = fit_diag['lidar_to_vertex_median_m']
                lidar_str = f'{lidar_med:.4f} m' if lidar_med is not None else 'n/a'
                print(
                    f'Completed {done_count}/{total_sequences} {name} ({elapsed:.1f}s): '
                    f'j_mae={fit_diag["aligned_joint_mean_m"]:.4f} m, '
                    f'lidar_med={lidar_str}, '
                    f'foot_h={fit_diag["mean_foot_above_floor_m"]:+.3f} m, '
                    f'v_spd={fit_diag["mean_vertex_speed_mps"]:.3f} m/s, '
                    f'kp_dz={fit_diag["kp_trans_m"][2]:+.3f} m',
                    flush=True,
                )
            except ValueError as error:
                failures[name] = str(error)
                print(f'Failed {name}: {error}', flush=True)

    if failures:
        raise SystemExit(f'Failed to fit {len(failures)} of {total_sequences} sequences: {list(failures)[:5]}')


if __name__ == '__main__':
    main()
