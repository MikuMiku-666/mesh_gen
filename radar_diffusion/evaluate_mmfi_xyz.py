"""Score XYZ predictions against the MM-Fi radar target in mmWaveFlow's released loader."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re

import numpy as np
import torch
from scipy.spatial.distance import cdist

from .count_tiers import frame_seed
from .evaluate_v5 import summarize
from .metrics import evaluate_cloud_pair, reference_distribution_standard
from .mmwaveflow_evaluation import Fixed512Comparison, sample_512
from .prepare import _json_write, _outside_source
from .train import resolve_device


PROTOCOL = 'mmfi_xyz_mmwaveflow_public_loader_v1'
SWEEP_ORDER = (0, -1, 1, -2, 2)
BASELINES = {
    'mmWaveFlow': (2.69, 8.49), 'Tiger': (2.90, 11.12), 'mmPoint': (3.27, 12.73),
    'RadarDiff': (3.52, 12.79), 'RadarHD': (4.57, 16.46), 'LiDiff': (9.12, 33.94),
}
SPATIAL_KEYS = (
    'chamfer_m', 'f1_5cm', 'f1_10cm', 'f1_20cm', 'centroid_l2_m',
    'voxel_mass_tv_5cm', 'voxel_mass_tv_10cm', 'voxel_mass_tv_20cm',
    'reference_points', 'generated_points', 'point_count_absolute_error',
    'cd_l2_m2', 'emd_m2',
)


def read_mmwave(path):
    if path.stat().st_size % (5 * np.dtype('<f8').itemsize):
        raise ValueError(f'{path}: expected rows of five float64 values')
    points = np.fromfile(path, dtype='<f8').reshape(-1, 5)[:, :3].astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError(f'Nonfinite radar coordinates in {path}')
    return points


def radar_target(sweeps, joints):
    combined = np.concatenate(sweeps)
    points = combined[(combined[:, 2] > -1.2) & (combined[:, 2] < 1.5)]
    if len(points):
        near_joints = cdist(points[:, :2], joints[:, :2]).min(axis=1) < .8
        if near_joints.sum() > len(points) / 2:
            points = points[near_joints]
        near_center = np.linalg.norm(points - points.mean(axis=0), axis=1) < 1.2
        points = points[near_center]
    return points


def published_radar_512(points):
    # MM-Fi uses ordered truncation and evenly spaced remainder indices. The
    # mmBody evaluation helper uses random residuals and is used only for predictions.
    points = points[:512]
    repeats, remainder = divmod(512, len(points))
    indices = np.linspace(0, len(points) - 1, remainder).astype(np.int64)
    return np.concatenate((np.tile(points, (repeats, 1)), points[indices]))


def sweep_indices(center, length):
    return [center + offset for offset in SWEEP_ORDER if 0 <= center + offset < length]


def sequence_frames(sequence, packed=None, name=None, *, single_frame=False, labels=None):
    if packed is None:
        sweeps = [read_mmwave(sequence / 'mmwave' / f'frame{i:03d}.bin') for i in range(1, 298)]
    else:
        sweeps = [frame[:, :3].astype(np.float32) for frame in packed.sequence(name)]
        if any(not np.isfinite(frame).all() for frame in sweeps):
            raise ValueError(f'{sequence}: nonfinite packed radar coordinates')
    if single_frame:
        yield from enumerate(sweeps, start=1)
        return
    if labels is None:
        labels = np.load(sequence / 'ground_truth.npy', allow_pickle=False)
    if labels.shape != (297, 17, 3) or not np.isfinite(labels).all():
        raise ValueError(f'{sequence}: expected 297 finite 17-joint frames')
    # Released MM-Fi preparation maps the keypoints into the point-cloud axes.
    joints = labels[..., [2, 0, 1]].astype(np.float32) * np.array([1, -1, -1], np.float32)
    for i, pose in enumerate(joints):
        neighborhood = [sweeps[index] for index in sweep_indices(i, len(sweeps))]
        yield i + 1, radar_target(neighborhood, pose)


def read_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        points = np.asarray(archive['generated_points'], dtype=np.float32)
        offsets = archive['generated_offsets']
        ids = archive['frame_indices']
    if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
            or ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(set(ids)) != len(ids)
            or ((ids < 1) | (ids > 297)).any() or offsets.shape != (len(ids) + 1,)
            or offsets.dtype.kind not in 'iu' or offsets[0] != 0 or offsets[-1] != len(points)
            or (offsets[1:] < offsets[:-1]).any()):
        raise ValueError(f'{path}: expected ragged XYZ predictions with unique 1-based MM-Fi frame IDs')
    return {int(i): points[a:b] for i, a, b in zip(ids, offsets[:-1], offsets[1:], strict=True)}


def evaluate(args, *, prediction_sweeps=False):
    packed_path = args.root / 'mmwave.h5'
    if packed_path.is_file():
        from .prepare_mmfi import PackedRadar

        with PackedRadar(packed_path) as packed:
            return _evaluate(args, packed, prediction_sweeps=prediction_sweeps)
    return _evaluate(args, None, prediction_sweeps=prediction_sweeps)


def _evaluate(args, packed, *, prediction_sweeps):
    _outside_source(args.root, args.output)
    sequences = sorted(path for path in args.root.glob('E04/S*/A*')
                       if path.is_dir() and re.fullmatch(r'S(?:3[1-9]|40)/A(?:0[1-9]|1[0-9]|2[0-7])',
                                                         path.relative_to(args.root / 'E04').as_posix()))
    if not sequences:
        raise ValueError('No E04/S31-S40/A01-A27 sequences found under --root')
    available = {path.relative_to(args.root).as_posix(): path for path in sequences}
    if args.sequence and not set(args.sequence) <= available.keys():
        raise ValueError(f'Unknown E04 sequences: {sorted(set(args.sequence) - available.keys())}')
    if args.sequence:
        available = {name: path for name, path in available.items() if name in args.sequence}

    comparisons = None
    if args.predictions is not None:
        _outside_source(args.predictions, args.output)
        if not args.single_frame:
            comparisons = Fixed512Comparison(resolve_device(args.device), seed=args.seed,
                                             require_emd=args.require_emd, emd_repo=args.emd_repo)
    ids, rows = [], []
    reference_hash = hashlib.sha256()
    for name, sequence in available.items():
        if args.predictions is not None:
            path = args.predictions / name / 'predictions.npz'
            predictions = read_predictions(path) if path.is_file() or not args.allow_missing else {}
        references = sequence_frames(sequence, packed, name, single_frame=args.single_frame)
        if prediction_sweeps:
            references = list(references)
        for frame, reference in references:
            if not args.single_frame and len(reference) <= 50:
                continue
            identity = f'{name}/frame{frame:03d}'
            ids.append(identity)
            reference_hash.update(f'{identity}:{len(reference)}\n'.encode())
            reference_hash.update(reference.astype('<f4', copy=False).tobytes())
            if args.predictions is None:
                continue
            prediction_ids = ([index + 1 for index in sweep_indices(frame - 1, len(references))]
                              if prediction_sweeps else [frame])
            missing = [index for index in prediction_ids if index not in predictions]
            if missing:
                if not args.allow_missing:
                    raise ValueError(f'Missing predictions for source frames {missing} at {identity}; '
                                     'supply the full cohort or use --allow-missing')
                continue
            predicted = (np.concatenate([predictions[index] for index in prediction_ids])
                         if prediction_sweeps else predictions[frame])
            score = {}
            if comparisons is not None and len(predicted):
                padded = published_radar_512(reference)
                prediction_512 = sample_512(predicted, frame_seed(args.seed, name, frame))
                score = comparisons.score_centered(padded - padded.mean(0), prediction_512 - prediction_512.mean(0))
            spatial = evaluate_cloud_pair(predicted, reference, (0., 0., 0.), (1., 0., 0.))
            rows.append(dict({key: spatial[key] for key in SPATIAL_KEYS if key in spatial}, **score,
                             reference_points=len(reference), generated_points=len(predicted),
                             point_count_absolute_error=abs(len(reference) - len(predicted)),
                             condition_id=identity, sequence=name))
        print(f'{name}: {len(ids)} eligible, {len(rows)} predicted (cumulative)', flush=True)

    if not ids:
        raise ValueError('No frames survived the public loader cohort criteria')
    if args.predictions is not None and not rows:
        raise ValueError('No eligible MM-Fi frame has a prediction')
    metric_keys = SPATIAL_KEYS[:-2] if args.single_frame else SPATIAL_KEYS
    summary = summarize(rows, metric_keys=metric_keys) if rows else None
    table_scale = None
    if comparisons is not None:
        table_scale = {}
        for table_key, raw_key in (('cd', 'cd_l2_m2'), ('emd', 'emd_m2')):
            value = summary['overall'][raw_key]['mean']
            table_scale[table_key] = None if value is None else 100 * value
    return dict(protocol=PROTOCOL, split='E04', sequences=list(available),
                reference_mode='unfiltered_same_frame' if args.single_frame else 'mmwaveflow_loader',
                prediction_mode='concatenated_sweeps' if prediction_sweeps else 'one_cloud_per_anchor',
                complete_e04_sequence_roster=len(available) == 270,
                sweep_order=[0] if args.single_frame else list(SWEEP_ORDER), eligible_frames=len(ids),
                cohort_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
                reference_sha256=reference_hash.hexdigest(),
                radar_storage='packed_hdf5' if packed is not None else 'per_frame_bin',
                cohort=ids, scored_frames=len(rows), missing_predictions=len(ids) - len(rows) if args.predictions else None,
                root=str(args.root.resolve()), prediction_root=str(args.predictions.resolve()) if args.predictions else None,
                comparison=None if args.single_frame else dict(published_table='CVPR 2026 Table 1, D2M MM-Fi',
                    published_cd_emd=dict(BASELINES), published_units='cm as labeled by paper',
                    implementation_units='m^2 for released squared CD and PyTorchEMD cost / 512',
                    table_scale_factor=100, prediction_cd_emd_table_scale=table_scale,
                    scale_reference='https://github.com/suchang-99/mmWaveFlow/issues/1',
                    publication_protocol_fully_matched=False,
                    reference_padding='numeric frame ordering; first 512 points or repetition with evenly spaced remainder',
                    prediction_padding='native 512 or deterministic uniform downsampling / repetition',
                    shape_centering='each 512-point cloud centered separately for released-code metric',
                    native_coordinates='MM-Fi point-cloud axes in meters with no alignment',
                    aggregation='matched frame mean and sequence macro mean', seed=args.seed,
                    emd_backend=comparisons.emd_source if comparisons else None,
                    emd_unavailable_reason=comparisons.emd_error if comparisons and comparisons.emd is None else None),
                reference_distribution_standard=reference_distribution_standard(),
                summary=summary, frames=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='Unpacked official MM-Fi root containing E04')
    parser.add_argument('--output', required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--cohort-only', action='store_true', help='Audit the eligible radar frames without inference')
    source.add_argument('--predictions', type=Path, help='Root with E04/Sxx/Axx/predictions.npz in MM-Fi axes')
    parser.add_argument('--sequence', action='append', help='Restrict to a sequence such as E04/S31/A01; repeatable')
    parser.add_argument('--allow-missing', action='store_true', help='Record explicit prediction coverage for a pilot or a context-limited model')
    parser.add_argument('--single-frame', action='store_true', help='Compare each prediction to the unfiltered radar frame at the same timestamp')
    parser.add_argument('--prediction-sweeps', action='store_true',
                        help='Concatenate single-sweep predictions around each mmWaveFlow evaluation anchor')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--seed', type=int, default=20261201)
    parser.add_argument('--emd-repo', type=Path)
    parser.add_argument('--require-emd', action='store_true')
    args = parser.parse_args(argv)
    if args.cohort_only and (args.require_emd or args.emd_repo or args.allow_missing):
        parser.error('Prediction and EMD options require --predictions')
    if args.single_frame and (args.require_emd or args.emd_repo):
        parser.error('EMD options require the multi-frame mmWaveFlow reference')
    if args.prediction_sweeps and (args.single_frame or args.predictions is None):
        parser.error('--prediction-sweeps requires predictions and the multi-frame mmWaveFlow reference')
    _json_write(args.output, evaluate(args, prediction_sweeps=args.prediction_sweeps))
    print(f'MM-Fi report saved to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
