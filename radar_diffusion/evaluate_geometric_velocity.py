"""Compare finite-radius and unrestricted SMPL velocity on identical real XYZ."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .data import RadarFrameDataset
from .evaluation_protocol import stratified_indices
from .geometric_velocity import surface_radial_velocity


GROUPS = ('all', 'le_15cm', 'gt_15_le_30cm', 'gt_30cm')


def distance_groups(distance):
    return dict(all=np.ones(len(distance), bool), le_15cm=distance <= .15,
                gt_15_le_30cm=(distance > .15) & (distance <= .30), gt_30cm=distance > .30)


def new_totals():
    return dict(points=0, assigned_points=0, absolute_error_sum=0., moving_points=0, sign_hits=0)


def accumulate(totals, target, prediction, valid, moving_threshold):
    totals['points'] += len(target)
    totals['assigned_points'] += int(valid.sum())
    totals['absolute_error_sum'] += float(np.abs(target[valid] - prediction[valid]).sum())
    moving = valid & (np.abs(target) > moving_threshold)
    totals['moving_points'] += int(moving.sum())
    totals['sign_hits'] += int((np.sign(target[moving]) == np.sign(prediction[moving])).sum())


def finish(totals):
    return dict(**totals,
        coverage=totals['assigned_points']/totals['points'] if totals['points'] else None,
        mae=totals['absolute_error_sum']/totals['assigned_points'] if totals['assigned_points'] else None,
        moving_sign_accuracy=totals['sign_hits']/totals['moving_points'] if totals['moving_points'] else None)


def evaluate(dataset, indices, *, positive_direction, csv_units_per_mps, show_progress=True):
    overall = {method: {g: new_totals() for g in GROUPS} for method in ('radius_15cm', 'unrestricted')}
    per_sequence = defaultdict(lambda: {m: {g: new_totals() for g in GROUPS} for m in overall})
    empty, conditions = 0, []
    for i in tqdm(indices, desc='Geometric V baseline', unit='frame', disable=not show_progress):
        item = dataset[i]
        if 'surface_features' not in item:
            raise ValueError('Requires the 22D surface-velocity cache')
        predicted = surface_radial_velocity(item['points'].numpy(), item['surface_features'].numpy(),
            dataset.index['normalization']['xyz_scale'], positive_direction=positive_direction,
            csv_units_per_mps=csv_units_per_mps)
        target = item['velocity'].numpy()
        conditions.append([item['sequence'], item['frame_index']])
        empty += int(len(target) == 0)
        for group, selected in distance_groups(predicted['nearest_distance_m']).items():
            for method in overall:
                valid = predicted['valid'].copy()
                if method == 'radius_15cm':
                    valid &= predicted['nearest_distance_m'] <= .15
                for totals in (overall[method][group], per_sequence[item['sequence']][method][group]):
                    accumulate(totals, target[selected], predicted['velocity'][selected], valid[selected],
                               .2 * csv_units_per_mps)
    sequences = {s: {m: {g: finish(t) for g, t in groups.items()} for m, groups in methods.items()}
                 for s, methods in per_sequence.items()}
    macro = {}
    for method in overall:
        macro[method] = {}
        for group in GROUPS:
            macro[method][group] = {}
            for metric in ('coverage', 'mae', 'moving_sign_accuracy'):
                values = [s[method][group][metric] for s in sequences.values()
                          if s[method][group][metric] is not None]
                macro[method][group][metric] = dict(mean=float(np.mean(values)) if values else None,
                                                   sequences=len(values))
    return dict(frames=len(indices), empty_frames=empty, sequences=sequences, sequence_macro=macro,
        condition_cohort_sha256=hashlib.sha256(json.dumps(conditions).encode()).hexdigest(),
        point_weighted={m: {g: finish(t) for g, t in groups.items()} for m, groups in overall.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--max-examples', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261107)
    parser.add_argument('--velocity-positive', choices=('away', 'toward'), required=True)
    parser.add_argument('--csv-units-per-mps', type=float, default=1.)
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args(argv)
    if args.max_examples < 0 or not np.isfinite(args.csv_units_per_mps) or args.csv_units_per_mps <= 0:
        parser.error('Invalid cohort limit or unit conversion')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    dataset = RadarFrameDataset(args.cache, args.split, include_velocity=True)
    if (dataset.index.get('geometry') or {}).get('surface_dim') != 22:
        parser.error('Requires a 22D surface-velocity cache; no checkpoint or training is needed')
    indices = stratified_indices(dataset, args.max_examples, args.seed)
    if not indices:
        raise ValueError('No conditions in selected split')
    report = evaluate(dataset, indices, positive_direction=args.velocity_positive,
                      csv_units_per_mps=args.csv_units_per_mps, show_progress=not args.no_progress)
    report.update(version='nearest_surface_velocity_v1', arguments=vars(args), geometry=dataset.index['geometry'],
        cache_index_sha256=hashlib.sha256((Path(args.cache)/'index.json').read_bytes()).hexdigest(),
        alignment_status=dataset.index.get('alignment_status', 'unknown'),
        scope='Real XYZ paired with measured CSV V; deterministic geometric extrapolation; no generated XYZ',
        nll=None, nll_reason='Deterministic estimator has no predictive density',
        units='Original CSV V units; conversion applies to geometric predictions only',
        missing_policy='Unassigned predictions are excluded from MAE, reported through coverage; never zero-filled')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report['point_weighted'], indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
