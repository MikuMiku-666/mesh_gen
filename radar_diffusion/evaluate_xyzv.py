"""Fixed-condition, repeated autonomous XYZV generation versus measured radar."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data import RadarFrameDataset, collate_frames
from .evaluation_protocol import condition_seed, generation_summary, sample_condition, stratified_indices
from .geometric_velocity import surface_radial_velocity
from .metrics import summarize_metric_rows
from .splits import parse_sequence_name
from .train import load_model_checkpoint, make_generator, model_geometry_kwargs, resolve_device
from .velocity import file_digest, load_velocity_branch
from .xyzv_metrics import VELOCITY_EDGES_MPS, evaluate_xyzv_pair
from tools.visualize_generation import _validate_checkpoint_cache


def summarize(rows):
    ignored = {'condition_id', 'sequence', 'action', 'sample_id', 'method', 'input_xyz'}
    keys = [k for k in rows[0] if k not in ignored] if rows else []
    sequences = defaultdict(list)
    actions = defaultdict(list)
    for row in rows:
        sequences[row['sequence']].append(row)
        actions[row['action']].append(row)
    per_sequence = {s: summarize_metric_rows(v, keys) for s, v in sorted(sequences.items())}
    macro = {}
    for key in keys:
        values = [s[key]['mean'] for s in per_sequence.values() if s[key]['mean'] is not None]
        macro[key] = dict(mean=float(np.mean(values)) if values else None, sequences=len(values))
    return dict(condition_macro=summarize_metric_rows(rows, keys), sequence_macro=macro,
                by_sequence=per_sequence,
                by_action={a: summarize_metric_rows(v, keys) for a, v in sorted(actions.items())})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--xyz-checkpoint', required=True)
    parser.add_argument('--velocity-checkpoint', help='Omit to evaluate geometric baseline only')
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--max-examples', type=int, default=128)
    parser.add_argument('--samples-per-condition', type=int, default=4)
    parser.add_argument('--sample-steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261107)
    parser.add_argument('--cohort-seed', type=int, default=20261107)
    parser.add_argument('--velocity-positive', choices=('away', 'toward'), required=True)
    parser.add_argument('--csv-units-per-mps', type=float, default=1.)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--no-progress', action='store_true')
    args = parser.parse_args(argv)
    if (args.max_examples < 0 or args.samples_per_condition < 1 or args.sample_steps < 1
            or not np.isfinite(args.csv_units_per_mps) or args.csv_units_per_mps <= 0):
        parser.error('Invalid sampling limits or units')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    device = resolve_device(args.device)
    print(f'Loading XYZ generator on {device}', flush=True)
    model, checkpoint, norm = load_model_checkpoint(args.xyz_checkpoint, device)
    if getattr(model.config, 'surface_dim', None) != 22:
        parser.error('Requires 22D surface-velocity geometry')
    dataset = RadarFrameDataset(args.cache, args.split, include_velocity=True)
    scale, radar, direction, _ = _validate_checkpoint_cache(model, checkpoint, norm, dataset.index)
    indices = stratified_indices(dataset, args.max_examples, args.cohort_seed)
    if not indices:
        raise ValueError('No evaluation conditions')
    branch, velocity_payload = None, None
    if args.velocity_checkpoint:
        branch, velocity_payload = load_velocity_branch(args.velocity_checkpoint, args.xyz_checkpoint, device)
        if (branch.config.positive_direction != args.velocity_positive
                or branch.config.csv_units_per_mps != args.csv_units_per_mps):
            raise ValueError('Velocity convention must match the learned branch')
    rows, xyz_rows, reference_digests = [], [], {}
    with torch.no_grad():
        for index in tqdm(indices, desc='Autonomous XYZV', unit='condition', disable=args.no_progress):
            item = dataset[index]
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in collate_frames([item]).items()}
            geometry = model_geometry_kwargs(batch)
            encoded = model._prepare_condition(batch['features'], **geometry) if branch else None
            surface = item['surface_features'].numpy()
            center = item['center'].numpy().astype(float)
            anchors = surface[:, :3].astype(float)*scale+center
            real = item['points'].numpy().astype(float)*scale+center
            real_v = item['velocity'].numpy().astype(float)/args.csv_units_per_mps
            identity = f"{item['sequence']}:{item['frame_index']}"
            reference_digests[identity] = hashlib.sha256(
                real.astype('<f8').tobytes()+real_v.astype('<f8').tobytes()).hexdigest()
            try:
                action = parse_sequence_name(item['sequence'])['action']
            except ValueError:
                action = 'unknown'
            for repeat in range(args.samples_per_condition):
                generated, _, world, spatial = sample_condition(model, batch, 0, args.sample_steps,
                    args.seed, repeat, norm, radar, direction)
                xyz_rows.append(spatial)
                # Same generated XYZ is shared by all V methods. GT never enters model.sample.
                for input_xyz, points, coords in (
                        ('generated', generated, world),
                        ('real_xyz_diagnostic', batch['points'][0][batch['mask'][0]], real)):
                    geometric = surface_radial_velocity(points.cpu().numpy(), surface, scale,
                        positive_direction=args.velocity_positive, csv_units_per_mps=args.csv_units_per_mps)
                    velocities = {'geometric': geometric['velocity']/args.csv_units_per_mps}
                    if branch:
                        params = branch(points[None], encoded, geometry['surface_features'])
                        rng = make_generator(device, condition_seed(args.seed, identity+':V:'+input_xyz, repeat))
                        valid = torch.ones(points.shape[:1], dtype=torch.bool, device=device)[None]
                        velocities['learned'] = branch.sample(params, valid, rng)[0].cpu().numpy()/args.csv_units_per_mps
                    for method, velocity in velocities.items():
                        row = evaluate_xyzv_pair(coords, velocity, real, real_v, anchors, radar)
                        row.update(condition_id=identity, sequence=item['sequence'], action=action,
                                   sample_id=repeat, method=method, input_xyz=input_xyz)
                        rows.append(row)
    summaries = {f'{input_xyz}/{method}': summarize([r for r in rows
        if r['input_xyz'] == input_xyz and r['method'] == method])
        for input_xyz, method in sorted({(r['input_xyz'], r['method']) for r in rows})}
    provenance = dict(version='autonomous_xyzv_v1', arguments=vars(args),
        xyz_checkpoint_sha256=file_digest(args.xyz_checkpoint),
        velocity_checkpoint_sha256=file_digest(args.velocity_checkpoint) if branch else None,
        cache_index_sha256=file_digest(Path(args.cache)/'index.json'),
        velocity_edges_mps=VELOCITY_EDGES_MPS.tolist(), spatial_grid_cm=[5, 10, 20],
        xyz_training_partial=bool(checkpoint.get('partial', False)),
        velocity_training_partial=bool(velocity_payload.get('partial', False)) if velocity_payload else None,
        velocity_checkpoint_epoch=velocity_payload['epoch'] if velocity_payload else None,
        region_definition='nearest SMPL surface anchor within 15cm; final region is unmatched',
        alignment_status=checkpoint.get('alignment_status', 'unknown'))
    protocol = generation_summary(xyz_rows, args.sample_steps, args.seed, args.cohort_seed,
                                  args.split, radar, direction)
    report = dict(provenance=provenance, xyz_generation=protocol, xyzv=summaries, rows=rows,
        interpretation='Unpaired reference distribution discrepancies, not pointwise velocity accuracy. '
        'Real-XYZ rows isolate V modeling; generated rows test transfer to autonomous XYZ. '
        'Missing velocity is counted in coverage; conditional V metrics exclude it. '
        'One GT per condition is a random observation; no physical correspondence or V6 benefit is established.')
    # Output path/device/candidate weight names do not change the metric protocol.
    # Record weights separately; compare them only under the same XYZ parent.
    report['protocol_fingerprint'] = hashlib.sha256(json.dumps(
        dict(version=provenance['version'], velocity_edges_mps=provenance['velocity_edges_mps'],
             positive_direction=args.velocity_positive, csv_units_per_mps=args.csv_units_per_mps,
             xyz_protocol=protocol['protocol_fingerprint'], reference_xyzv=reference_digests,
             region_definition=provenance['region_definition']), sort_keys=True).encode()).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    headline = ('velocity_w1_mps', 'abs_velocity_w1_mps', 'sign_mass_tv', 'xyzv_mass_tv_10cm',
                'region_velocity_mass_tv', 'range_velocity_mass_tv_25cm', 'generated_velocity_coverage')
    print(json.dumps(dict(output=str(output), conditions=len(indices), repeats=args.samples_per_condition,
        sequence_macro={name: {key: summary['sequence_macro'][key]['mean'] for key in headline}
                        for name, summary in summaries.items()}), indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
