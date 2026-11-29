"""V5 allocation and world-coordinate temporal evaluation; raw N MAE is absent."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .count_tiers import TierPolicy, allocation_metrics, frame_seed
from .data import MODEL_CONDITION_KEYS
from .data_v5 import RadarClipDataset, collate_clips
from .evaluation_protocol import condition_seed
from .metrics import evaluate_cloud_pair, summarize_metric_rows, reference_distribution_standard
from .train import load_model_checkpoint, make_generator, resolve_device


PROTOCOL = 'temporal_tier_allocation_v5_v1'


def clip_kwargs(batch):
    return {k: batch[k] for k in ('center', 'context_features', 'context_center', *MODEL_CONDITION_KEYS) if k in batch}


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def cohort_indices(dataset, limit, seed, *, candidates=None):
    """Fixed, sequence-balanced cohort over the supplied candidate indices."""
    candidates = range(len(dataset)) if candidates is None else candidates
    if limit == 0:
        return list(candidates)
    target = min(limit, len(candidates))
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i in candidates:
        groups[dataset.sequence_names[i]].append(i)
    groups = {k: list(rng.permutation(v)) for k, v in groups.items()}
    names = list(rng.permutation(sorted(groups)))
    selected = []
    while len(selected) < target:
        for name in names:
            if groups[name]:
                selected.append(int(groups[name].pop()))
                if len(selected) == target:
                    break
    return selected


def temporal_rows(generated, reference, timestamps, sequence, clip_id, repeat):
    """Compare increments with real motion, rather than rewarding a frozen center."""
    output = []
    for kind in ('mean', 'median'):
        def centers(clouds):
            return [((x.mean(0) if kind == 'mean' else np.partition(x, (len(x)-1)//2, axis=0)[(len(x)-1)//2])
                     if len(x) else None) for x in clouds]
        gc, rc = centers(generated), centers(reference)
        for i in range(1, len(gc)):
            row = dict(sequence=sequence, condition_id=f'{sequence}/{clip_id}/{i}', repeat=repeat)
            dt = float(timestamps[i]-timestamps[i-1])
            valid = dt > 0 and all(c is not None for c in (gc[i], gc[i-1], rc[i], rc[i-1]))
            for key in ('step_error_m', 'generated_step_m', 'reference_step_m', 'velocity_error_mps',
                        'acceleration_error_mps2'):
                row[f'{kind}_{key}'] = None
            if valid:
                dg, dr = gc[i]-gc[i-1], rc[i]-rc[i-1]
                row.update({f'{kind}_step_error_m': float(np.linalg.norm(dg-dr)),
                            f'{kind}_generated_step_m': float(np.linalg.norm(dg)),
                            f'{kind}_reference_step_m': float(np.linalg.norm(dr)),
                            f'{kind}_velocity_error_mps': float(np.linalg.norm(dg-dr)/dt)})
                if i > 1 and gc[i-2] is not None and rc[i-2] is not None:
                    previous_dt = float(timestamps[i-1]-timestamps[i-2])
                    if previous_dt > 0:
                        old_error = (gc[i-1]-gc[i-2] - (rc[i-1]-rc[i-2]))/previous_dt
                        row[f'{kind}_acceleration_error_mps2'] = float(
                            np.linalg.norm((dg-dr)/dt-old_error)/(.5*(dt+previous_dt)))
            output.append(row)
    return output


def summarize(rows, temporal=False, *, metric_keys=None):
    keys = metric_keys
    if temporal:
        keys = [f'{kind}_{key}' for kind in ('mean', 'median') for key in (
            'step_error_m', 'generated_step_m', 'reference_step_m', 'velocity_error_mps', 'acceleration_error_mps2')]
        # Mean and median are separate rows so missing fields are explicit.
        merged = {}
        for row in rows:
            identity = (row['condition_id'], row['repeat'])
            dest = merged.setdefault(identity, {})
            for key, value in row.items():
                if value is not None:
                    dest[key] = value
        rows = list(merged.values())
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['sequence']].append(row)
    overall = summarize_metric_rows(rows, keys)
    per_sequence = {name: summarize_metric_rows(group, keys) for name, group in grouped.items()}
    macro = {}
    for key in overall:
        means = [values[key]['mean'] for values in per_sequence.values() if values[key]['mean'] is not None]
        macro[key] = dict(mean=float(np.mean(means)) if means else None, sequences=len(means))
    return dict(overall=overall, sequence_macro=macro, per_sequence=per_sequence)


def sample_v4_frames(model, batch, item, *, steps, seed, repeat, scale):
    """Independent V4 draws on the frame conditions of the selected V5 clip."""
    features = batch['features'][0]
    geometry = {key: batch[key][0] for key in MODEL_CONDITION_KEYS if key in batch}
    clouds = []
    for i, frame in enumerate(item['frame_index'].tolist()):
        identity = f'{item["sequence"]}:{frame}'
        generator = make_generator(features.device, condition_seed(seed, identity, repeat))
        kwargs = {key: value[i:i+1] for key, value in geometry.items()}
        result = model.sample(features[i:i+1], steps=steps, generator=generator, **kwargs)
        points = result['points'][0, result['mask'][0]].cpu().numpy()
        clouds.append(points * scale + item['center'][i].numpy())
    return clouds


@torch.no_grad()
def evaluate_clips(model, dataset, indices, device, *, steps=50, repeats=2, seed=20261116,
                   decision='sample', export_dir=None, v4_model=None):
    if not indices or repeats < 1:
        raise ValueError('evaluation requires clips and positive repeats')
    model.eval()
    spatial = {key: [] for key in ('generated_vs_raw', 'generated_vs_canonical', 'canonical_vs_raw')}
    temporal = {key: [] for key in spatial}
    if v4_model is not None:
        v4_model.eval()
        spatial['v4_generated_vs_raw'] = []
        temporal['v4_generated_vs_raw'] = []
    common_temporal = {'v4': [], 'v5': []}
    logits, targets, valid, sampled = [], [], [], []
    presence_probability, presence_target, predicted_presence = [], [], []
    repeat_fraction, retained_fraction, raw_counts = [], [], []
    identities = []
    position = dataset.index.get('radar_position_m', [0, 0, 2.1])
    scale = dataset.index['normalization']['xyz_scale']
    export_dir = Path(export_dir) if export_dir is not None else None
    if export_dir:
        export_dir.mkdir(parents=True, exist_ok=True)
    for index in indices:
        item = dataset[int(index)]
        cpu_batch = collate_clips([item])
        batch = to_device(cpu_batch, device)
        center = item['center'].numpy()
        raw = [x.numpy()*scale+center[i] for i, x in enumerate(item['raw_points'])]
        canonical = [item['points'][i, item['mask'][i]].numpy()*scale+center[i] for i in range(dataset.frames)]
        times, name = item['timestamps'].numpy(), item['sequence']
        radar_position = dataset.index['sequences'][name].get('radar_position_m', position)
        first = int(item['frame_index'][0])
        identity = dict(sequence=name, frame_indices=item['frame_index'].tolist())
        if dataset.context_frames:
            identity['context_frame_indices'] = item['context_frame_index'].tolist()
        identities.append(identity)
        nonempty = item['raw_counts'] > 0
        repeat_fraction.extend(item['artificial_repeat_fraction'][nonempty].tolist())
        retained_fraction.extend(item['retained_observation_fraction'][nonempty].tolist())
        raw_counts.extend(item['raw_counts'].tolist())
        for repeat in range(repeats):
            generator = make_generator(device, frame_seed(seed+repeat, name, first) % (2**63-1))
            # No GT tier, count or empty-frame mask is passed to autonomous sampling.
            result = model.sample(batch['features'], **clip_kwargs(batch), steps=steps,
                                  generator=generator, decision=decision)
            generated = [result['points'][0, i, result['mask'][0, i]].cpu().numpy()*scale+center[i]
                         for i in range(dataset.frames)]
            logits.append(result['tier_logits'].cpu())
            targets.append(item['tier'].reshape(1))
            valid.append(item['tier_valid'].reshape(1))
            sampled.append(result['tier'].cpu())
            presence_probability.append(result['presence_probability'].cpu().flatten())
            presence_target.append((item['counts'] > 0).flatten())
            predicted_presence.append((result['counts'].cpu() > 0).flatten())
            pairs = dict(generated_vs_raw=(generated, raw), generated_vs_canonical=(generated, canonical))
            if repeat == 0:
                pairs['canonical_vs_raw'] = (canonical, raw)
            if v4_model is not None:
                v4_clouds = sample_v4_frames(v4_model, batch, item, steps=steps, seed=seed,
                                            repeat=repeat, scale=scale)
                pairs['v4_generated_vs_raw'] = (v4_clouds, raw)
                # Mark the same transitions as missing when either model emits an empty frame.
                common_gt = [gt if len(v4) and len(v5) else gt[:0]
                             for gt, v4, v5 in zip(raw, v4_clouds, generated)]
                for version, clouds in (('v4', v4_clouds), ('v5', generated)):
                    common_temporal[version].extend(temporal_rows(clouds, common_gt, times, name, first, repeat))
            for key, (left, right) in pairs.items():
                for i, (gen, ref) in enumerate(zip(left, right)):
                    row = evaluate_cloud_pair(gen, ref, radar_position)
                    row.update(sequence=name, condition_id=f'{name}/{int(item["frame_index"][i])}', repeat=repeat)
                    spatial[key].append(row)
                temporal[key].extend(temporal_rows(left, right, times, name, first, repeat))
            if export_dir:
                tag = hashlib.sha256(name.encode()).hexdigest()[:12]
                world_points = result['points'][0].cpu().numpy()*scale+center[:, None]
                world_points[~result['mask'][0].cpu().numpy()] = 0
                np.savez_compressed(export_dir/f'{tag}_{first}_seed{repeat}.npz',
                    points=world_points,
                    mask=result['mask'][0].cpu().numpy(), counts=result['counts'][0].cpu().numpy(),
                    tier=result['tier'].cpu().numpy(), center=center, timestamps=times,
                    frame_indices=item['frame_index'].numpy(), sequence=np.asarray(name))
    p, y, chosen_presence = map(torch.cat, (presence_probability, presence_target, predicted_presence))
    report = dict(protocol=PROTOCOL, tier_policy=asdict(dataset.policy),
                conditions=identities, clips=len(indices), repeats=repeats, steps=steps, seed=seed,
                cohort_fingerprint=hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest(),
                canonicalization=dict(version='voxel_mass_systematic_balanced_repeat_v1',
                    seed=dataset.seed, voxel_m=dataset.voxel_m, frames=dataset.frames,
                    condition_window=dataset.index['window'],
                    condition_union_frames=dataset.context_frames or dataset.index['window']+dataset.frames-1,
                    shared_context_frames=dataset.context_frames),
                allocation_observations='one clip decision per repeat; all-empty references excluded from tier metrics',
                decision=decision, temporal_scope='within_clip_only; no block-boundary guarantee',
                allocation=allocation_metrics(torch.cat(logits), torch.cat(targets), torch.cat(valid), torch.cat(sampled)),
                presence=dict(brier=float((p-y.float()).square().mean()),
                              accuracy=float((chosen_presence == y).float().mean()),
                              reference_empty_rate=float((~y).float().mean()),
                              generated_empty_rate=float((~chosen_presence).float().mean())),
                preprocessing=dict(artificial_repeat_fraction=float(np.mean(repeat_fraction)) if repeat_fraction else None,
                                   retained_observation_fraction=float(np.mean(retained_fraction)) if retained_fraction else None,
                                   fraction_denominator='nonempty reference frame occurrences',
                                   raw_count_quantiles={str(q): float(np.quantile(raw_counts, q)) for q in (0, .5, .9, .99, 1)},
                                   empty_frames=int(np.count_nonzero(np.asarray(raw_counts) == 0))),
                spatial={k: summarize(v) for k, v in spatial.items()},
                temporal={k: summarize(v, temporal=True) for k, v in temporal.items()},
                reference_distribution_standard=reference_distribution_standard())
    if v4_model is not None:
        report['v4_sampling'] = dict(solver='ddim', seed_scope='independent per frame and repeat',
                                     count_source='sampled from the V4 count head')
        report['paired_temporal'] = dict(
            scope='same within-clip transitions and repeats; both predictions and GT must be nonempty',
            **{version: summarize(rows, temporal=True) for version, rows in common_temporal.items()})
    return report


def validate_checkpoint_cache(model, checkpoint, norm, index):
    if (int(index['window']) != model.config.window or int(index['feature_dim']) != model.config.feature_dim
            or index['normalization'] != norm
            or any(index.get(key) != checkpoint.get(key) for key in ('physics', 'geometry', 'feature_version'))):
        raise ValueError(f'{model.config.architecture} checkpoint does not match the evaluation cache')
    position = checkpoint.get('radar_position_m')
    cache_position = index.get('radar_position_m')
    if position is not None and cache_position is not None and not np.allclose(
            position, cache_position, rtol=0, atol=1e-6):
        raise ValueError('Checkpoint and cache use different radar positions')


def checkpoint_metadata(path, checkpoint):
    return dict(path=str(Path(path).resolve()), step=checkpoint.get('step'),
                weights='ema' if checkpoint.get('ema_state_dict') is not None else 'online')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--v4-checkpoint', help='Evaluate V4 frame by frame on the same clips and include it in the report')
    p.add_argument('--output', required=True)
    p.add_argument('--split', choices=('val', 'test'), default='val')
    p.add_argument('--max-clips', type=int, default=32, help='0 evaluates all eligible clips')
    p.add_argument('--sample-steps', type=int, default=50)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--device', default='auto')
    p.add_argument('--decision', choices=('sample', 'mode'), default='sample')
    p.add_argument('--preload-data', action='store_true')
    p.add_argument('--export-dir')
    args = p.parse_args(argv)
    if args.max_clips < 0:
        p.error('--max-clips must be nonnegative')
    device = resolve_device(args.device)
    model, checkpoint, norm = load_model_checkpoint(args.checkpoint, device)
    if model.config.architecture != 'radar_temporal_v5':
        raise ValueError('evaluate_v5 requires a V5 checkpoint')
    settings = checkpoint['data_settings']
    dataset = RadarClipDataset(args.cache, args.split, frames=model.config.clip_frames,
        context_frames=model.config.context_frames,
        stride=model.config.clip_frames, policy=TierPolicy(model.config.count_levels, model.config.tier_boundaries),
        seed=settings['seed'], voxel_m=settings['voxel_m'], preload=args.preload_data)
    validate_checkpoint_cache(model, checkpoint, norm, dataset.index)
    v4_model, v4_metadata = None, None
    if args.v4_checkpoint:
        v4_model, v4_checkpoint, v4_norm = load_model_checkpoint(args.v4_checkpoint, device)
        if v4_model.config.architecture != 'radar_visibility_v4':
            raise ValueError('--v4-checkpoint requires a V4 checkpoint')
        validate_checkpoint_cache(v4_model, v4_checkpoint, v4_norm, dataset.index)
        v4_metadata = checkpoint_metadata(args.v4_checkpoint, v4_checkpoint)
        del v4_checkpoint
    indices = cohort_indices(dataset, args.max_clips, args.seed)
    with tqdm(indices, desc='Evaluate clips', unit='clip', disable=None) as progress:
        report = evaluate_clips(model, dataset, progress, device, steps=args.sample_steps,
            repeats=args.repeats, seed=args.seed, decision=args.decision, export_dir=args.export_dir,
            v4_model=v4_model)
    report['checkpoint'] = checkpoint_metadata(args.checkpoint, checkpoint)
    report['split'] = args.split
    if v4_metadata is not None:
        report['v4_checkpoint'] = v4_metadata
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    summary = dict(output=str(path), allocation=report['allocation'])
    if v4_metadata is not None:
        summary['paired_centroid_step_error_m'] = {
            version: report['paired_temporal'][version]['sequence_macro']['mean_step_error_m']['mean']
            for version in ('v4', 'v5')}
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
