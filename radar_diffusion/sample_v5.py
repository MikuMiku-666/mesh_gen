"""Generate one joint clip from F consecutive SMPL-only condition exports."""
import argparse
import json

import numpy as np
import torch

from .data import FEATURE_VERSION, smpl_features, standardize_features, standardize_geometry
from .sample import _read_condition, _save_npz_atomic
from .train import load_model_checkpoint, make_generator, resolve_device


def read_clip_conditions(paths, model, checkpoint, normalization, *, context_smpl=None):
    config = model.config
    if len(paths) != config.clip_frames:
        raise ValueError(f'expected exactly {config.clip_frames} consecutive condition files')
    features, centers, frame_ids, fps_values = [], [], [], []
    condition = {key: [] for key in ('joint_features', 'surface_features',
                                    'physics_region_features', 'physics_global_features')}
    previous_raw = None
    for path in paths:
        raw, center, version, radar = _read_condition(path, config.window, config.feature_dim)
        if version != checkpoint['feature_version'] or radar is None or not np.allclose(
                radar, checkpoint['radar_position_m'], rtol=0, atol=1e-6):
            raise ValueError('condition feature version or radar position differs from checkpoint')
        if previous_raw is not None and config.window > 1 and not np.allclose(
                previous_raw[1:], raw[:-1], rtol=0, atol=1e-5):
            raise ValueError('conditions must share overlapping motion windows from one sequence')
        previous_raw = raw
        features.append(standardize_features(raw, normalization))
        centers.append(center)
        with np.load(path, allow_pickle=False) as data:
            frame_ids.append(int(data['frame_index']))
            fps_values.append(float(data['fps']))
            geometry = checkpoint['geometry']
            if str(data['body_model_sha256']) != geometry['asset_sha256'] or not np.allclose(
                    data['radar_direction']/np.linalg.norm(data['radar_direction']),
                    geometry['radar_direction'], rtol=0, atol=1e-6):
                raise ValueError('condition SMPL geometry differs from checkpoint')
            if json.loads(str(data['physics_provenance_json'])) != checkpoint['physics']:
                raise ValueError('condition physics differs from checkpoint')
            for key in ('joint_features', 'surface_features'):
                condition[key].append(standardize_geometry(data['raw_'+key], normalization))
            pn = checkpoint['physics']['normalization']
            for prefix in ('region', 'global'):
                values = ((data['raw_physics_'+prefix+'_features'] - np.asarray(pn[prefix+'_mean']))
                          / np.asarray(pn[prefix+'_scale']))
                condition['physics_'+prefix+'_features'].append(values.astype(np.float32))
    if (not np.isfinite(fps_values).all() or np.min(fps_values) <= 0
            or not np.allclose(fps_values, fps_values[0]) or (np.diff(frame_ids) != 1).any()):
        raise ValueError('condition frames must be consecutive and share a positive FPS')
    tensors = {key: torch.from_numpy(np.stack(values).astype(np.float32))[None]
               for key, values in condition.items()}
    tensors['center'] = torch.from_numpy(np.stack(centers))[None]
    if config.context_frames:
        if context_smpl is None:
            raise ValueError('this checkpoint requires --context-smpl for its longer shared SMPL context')
        from pathlib import Path
        document = json.loads(Path(context_smpl).read_text(encoding='utf-8-sig'))
        base_version = document.get('feature_version', FEATURE_VERSION)
        version = checkpoint['feature_version']
        if version != base_version and not version.startswith(base_version+'+'):
            raise ValueError('context SMPL feature version differs from checkpoint')
        frames = document['frames']
        ids = np.asarray([x['frame_index'] for x in frames])
        times = ids.astype(np.float64)/fps_values[0]
        raw, translations, valid, identities, ids = smpl_features(
            frames, times, checkpoint['radar_position_m'], max_gap=1.5/fps_values[0])
        matches = np.flatnonzero(ids == frame_ids[0])
        if len(matches) != 1:
            raise ValueError('first output frame must occur once in the context SMPL sequence')
        offset = (config.context_frames-config.clip_frames)//2
        a = int(matches[0])-offset
        end = a+config.context_frames
        if a < 0 or end > len(frames):
            raise ValueError('not enough SMPL frames for the requested shared context')
        dt = np.diff(times[a:end])
        if (not valid[a:end].all() or (identities[a:end] != identities[a]).any()
                or (np.diff(ids[a:end]) != 1).any() or not np.isfinite(times[a:end]).all()
                or (dt <= 0).any() or (dt > 1.5/fps_values[0]).any()
                or not np.array_equal(ids[a+offset:a+offset+config.clip_frames], frame_ids)):
            raise ValueError('shared context must have one continuous, valid SMPL identity')
        normalized = standardize_features(raw[a:end], normalization)
        half = config.window//2
        local = np.stack([normalized[offset+i-half:offset+i+half+1] for i in range(config.clip_frames)])
        if (not np.allclose(local, np.stack(features), rtol=0, atol=1e-5)
                or not np.allclose(translations[a+offset:a+offset+config.clip_frames], centers, rtol=0, atol=1e-5)):
            raise ValueError('shared context and local conditions must come from the same SMPL motion')
        tensors['context_features'] = torch.from_numpy(normalized.copy())[None]
        tensors['context_center'] = torch.from_numpy(translations[a:end].copy())[None]
    elif context_smpl is not None:
        raise ValueError('this checkpoint has no shared SMPL context branch')
    return torch.from_numpy(np.stack(features))[None], tensors, np.asarray(frame_ids), frame_ids/np.asarray(fps_values)


def main(argv=None):
    from pathlib import Path
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--conditions', nargs='+', required=True, help='chronologically ordered exports from prepare condition')
    p.add_argument('--context-smpl', help='original SMPL JSON supplying the full shared context; no radar data needed')
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--samples', type=int, default=1)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--decision', choices=('sample', 'mode'), default='sample')
    p.add_argument('--tier-value', type=int, help='diagnostic only: force a configured budget')
    args = p.parse_args(argv)
    if args.samples < 1:
        raise ValueError('samples must be positive')
    device = resolve_device(args.device)
    model, checkpoint, norm = load_model_checkpoint(args.checkpoint, device)
    if model.config.architecture != 'radar_temporal_v5':
        raise ValueError('sample_v5 requires a V5 checkpoint')
    features, conditions, frame_ids, times = read_clip_conditions(
        args.conditions, model, checkpoint, norm, context_smpl=args.context_smpl)
    features = features.repeat_interleave(args.samples, 0).to(device)
    conditions = {k: v.repeat_interleave(args.samples, 0).to(device) for k, v in conditions.items()}
    tier = None
    if args.tier_value is not None:
        if args.tier_value not in model.config.count_levels:
            raise ValueError('tier-value must be a configured point budget')
        tier = torch.full((args.samples,), model.config.count_levels.index(args.tier_value), device=device, dtype=torch.long)
    result = model.sample(features, **conditions, steps=args.steps, tier=tier,
        decision=args.decision, generator=make_generator(device, args.seed))
    mask = result['mask'].cpu().numpy()
    points = (result['points']*norm['xyz_scale'] + conditions['center'][:, :, None]).cpu().numpy()
    points[~mask] = 0
    metadata = dict(protocol=checkpoint['protocol'], seed=args.seed, steps=args.steps,
                    decision=args.decision, tier_mode='forced_diagnostic' if tier is not None else 'model_predicted',
                    temporal_scope='within_clip_only', coordinates='world_m', count_levels=model.config.count_levels,
                    shared_context_frames=model.config.context_frames,
                    condition_union_frames=model.config.context_frames or model.config.window+model.config.clip_frames-1)
    _save_npz_atomic(Path(args.output), points=points, mask=mask, frame_indices=frame_ids,
        timestamps=times, center=conditions['center'].cpu().numpy(), counts=result['counts'].cpu().numpy(),
        tier=result['tier'].cpu().numpy(), tier_probabilities=result['tier_probabilities'].cpu().numpy(),
        presence_probability=result['presence_probability'].cpu().numpy(), metadata_json=np.asarray(json.dumps(metadata)))
    print(json.dumps(dict(output=args.output, counts=result['counts'].tolist())))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
