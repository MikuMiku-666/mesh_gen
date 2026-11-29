"""Add radar/body geometry to a completed v1 cache without copying radar points."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np

from .data import FEATURE_VERSION, smpl_features
from .prepare import _json_write, _outside_source


def augment_cache(base_cache, root, model_path, output, surface_points=48,
                  radar_direction=(0., 0., -1.), limit_per_split=None, surface_velocity=False):
    from .geometry import (SMPLGeometry, JOINT_FEATURE_DIM, MMBODY_PROJECTED_FEATURE_VERSION,
                           load_projected_geometry)
    base_cache, root, output = map(Path, (base_cache, root, output))
    _outside_source(base_cache, output)
    _outside_source(root, output)
    base_bytes = (base_cache/'index.json').read_bytes()
    base = json.loads(base_bytes)
    if base.get('geometry'):
        raise ValueError('Use the original v1 point cache as --base-cache')
    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError('limit_per_split must be positive')
    radar_position = base['radar_position_m']
    direction = np.asarray(radar_direction, np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-8:
        raise ValueError('Radar direction must be a finite nonzero 3-vector')
    direction = direction/np.linalg.norm(direction)
    encoder = SMPLGeometry(model_path, surface_points=surface_points, surface_velocity=surface_velocity)
    geometry = {**encoder.metadata, 'version': encoder.geometry_version,
                'joint_dim': JOINT_FEATURE_DIM, 'surface_dim': encoder.surface_dim,
                'surface_points': surface_points,
                'radar_direction': direction.tolist(), 'radar_position_m': radar_position,
                'coordinate_reference': 'annotation Th; relative anchor positions stored in meters',
                'facing_semantics': 'signed normal dot direction-to-radar; soft feature, not visibility truth'}
    world_axes = base.get('split_manifest', {}).get('world_axes')
    if world_axes:
        geometry['coordinates'] = {**geometry['coordinates'], 'world_axes': world_axes}
    if base['feature_version'] == MMBODY_PROJECTED_FEATURE_VERSION:
        geometry['posed_mesh_source'] = 'official mmBody SMPL-X vertices projected onto the SMPL topology'
        geometry.pop('lbs_protocol')
        geometry['coordinates'].pop('easy_mocap_world_transform')
        geometry['coordinates'].update(root_pose='native root rotation in V4 world axes',
                                       local_xyz='posed world point minus the annotated mmBody pelvis')
    base_hash = hashlib.sha256(base_bytes).hexdigest()
    signature = hashlib.sha256(json.dumps(dict(base_sha256=base_hash, geometry=geometry),
                                           sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'index.json').exists():
        old = json.loads((output/'index.json').read_text())
        if old.get('preparation_signature') != signature:
            raise ValueError('Output uses different geometry/source; choose a new directory')
    index = dict(base)
    index.update(version=2, base_feature_version=base['feature_version'],
        feature_version=base['feature_version']+'+'+encoder.geometry_version,
        base_cache_reference=os.path.relpath(base_cache.resolve(), output.resolve()),
        base_index_sha256=base_hash, preparation_signature=signature, geometry=geometry,
        partial=bool(base.get('partial')) or limit_per_split is not None,
        splits={}, sequences={})
    relative_bounds = []
    for split, names in base['splits'].items():
        selected = names[:limit_per_split] if limit_per_split is not None else names
        index['splits'][split] = selected
        for name in selected:
            sequence_position = base['sequences'][name].get('radar_position_m', radar_position)
            smpl_path = root/name/'smpl/smpl.json'
            source_bytes = smpl_path.read_bytes()
            label_hash = hashlib.sha256(source_bytes).hexdigest()
            base_path = base_cache/base['sequences'][name]['file']
            with np.load(BytesIO(base_path.read_bytes()), allow_pickle=False) as z:
                data = {k:z[k] for k in ('features','translations','timestamps','frame_indices',
                                        'centers','label_valid')}
            document = json.loads(source_bytes.decode('utf-8-sig'))
            if document.get('feature_version', FEATURE_VERSION) != base['feature_version']:
                raise ValueError(f'{name}: label feature version differs from base cache')
            frames = document['frames']
            projected = load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
            regenerated, translations, valid, _, frame_indices = smpl_features(
                frames, data['timestamps'], sequence_position, base['max_gap_seconds'])
            if (not np.array_equal(frame_indices, data['frame_indices'])
                    or not np.array_equal(valid, data['label_valid'])
                    or not np.allclose(regenerated, data['features'], atol=2e-5, rtol=2e-5)
                    or not np.array_equal(translations, data['translations'])):
                raise ValueError(f'{name}: SMPL no longer matches base cache; rebuild v1 first')
            geo_path = output/'geometry'/f'{name}.npz'
            if geo_path.exists():
                with np.load(geo_path, allow_pickle=False) as z:
                    if str(z['signature']) != signature or str(z['smpl_sha256']) != label_hash:
                        raise ValueError(f'{name}: cached geometry differs; use new output')
                    geo_valid = z['geometry_valid']
                    velocity_valid = z['surface_velocity_valid'] if surface_velocity else None
            else:
                encoded = encoder.encode(frames, data['timestamps'], sequence_position,
                                         direction.tolist(), base['max_gap_seconds'],
                                         projected_geometry=projected)
                geo_valid = encoded['geometry_valid']
                if encoded['joint_features'].shape != (len(frames), 24, JOINT_FEATURE_DIM):
                    raise ValueError('Unexpected SMPL joint shape')
                if encoded['surface_features'].shape != (len(frames), surface_points, encoder.surface_dim):
                    raise ValueError('Unexpected SMPL surface shape')
                velocity_valid = encoded.get('surface_velocity_valid')
                geo_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = geo_path.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez(stream, **encoded, signature=np.asarray(signature),
                             smpl_sha256=np.asarray(label_hash))
                temporary.replace(geo_path)
            half = base['window']//2
            for c in data['centers']:
                if not geo_valid[c-half:c+half+1].all():
                    raise ValueError(f'{name}/{c}: geometry invalid in accepted v1 window')
                if surface_velocity and not velocity_valid[c]:
                    raise ValueError(f'{name}/{c}: surface velocity unavailable at accepted center; need continuous previous frame')
            item = dict(base['sequences'][name])
            item.update(file=os.path.relpath(base_path.resolve(), output.resolve()).replace('\\','/'),
                        geometry_file=geo_path.relative_to(output).as_posix(),
                        smpl_sha256=label_hash)
            index['sequences'][name] = item
            if split == 'train':
                relative_bounds.extend(data['features'][data['centers'], 163:166].tolist())
            print(f'{split}: {name}: geometry ready, {len(data["centers"])} samples', flush=True)
    # The v1 normalizer remains frozen, including when a subset is used to test geometry.
    index['normalization_provenance'] = 'frozen train-only normalization from completed v1 cache'
    if relative_bounds:
        bounds = np.asarray(relative_bounds)
        index['geometry']['training_reference_relative_min_m'] = bounds.min(0).tolist()
        index['geometry']['training_reference_relative_max_m'] = bounds.max(0).tolist()
    index['summary'] = {split: {**base['summary'][split],
        'sequences': len(names), 'samples': sum(index['sequences'][n]['samples'] for n in names),
        'max_points': max((index['sequences'][n]['max_points'] for n in names), default=0)}
        for split,names in index['splits'].items()}
    _json_write(output/'index.json', index)
    print('Geometry cache:', output/'index.json', flush=True)
    return index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-cache', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--smpl-model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--surface-points', type=int, default=48)
    p.add_argument('--radar-direction', type=float, nargs=3, default=[0.,0.,-1.])
    p.add_argument('--limit-per-split', type=int)
    p.add_argument('--surface-velocity', action='store_true',
                   help='New 22D surface condition; use a separate cache and train from scratch')
    a = p.parse_args()
    augment_cache(a.base_cache, a.root, a.smpl_model, a.output, a.surface_points,
                  a.radar_direction, a.limit_per_split, a.surface_velocity)


if __name__ == '__main__':
    main()
