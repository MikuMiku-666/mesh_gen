"""Prepare local caches or SMPL-only generation conditions; never modify inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

import numpy as np

from .data import (FEATURE_DIM, FEATURE_VERSION, read_radar_csv,
                   smpl_features, valid_centers)
from .geometry import MMBODY_PROJECTED_FEATURE_VERSION


def _json_write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(path)


def _outside_source(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError('Output must be outside the read-only source dataset')


def prepare_cache(root, split_path, output, limit_per_split=None, max_gap=.25,
                  overwrite=False):
    root, output, split_path = Path(root), Path(output), Path(split_path)
    _outside_source(root, output)
    if max_gap <= 0:
        raise ValueError('max_gap must be positive')
    manifest_bytes = split_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode('utf-8-sig'))
    window = int(manifest['window'])
    if window < 1 or window % 2 != 1:
        raise ValueError('Window must be positive and odd')
    if limit_per_split is not None and limit_per_split < 1:
        raise ValueError('limit_per_split must be positive')
    names = [s for group in manifest['splits'].values() for s in group]
    if len(names) != len(set(names)):
        raise ValueError('A sequence occurs in multiple splits')
    for name in names:
        path = PurePosixPath(name)
        if manifest.get('dataset') == 'mmfi':
            valid_name = re.fullmatch(r'E0[1-4]/S(?:0[1-9]|[1-3][0-9]|40)/A(?:0[1-9]|1[0-9]|2[0-7])', name)
        else:
            valid_name = (path.as_posix() == name and path.parts[:-1] in ((), ('1radar', 'dataset'))
                          and '\\' not in name and ':' not in name and '_people1_' in path.name)
        if not valid_name:
            raise ValueError(f'Unsafe/non-single-person sequence: {name}')
    radar_file = Path(manifest['radar_file'])
    if radar_file.is_absolute() or '..' in radar_file.parts:
        raise ValueError('Radar file must be a safe relative dataset path')
    position = manifest.get('radar_position_m', [0., 0., 2.1])
    positions = {}
    origin_file = manifest.get('radar_origins_file')
    if origin_file:
        if Path(origin_file).name != origin_file:
            raise ValueError('Radar origins file must be next to the split manifest')
        records = json.loads(split_path.with_name(origin_file).read_text(encoding='utf-8-sig'))
        for name in names:
            origin = records.get(name, {}).get('origin')
            if (not isinstance(origin, list) or len(origin) != 3
                    or not all(isinstance(v, (float, int)) and math.isfinite(v) for v in origin)):
                raise ValueError(f'Missing or invalid radar origin for {name}')
            positions[name] = origin
    feature_version = manifest.get('feature_version', FEATURE_VERSION)
    if feature_version not in (FEATURE_VERSION, MMBODY_PROJECTED_FEATURE_VERSION):
        raise ValueError(f'Unsupported feature version: {feature_version}')
    split_hash = hashlib.sha256(manifest_bytes).hexdigest()
    settings = dict(split_hash=split_hash, window=window, feature_version=feature_version,
                    max_gap=max_gap, radar_position=position)
    if positions:
        settings['radar_positions'] = positions
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    index_path = output/'index.json'
    if index_path.exists() and not overwrite:
        existing = json.loads(index_path.read_text(encoding='utf-8'))
        if existing.get('preparation_signature') != signature:
            raise ValueError('Existing cache has different configuration; use a new output directory')
    index = dict(version=1, feature_version=feature_version, feature_dim=FEATURE_DIM,
                 window=window, radar_position_m=position, radar_file=str(radar_file),
                 alignment_status=manifest.get('alignment', 'row_order_unverified'),
                 split_manifest_sha256=split_hash, preparation_signature=signature,
                 split_manifest=manifest, partial=limit_per_split is not None,
                 max_gap_seconds=max_gap, source_root=str(root.resolve()),
                 splits={k: [] for k in manifest['splits']}, sequences={})
    feature_sum = np.zeros(FEATURE_DIM, np.float64)
    feature_square = np.zeros(FEATURE_DIM, np.float64)
    feature_rows, xyz_square, xyz_elements, max_count = 0, 0., 0, 0
    for split, group in manifest['splits'].items():
        selected = group[:limit_per_split] if limit_per_split is not None else group
        for name in selected:
            smpl_path, radar_path = root/name/'smpl/smpl.json', root/name/radar_file
            source_stat = json.dumps({str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns]
                                      for p in (smpl_path, radar_path)}, sort_keys=True)
            path = output/'sequences'/f'{name}.npz'
            reused = False
            if path.exists() and not overwrite:
                with np.load(path, allow_pickle=False) as z:
                    if str(z['signature']) != signature or str(z['source_stat']) != source_stat:
                        raise ValueError(f'Source/config changed for cached sequence {name}; use new output or --overwrite')
                    data = {k: z[k] for k in z.files}
                reused = True
            if not reused:
                document = json.loads(smpl_path.read_text(encoding='utf-8-sig'))
                if document.get('feature_version', FEATURE_VERSION) != feature_version:
                    raise ValueError(f'{name}: label feature version differs from split manifest')
                frames = document['frames']
                attributes, offsets, timestamps, radar_valid, errors = read_radar_csv(radar_path)
                if len(timestamps) != len(frames):
                    raise ValueError(f'{name}: {len(timestamps)} radar rows != {len(frames)} SMPL frames; not truncating or shifting rows')
                feature, translations, label_valid, identities, frame_indices = smpl_features(
                    frames, timestamps, positions.get(name, position), max_gap)
                centers = valid_centers(label_valid, identities, frame_indices, timestamps,
                                        radar_valid, window, max_gap)
                data = dict(features=feature, translations=translations, attributes=attributes,
                            offsets=offsets, timestamps=timestamps, centers=centers,
                            frame_indices=frame_indices, label_valid=label_valid,
                            radar_valid=radar_valid, signature=np.asarray(signature),
                            source_stat=np.asarray(source_stat),
                            errors_json=np.asarray(json.dumps(errors, ensure_ascii=False)))
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez(stream, **data)
                temporary.replace(path)
            counts = np.diff(data['offsets'])[data['centers']]
            item = dict(file=path.relative_to(output).as_posix(), frames=len(data['features']),
                        samples=len(counts), label_invalid_frames=int((~data['label_valid']).sum()),
                        radar_invalid_frames=int((~data['radar_valid']).sum()),
                        zero_point_samples=int((counts == 0).sum()),
                        max_points=int(counts.max()) if len(counts) else 0,
                        count_quantiles={str(p): float(np.percentile(counts, p)) for p in (0, 50, 95, 99, 100)} if len(counts) else {},
                        source_stat=json.loads(str(data['source_stat'])),
                        row_errors=json.loads(str(data['errors_json'])))
            if name in positions:
                item['radar_position_m'] = positions[name]
            index['sequences'][name] = item
            index['splits'][split].append(name)
            if split == 'train' and len(counts):
                # Union of frames appearing in accepted train windows, never val/test.
                used = np.zeros(len(data['features']), bool)
                half = window//2
                for c in data['centers']:
                    used[c-half:c+half+1] = True
                f = data['features'][used].astype(np.float64)
                feature_sum += f.sum(axis=0)
                feature_square += (f*f).sum(axis=0)
                feature_rows += len(f)
                max_count = max(max_count, int(counts.max()))
                for c in data['centers']:
                    xyz = data['attributes'][data['offsets'][c]:data['offsets'][c+1], :3].astype(np.float64)
                    rel = xyz-data['translations'][c]
                    xyz_square += float((rel*rel).sum())
                    xyz_elements += rel.size
            print(f'{split}: {name}: {item["samples"]}/{item["frames"]} windows, max N={item["max_points"]}'+(' (reused)' if reused else ''), flush=True)
    if feature_rows == 0 or xyz_elements == 0:
        raise ValueError('No nonempty training observations survived preparation')
    mean = feature_sum/feature_rows
    scale = np.sqrt(np.maximum(feature_square/feature_rows-mean*mean, 0))
    # Constant features (e.g. fixed shape components) must not amplify new inputs.
    scale[scale < 1e-4] = 1.
    index['normalization'] = dict(feature_mean=mean.tolist(), feature_scale=scale.tolist(),
        xyz_scale=max(math.sqrt(xyz_square/xyz_elements), 1e-4), fit_split='train',
        xyz_reference='SMPL Th; isotropic RMS, no target-cloud centering')
    index['max_points'] = max_count
    index['summary'] = {split: dict(sequences=len(group),
        samples=sum(index['sequences'][s]['samples'] for s in group),
        max_points=max((index['sequences'][s]['max_points'] for s in group), default=0),
        out_of_support_samples=0) for split, group in index['splits'].items()}
    for split, group in index['splits'].items():
        for name in group:
            with np.load(output/index['sequences'][name]['file'], allow_pickle=False) as z:
                counts = np.diff(z['offsets'])[z['centers']]
                index['summary'][split]['out_of_support_samples'] += int((counts > max_count).sum())
    _json_write(index_path, index)
    print(json.dumps(index['summary'], ensure_ascii=False, indent=2), flush=True)
    print('Cache index:', index_path, flush=True)
    return index


def export_condition(smpl_path, output, frame_index, fps, window=15,
                     radar_position=(0., 0., 2.1), smpl_model=None, surface_points=48,
                     radar_direction=(0., 0., -1.), surface_velocity=False,
                     physics_training_cache=None):
    if surface_velocity and smpl_model is None:
        raise ValueError('surface_velocity requires --smpl-model')
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be positive; supply the new motion frame rate')
    if window < 1 or window % 2 != 1:
        raise ValueError('Window must be positive and odd')
    smpl_path, output = Path(smpl_path), Path(output)
    if smpl_path.resolve() == output.resolve():
        raise ValueError('Cannot overwrite SMPL input')
    document = json.loads(smpl_path.read_text(encoding='utf-8-sig'))
    frames = document['frames']
    feature_version = document.get('feature_version', FEATURE_VERSION)
    indices = np.asarray([f['frame_index'] for f in frames])
    matches = np.flatnonzero(indices == frame_index)
    if len(matches) != 1:
        raise ValueError('Requested frame_index must occur exactly once')
    i, half = int(matches[0]), window//2
    if i < half or i+half >= len(frames):
        raise ValueError('Not enough SMPL context around requested frame')
    # Derive motion before slicing, exactly as cache preparation does. Computing
    # only the window would erase the first context frame's backward velocity.
    times = np.asarray([f['frame_index']/fps for f in frames], np.float64)
    features, center, valid, identity, ids = smpl_features(frames, times, radar_position,
                                                         max_gap=1.5/fps)
    accepted = valid_centers(valid, identity, ids, times, np.ones(len(frames), bool),
                             window, max_gap=1.5/fps)
    if i not in accepted:
        raise ValueError('Condition requires one valid, continuous identity in every context frame')
    arrays = dict(raw_features=features[i-half:i+half+1], center=center[i],
                  feature_version=np.asarray(feature_version), frame_index=np.asarray(frame_index),
                  radar_position_m=np.asarray(radar_position), fps=np.asarray(fps))
    if smpl_model is not None:
        from .geometry import SMPLGeometry, load_projected_geometry
        encoder = SMPLGeometry(smpl_model, surface_points=surface_points, surface_velocity=surface_velocity)
        projected = load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
        # Only this motion window is required. Its first velocity uses the
        # preceding SMPL frame when available, exactly as a full cache does.
        a, b = max(0, i-half-1), i+half+1
        encoded = encoder.encode(frames[a:b], times[a:b], radar_position,
                                 radar_direction, max_gap=1.5/fps,
                                 projected_geometry=projected[a:b] if projected is not None else None)
        first, center_idx = i-half-a, i-a
        if not encoded['geometry_valid'][first:].all():
            raise ValueError('Body geometry invalid in requested SMPL context')
        if surface_velocity and not encoded['surface_velocity_valid'][center_idx]:
            raise ValueError('Surface velocity unavailable at center; need continuous previous frame')
        arrays.update(raw_joint_features=encoded['joint_features'][first:],
            raw_surface_features=encoded['surface_features'][center_idx],
            feature_version=np.asarray(feature_version+'+'+encoder.geometry_version),
            geometry_version=np.asarray(encoder.geometry_version),
            body_model_sha256=np.asarray(encoder.metadata['asset_sha256']),
            radar_direction=np.asarray(radar_direction, np.float64))
        if surface_velocity:
            arrays.update(surface_velocity_valid=encoded['surface_velocity_valid'][center_idx],
                          surface_velocity_convention=np.asarray(json.dumps(encoder.metadata['surface_velocity'])))
    if physics_training_cache is not None:
        from .physics_visibility import VISIBILITY_VERSION, assign_faces_to_regions, visibility_evidence
        from .sampling_grid import SamplingGrid, SamplingGridConfig
        if smpl_model is None or not surface_velocity:
            raise ValueError('Visibility condition requires SMPL model and surface velocity')
        training_index = json.loads((Path(physics_training_cache)/'index.json').read_text())
        physics = training_index.get('physics')
        if not physics or training_index.get('partial'):
            raise ValueError('Requires a complete visibility training cache')
        geo = training_index['geometry']
        stored_faces = geo.get('face_indices', (geo.get('surface_sampling') or {}).get('face_indices'))
        if (training_index.get('base_feature_version', FEATURE_VERSION) != feature_version
                or physics.get('version') != VISIBILITY_VERSION
                or not np.array_equal(stored_faces, encoder.face_indices)
                or not np.allclose(radar_direction, geo['radar_direction'], atol=1e-6, rtol=0)
                or geo['asset_sha256'] != encoder.metadata['asset_sha256']
                or geo['surface_points'] != surface_points
                or not np.allclose(radar_position, physics['base_radar_position_m'], atol=1e-6, rtol=0)):
            raise ValueError('Export geometry/base origin differs from visibility training cache')
        regions = assign_faces_to_regions(encoder.template_vertices, encoder.faces, encoder.face_indices)
        grid = SamplingGrid(SamplingGridConfig(**physics['grid']))
        mesh = encoder.world_mesh(frames[i], projected_geometry=projected[i] if projected is not None else None)
        evidence = visibility_evidence(mesh['vertices'], mesh['faces'],
            np.asarray(physics['radar_position_m']), grid,
            supersample=physics['sampling']['supersample'],
            face_region=regions['face_region'], anchor_faces=encoder.face_indices,
            occlusion_tolerance_m=physics['sampling']['occlusion_tolerance_m'])
        if not evidence['valid']:
            raise ValueError('Invalid visibility condition')
        arrays.update(raw_physics_region_features=evidence['region_features'],
            raw_physics_global_features=evidence['global_features'],
            physics_provenance_json=np.asarray(json.dumps(physics)),
            feature_version=np.asarray(str(arrays['feature_version'])+'+'+VISIBILITY_VERSION))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        np.savez(stream, **arrays)
    print('SMPL-only condition:', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    cache = sub.add_parser('cache')
    cache.add_argument('--root', type=Path, required=True)
    cache.add_argument('--split', type=Path, default=Path('splits/single_person_v1.json'))
    cache.add_argument('--output', type=Path, required=True)
    cache.add_argument('--limit-per-split', type=int)
    cache.add_argument('--max-gap', type=float, default=.25)
    cache.add_argument('--overwrite', action='store_true')
    condition = sub.add_parser('condition')
    condition.add_argument('--smpl', type=Path, required=True)
    condition.add_argument('--output', type=Path, required=True)
    condition.add_argument('--frame-index', type=int, required=True)
    condition.add_argument('--fps', type=float, required=True)
    condition.add_argument('--window', type=int, default=15)
    condition.add_argument('--radar-position', type=float, nargs=3, default=[0., 0., 2.1])
    condition.add_argument('--smpl-model', type=Path,
                           help='Add joint/surface geometry for v2 generation')
    condition.add_argument('--surface-points', type=int, default=48)
    condition.add_argument('--radar-direction', type=float, nargs=3, default=[0.,0.,-1.])
    condition.add_argument('--surface-velocity', action='store_true',
                           help='Export the 22D surface-velocity condition for the matching checkpoint')
    condition.add_argument('--physics-training-cache', type=Path,
                           help='Complete composite visibility cache; computes SMPL-only evidence')
    args = parser.parse_args()
    if args.command == 'cache':
        prepare_cache(args.root, args.split, args.output, args.limit_per_split,
                      args.max_gap, args.overwrite)
    else:
        export_condition(args.smpl, args.output, args.frame_index, args.fps,
                         args.window, args.radar_position, args.smpl_model,
                         args.surface_points, args.radar_direction, args.surface_velocity,
                         args.physics_training_cache)


if __name__ == '__main__':
    main()
