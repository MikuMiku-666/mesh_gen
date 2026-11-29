"""Build an independent per-frame geometric visibility cache from the v1 cache."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.geometry import SMPLGeometry, MMBODY_PROJECTED_FEATURE_VERSION, load_projected_geometry
from radar_diffusion.data import FEATURE_VERSION, smpl_features
from radar_diffusion.physics_visibility import (
    GLOBAL_FEATURE_NAMES, REGION_FEATURE_NAMES, VISIBILITY_VERSION,
    assign_faces_to_regions, visibility_evidence,
)
from radar_diffusion.prepare import _json_write, _outside_source
from radar_diffusion.sampling_grid import SamplingGrid, grid_profile


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def _signature(**parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


@contextmanager
def _cache_lock(output):
    """Hold an OS-released exclusive lock shared by serial/parallel builders."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.preparation.lock').open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(f'Another cache builder is writing {output}') from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f'Another cache builder is writing {output}') from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _prepare_sequence(task, state):
    """Prepare one independently written sequence using the serial contract."""
    split, name = task
    a = state['arguments']
    base, root, out = state['base'], state['root'], state['out']
    encoder, config, grid = state['encoder'], state['config'], state['grid']
    regions, face_indices = state['regions'], state['face_indices']
    base_index, signature = state['base_index'], state['signature']
    record = base_index['sequences'][name]
    position = record.get('radar_position_m', base_index['radar_position_m'])
    if 'radar_position_m' in record and a.origin is None:
        config = replace(config, origin_csv_m=tuple(position))
        grid = SamplingGrid(config)
    smpl_path = root / name / 'smpl/smpl.json'
    smpl_bytes = smpl_path.read_bytes()
    smpl_hash = hashlib.sha256(smpl_bytes).hexdigest()
    document = json.loads(smpl_bytes.decode('utf-8-sig'))
    feature_version = document.get('feature_version', FEATURE_VERSION)
    if feature_version != base_index.get('feature_version', FEATURE_VERSION):
        raise ValueError(f'{name}: label feature version differs from base cache')
    if feature_version == MMBODY_PROJECTED_FEATURE_VERSION and a.geometry_cache is not None:
        if state['geometry_sequences'].get(name, {}).get('smpl_sha256') != smpl_hash:
            raise ValueError(f'{name}: visibility and surface geometry must use the same projection')
    projected = load_projected_geometry(smpl_path, document, encoder.metadata['asset_sha256'])
    frames = document['frames']
    base_file = base / base_index['sequences'][name]['file']
    with np.load(base_file, allow_pickle=False) as z:
        frame_indices = z['frame_indices'].copy()
        timestamps = z['timestamps'].copy()
        centers = z['centers'].copy()
        label_valid = z['label_valid'].copy()
        base_features = z['features'].copy()
        base_translations = z['translations'].copy()
    if not (len(frames) == len(frame_indices) == len(timestamps) == len(label_valid)):
        raise ValueError(f'{name}: SMPL and base-cache frame arrays differ; rebuild v1')
    alignment = dict(frame_indices=frame_indices, timestamps=timestamps,
                     centers=centers, label_valid=label_valid)
    expected = dict(frame_indices=(np.dtype('int64'), (len(frames),)),
                    timestamps=(np.dtype('float64'), (len(frames),)),
                    centers=(np.dtype('int64'), (len(centers),)),
                    label_valid=(np.dtype('bool'), (len(frames),)))
    for key, array in alignment.items():
        dtype, shape = expected[key]
        if array.dtype != dtype or array.shape != shape:
            raise ValueError(f'{name}: invalid base-cache {key} dtype/shape')
    if ((centers < 0).any() or (centers >= len(frames)).any()
            or not np.isfinite(timestamps[centers]).all()
            or not label_valid[centers].all()):
        raise ValueError(f'{name}: invalid base-cache timestamps or centers')
    regenerated, translations, valid, _, source_indices = smpl_features(
        frames, timestamps, position,
        base_index['max_gap_seconds'])
    if (not np.array_equal(source_indices, frame_indices)
            or not np.array_equal(valid, label_valid)
            or regenerated.shape != base_features.shape
            or not np.allclose(regenerated, base_features, atol=2e-5, rtol=2e-5)
            or not np.array_equal(translations, base_translations)):
        raise ValueError(f'{name}: SMPL no longer matches base cache; rebuild v1 first')
    path = out / 'visibility' / f'{name}.npz'
    reused = False
    if path.exists() and not a.overwrite:
        with np.load(path, allow_pickle=False) as z:
            if (str(z['signature']) == signature and str(z['smpl_sha256']) == smpl_hash
                    and z['region_features'].shape == (len(frames), len(face_indices),
                                                       len(REGION_FEATURE_NAMES))
                    and z['global_features'].shape == (len(frames), len(GLOBAL_FEATURE_NAMES))):
                # The index hash alone does not bind the per-sequence
                # alignment arrays. Never reuse features with stale rows.
                if any(z[key].dtype != value.dtype
                       or not np.array_equal(z[key], value, equal_nan=True)
                       for key, value in alignment.items()):
                    raise ValueError(f'{name}: cached alignment differs from base cache; '
                                     'choose a new directory or use --overwrite')
                region_features = z['region_features'].copy()
                global_features = z['global_features'].copy()
                visibility_valid = z['visibility_valid'].copy()
                reused = True
    if not reused:
        region_features = np.zeros((len(frames), len(face_indices),
                                    len(REGION_FEATURE_NAMES)), dtype=np.float32)
        global_features = np.zeros((len(frames), len(GLOBAL_FEATURE_NAMES)),
                                   dtype=np.float32)
        visibility_valid = np.zeros(len(frames), dtype=bool)
        for i, frame in enumerate(tqdm(frames, desc=f'{name} visibility',
                                       unit='frame', dynamic_ncols=True)):
            try:
                mesh = (encoder.world_mesh(frame) if projected is None else
                        encoder.world_mesh(frame, projected_geometry=projected[i]))
            except (KeyError, TypeError, ValueError, OverflowError,
                    FloatingPointError, IndexError):
                continue
            evidence = visibility_evidence(
                mesh['vertices'], mesh['faces'], np.asarray(config.origin_csv_m),
                grid, supersample=a.supersample,
                face_region=regions['face_region'], anchor_faces=face_indices,
                occlusion_tolerance_m=a.occlusion_tolerance_mm / 1000.,
                raster_backend=a.raster_backend, native_cache_dir=a.native_cache_dir)
            region_features[i] = evidence['region_features']
            global_features[i] = evidence['global_features']
            visibility_valid[i] = evidence['valid']
    if (region_features.dtype != np.float32 or global_features.dtype != np.float32
            or visibility_valid.dtype != np.bool_
            or visibility_valid.shape != (len(frames),)
            or not np.isfinite(region_features).all()
            or not np.isfinite(global_features).all()):
        raise ValueError(f'{name}: invalid visibility feature dtype/shape/values')
    if not visibility_valid.any():
        raise ValueError(f'{name}: no valid mesh frames')
    if not (global_features[visibility_valid, 1] > 0.).any():
        raise ValueError(f'{name}: no visible front faces; check mesh winding '
                         'and radar origin')
    if not visibility_valid[centers].all():
        raise ValueError(f'{name}: invalid mesh at accepted window centers')
    if not reused:
        _write_npz(path, region_features=region_features,
            global_features=global_features, visibility_valid=visibility_valid,
            frame_indices=frame_indices, timestamps=timestamps, centers=centers,
            label_valid=label_valid, signature=np.asarray(signature),
            smpl_sha256=np.asarray(smpl_hash))
    item = dict(
        file=os.path.relpath(path, out).replace('\\', '/'),
        frames=len(frames), samples=int(len(centers)),
        visibility_valid_frames=int(visibility_valid.sum()),
        label_valid_frames=int(label_valid.sum()),
        max_points=base_index['sequences'][name].get('max_points'),
        smpl_sha256=smpl_hash, signature=signature)
    print(f'{split}: {name}: {len(frames)} frames, '
          f'{int(visibility_valid.sum())} valid'
          + (' (reused)' if reused else ''), flush=True)

    return split, name, item


def main(argv=None, *, sequence_map=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-cache', type=Path, required=True,
                   help='Completed v1 point cache; its GT attributes are never read')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--smpl-model', type=Path, required=True)
    p.add_argument('--geometry-cache', type=Path,
                   help='Optional V2/V3 cache cross-checked against the same asset and face set')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--grid-profile', choices=('debug-current', 'training-audit'),
                   default='training-audit')
    p.add_argument('--origin', type=float, nargs=3,
                   help='Output-lattice origin; not a hardware calibration')
    p.add_argument('--surface-points', type=int, default=48)
    p.add_argument('--supersample', type=int, default=8,
                   help='Sub-beams per 1-degree search cell; physical pixel 1/supersample deg')
    p.add_argument('--occlusion-tolerance-mm', type=float, default=1.)
    p.add_argument('--radar-direction', type=float, nargs=3, default=[0., 0., -1.])
    p.add_argument('--limit-per-split', type=int)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--raster-backend', choices=('numpy', 'native'), default='numpy')
    p.add_argument('--native-cache-dir', type=Path,
                   help='Optional compiled native raster library cache directory')
    a = p.parse_args(argv)
    if a.surface_points < 1 or not 1 <= a.supersample <= 16:
        p.error('surface-points must be positive and supersample in [1, 16]')
    if not np.isfinite(a.occlusion_tolerance_mm) or a.occlusion_tolerance_mm <= 0:
        p.error('occlusion-tolerance-mm must be finite and positive')
    if a.limit_per_split is not None and a.limit_per_split < 1:
        p.error('limit-per-split must be positive')
    direction = np.asarray(a.radar_direction, dtype=np.float64)
    if (direction.shape != (3,) or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-8):
        p.error('Invalid radar direction')
    direction /= np.linalg.norm(direction)
    if not np.allclose(direction, [0., 0., -1.], atol=1e-6):
        p.error('The confirmed beam grid currently requires radar direction [0,0,-1]')

    base, root, out = map(Path, (a.base_cache, a.root, a.output))
    _outside_source(base, out)
    _outside_source(root, out)
    if a.geometry_cache is not None:
        _outside_source(a.geometry_cache, out)
    with _cache_lock(out):
        return _prepare(a, sequence_map=sequence_map)


def _prepare(a, *, sequence_map=None):
    base, root, out = map(Path, (a.base_cache, a.root, a.output))
    direction = np.asarray(a.radar_direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    base_bytes = (base / 'index.json').read_bytes()
    base_index = json.loads(base_bytes)
    if (base_index.get('version') != 1 or base_index.get('geometry')
            or base_index.get('partial', False)):
        raise ValueError('Use the completed v1 point cache as --base-cache')
    config = grid_profile(a.grid_profile, a.origin)
    grid = SamplingGrid(config)
    encoder = SMPLGeometry(a.smpl_model, surface_points=a.surface_points)
    face_indices = np.asarray(encoder.face_indices, dtype=np.int64)
    regions = assign_faces_to_regions(encoder.template_vertices, encoder.faces, face_indices)
    if (regions['region_face_counts'] < 1).any():
        raise ValueError('Every surface region must contain at least one face')

    base_hash = hashlib.sha256(base_bytes).hexdigest()
    geometry_bytes = None
    geometry_hash = None
    geometry_metadata = None
    geometry_sequences = {}
    if a.geometry_cache is not None:
        geometry_bytes = (a.geometry_cache / 'index.json').read_bytes()
        geometry_index = json.loads(geometry_bytes)
        geometry_metadata = geometry_index.get('geometry') or {}
        geometry_sequences = geometry_index.get('sequences', {})
        if geometry_index.get('base_index_sha256') not in (None, base_hash):
            raise ValueError('Geometry cache does not reference this v1 base cache')
        if geometry_metadata.get('asset_sha256') != encoder.metadata['asset_sha256']:
            raise ValueError('Geometry cache uses a different SMPL asset')
        if int(geometry_metadata.get('surface_points', -1)) != a.surface_points:
            raise ValueError('Geometry cache uses a different surface-point count')
        stored_faces = geometry_metadata.get('face_indices')
        if stored_faces is None:
            stored_faces = (geometry_metadata.get('surface_sampling') or {}).get('face_indices')
        if stored_faces is None:
            raise ValueError('Geometry cache does not record its fixed face set')
        if list(stored_faces) != face_indices.tolist():
            raise ValueError('Geometry cache uses a different fixed face set')
        geometry_hash = hashlib.sha256(geometry_bytes).hexdigest()

    signature = _signature(version=VISIBILITY_VERSION, base_index_sha256=base_hash,
        geometry_index_sha256=geometry_hash, asset_sha256=encoder.metadata['asset_sha256'],
        surface_points=a.surface_points, face_indices=face_indices.tolist(),
        grid=asdict(config), radar_direction=direction.tolist(),
        supersample=a.supersample,
        occlusion_tolerance_m=a.occlusion_tolerance_mm / 1000.,
        region_method='nearest neutral-template face centroid')
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / 'index.json'
    selection = dict(limit_per_split=a.limit_per_split)
    if index_path.exists() and not a.overwrite:
        old = json.loads(index_path.read_text(encoding='utf-8'))
        if old.get('preparation_signature') != signature:
            raise ValueError('Existing output uses a different configuration; choose a new directory')
        if old.get('selection', dict(limit_per_split=None)) != selection:
            raise ValueError('Existing output used a different split selection; choose a new directory')
    regions_path = out / 'regions.npz'
    _write_npz(regions_path,
        face_region=regions['face_region'],
        region_face_indices=face_indices,
        region_face_counts=regions['region_face_counts'],
        region_neutral_face_area_m2=regions['region_neutral_face_area_m2'],
        signature=np.asarray(signature),
        asset_sha256=np.asarray(encoder.metadata['asset_sha256']))

    index = dict(
        version=VISIBILITY_VERSION, preparation_signature=signature,
        selection=selection, partial=a.limit_per_split is not None,
        base_cache_reference=os.path.relpath(base.resolve(), out.resolve()),
        base_index_sha256=base_hash,
        geometry_cache_reference=(os.path.relpath(a.geometry_cache.resolve(), out.resolve())
                                  if a.geometry_cache is not None else None),
        geometry_index_sha256=geometry_hash,
        source_root=str(root.resolve()),
        alignment_status=base_index.get('alignment_status'),
        base_radar_position_m=base_index.get('radar_position_m'),
        radar_position_m=list(config.origin_csv_m),
        radar_origin_note=('explicit --origin' if a.origin is not None else
            f'grid profile {a.grid_profile}: output-lattice origin, not a hardware calibration'),
        radar_direction=direction.tolist(),
        grid=asdict(config), grid_profile=a.grid_profile,
        regions=dict(file='regions.npz', surface_points=a.surface_points,
            assignment='nearest neutral-template face centroid',
            region_feature_names=list(REGION_FEATURE_NAMES),
            global_feature_names=list(GLOBAL_FEATURE_NAMES),
            region_feature_dim=len(REGION_FEATURE_NAMES),
            global_feature_dim=len(GLOBAL_FEATURE_NAMES)),
        sampling=dict(supersample=a.supersample,
            pixel_step_deg=config.angle_step_deg / a.supersample,
            occlusion_tolerance_m=a.occlusion_tolerance_mm / 1000.),
        preparation_runtime=dict(raster_backend=a.raster_backend,
            workers=getattr(sequence_map, 'workers', 1),
            native_cache_dir=(str(a.native_cache_dir.resolve())
                              if a.native_cache_dir is not None else None)),
        mesh=dict(asset=encoder.metadata['asset'],
            asset_sha256=encoder.metadata['asset_sha256'],
            geometry_version=encoder.geometry_version,
            vertex_count=len(encoder.template_vertices),
            face_count=len(encoder.faces)),
        reference=('Beam grid and CSV (r,b,e) convention follow '
            'references/SAMPLING_STRUCTURE_FINDINGS.md and references/Debug/scripts '
            '(DBF_1D, cp_dbf, get_3d_points, coordinate_system_transfer). '
            'The source pipeline detects in RD cells with CFAR/background memory and DBF; '
            'this cache only provides geometric visibility.'),
        not_modeled=('RF scattering/RCS, antenna pattern, 16-channel DBF, CFAR/background memory, '
            'Doppler, multipath, material, measurement noise, detection threshold and '
            'small-cluster/space filtering; no detection probability is produced'),
        splits={}, sequences={}, summary={})

    if a.raster_backend == 'native':
        from radar_diffusion.physics_visibility_native import native_build_info
        index['preparation_runtime'].update(native_build_info(a.native_cache_dir))

    tasks = []
    for split, names in base_index['splits'].items():
        selected = names[:a.limit_per_split] if a.limit_per_split is not None else names
        index['splits'][split] = selected
        tasks.extend((split, name) for name in selected)
    if len({name for _, name in tasks}) != len(tasks):
        raise ValueError('A sequence occurs more than once in selected splits')
    state = dict(arguments=a, base=base, root=root, out=out, encoder=encoder,
                 config=config, grid=grid, regions=regions, face_indices=face_indices,
                 base_index=base_index, geometry_sequences=geometry_sequences, signature=signature)
    results = (sequence_map(tasks, state) if sequence_map is not None else
               (_prepare_sequence(task, state) for task in tasks))
    for split, name, item in results:
        index['sequences'][name] = item

    for split, names in index['splits'].items():
        index['summary'][split] = dict(
            sequences=len(names),
            samples=sum(index['sequences'][n]['samples'] for n in names),
            frames=sum(index['sequences'][n]['frames'] for n in names),
            visibility_valid_frames=sum(index['sequences'][n]['visibility_valid_frames']
                                        for n in names))
    _json_write(index_path, index)
    print('Physics visibility cache:', index_path, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
