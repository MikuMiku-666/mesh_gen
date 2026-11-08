"""Validated, train-normalized references to independent visibility evidence."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from .physics_visibility import VISIBILITY_VERSION, REGION_FEATURE_NAMES, GLOBAL_FEATURE_NAMES
from .prepare import _json_write, _outside_source


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_visibility(path, point_path, signature, regions):
    with np.load(path, allow_pickle=False) as z:
        values = {k: z[k] for k in ('region_features', 'global_features', 'visibility_valid')}
        assert_keys = ('frame_indices', 'timestamps', 'centers', 'label_valid')
        with np.load(point_path, allow_pickle=False) as b:
            for k in assert_keys:
                if z[k].dtype != b[k].dtype or not np.array_equal(z[k], b[k], equal_nan=True):
                    raise ValueError(f'{path}: physics/base alignment mismatch: {k}')
            T = len(b['frame_indices'])
            centers = b['centers']
        if str(z['signature']) != signature:
            raise ValueError(f'{path}: physics signature mismatch')
    for k, shape, dtype in (
        ('region_features', (T, regions, 13), np.float32),
        ('global_features', (T, 8), np.float32),
        ('visibility_valid', (T,), np.bool_),
    ):
        if values[k].shape != shape or values[k].dtype != dtype or not np.isfinite(values[k]).all():
            raise ValueError(f'{path}: invalid physics array {k}')
    if not values['visibility_valid'][centers].all():
        raise ValueError(f'{path}: missing visibility at accepted center')
    return values, centers


def prepare_training_cache(cache, physics_cache, output):
    cache, physics_cache, output = map(Path, (cache, physics_cache, output))
    _outside_source(cache, output)
    _outside_source(physics_cache, output)
    source = json.loads((cache/'index.json').read_text(encoding='utf-8'))
    physical = json.loads((physics_cache/'index.json').read_text(encoding='utf-8'))
    geo = source.get('geometry', {})
    if source.get('partial') or physical.get('partial'):
        raise ValueError('Physics training requires complete geometry and visibility caches')
    if geo.get('surface_dim') != 22 or physical.get('version') != VISIBILITY_VERSION:
        raise ValueError('Requires 22D geometry and current human_visibility_v2 cache')
    if physical.get('geometry_index_sha256') != digest(cache/'index.json'):
        raise ValueError('Visibility must reference this exact geometry cache')
    if physical['base_index_sha256'] != source.get('base_index_sha256'):
        raise ValueError('Physics and geometry base hashes differ')
    if physical['splits'] != source['splits']:
        raise ValueError('Physics and geometry splits differ')
    if (physical['regions']['region_feature_names'] != list(REGION_FEATURE_NAMES)
            or physical['regions']['global_feature_names'] != list(GLOBAL_FEATURE_NAMES)):
        raise ValueError('Physics feature order differs')
    K = geo['surface_points']
    anchors = geo.get('face_indices', (geo.get('surface_sampling') or {}).get('face_indices'))
    with np.load(physics_cache/physical['regions']['file'], allow_pickle=False) as r:
        F = len(r['face_region'])
        for key, shape, dtype in (
            ('face_region', (F,), np.int32),
            ('region_face_indices', (K,), np.int64),
            ('region_face_counts', (K,), np.int64),
            ('region_neutral_face_area_m2', (K,), np.float64),
        ):
            if r[key].shape != shape or r[key].dtype != dtype or not np.isfinite(r[key]).all():
                raise ValueError(f'Invalid physics region dtype/shape: {key}')
        if (not ((r['face_region'] >= 0) & (r['face_region'] < K)).all()
                or not np.array_equal(np.bincount(r['face_region'], minlength=K),r['region_face_counts'])
                or (r['region_face_indices'] < 0).any() or (r['region_face_indices'] >= F).any()
                or not np.array_equal(r['face_region'][r['region_face_indices']], np.arange(K))):
            raise ValueError('Invalid physics region partition')
        if (not np.array_equal(r['region_face_indices'], anchors)
                or str(r['signature']) != physical['preparation_signature']
                or str(r['asset_sha256']) != geo['asset_sha256']
                or (r['region_face_counts'] < 1).any()):
            raise ValueError('Physics region identity/asset mismatch')
    if physical['regions']['surface_points'] != K:
        raise ValueError('Physics and geometry region counts differ')
    if physical['base_radar_position_m'] != source['radar_position_m']:
        raise ValueError('Physics base radar origin differs from geometry condition')
    sums = [np.zeros(13), np.zeros(8)]
    squares = [np.zeros(13), np.zeros(8)]
    counts = [0, 0]
    index = dict(source)
    index['version'] = 4
    index['geometry_cache_reference'] = os.path.relpath(cache.resolve(), output.resolve()).replace('\\','/')
    index['sequences'] = {}
    for name, item in source['sequences'].items():
        item = dict(item)
        point_path = cache/item['file']
        visibility_path = physics_cache/physical['sequences'][name]['file']
        arrays, centers = checked_visibility(
            visibility_path, point_path, physical['preparation_signature'], K)
        if name in source['splits']['train']:
            for i, key in enumerate(('region_features', 'global_features')):
                x = arrays[key][centers].reshape(-1, (13,8)[i]).astype(np.float64)
                sums[i] += x.sum(0)
                squares[i] += (x*x).sum(0)
                counts[i] += len(x)
        for key in ('file', 'geometry_file'):
            item[key] = os.path.relpath((cache/item[key]).resolve(), output.resolve()).replace('\\','/')
        item['physics_file'] = os.path.relpath(visibility_path.resolve(), output.resolve()).replace('\\','/')
        item['physics_sha256'] = digest(visibility_path)
        index['sequences'][name] = item
    if min(counts) < 1:
        raise ValueError('No valid training centers for physics normalization')
    normalization = {'fit_split':'train', 'sampling':'accepted train centers; regions pooled'}
    for i, prefix in enumerate(('region', 'global')):
        mean = sums[i]/counts[i]
        scale = np.sqrt(np.maximum(squares[i]/counts[i]-mean*mean, 0))
        scale = np.where(scale < 1e-6, 1., scale)
        normalization[prefix+'_mean'] = mean.tolist()
        normalization[prefix+'_scale'] = scale.tolist()
    index['physics'] = dict(version=VISIBILITY_VERSION,
        cache_reference=os.path.relpath(physics_cache.resolve(), output.resolve()).replace('\\','/'),
        index_sha256=digest(physics_cache/'index.json'),
        preparation_signature=physical['preparation_signature'],
        geometry_index_sha256=digest(cache/'index.json'),
        base_index_sha256=physical['base_index_sha256'],
        radar_position_m=physical['radar_position_m'],
        base_radar_position_m=physical['base_radar_position_m'],
        grid=physical['grid'], sampling=physical['sampling'],
        region_feature_names=list(REGION_FEATURE_NAMES), global_feature_names=list(GLOBAL_FEATURE_NAMES),
        normalization=normalization)
    # These references originally were relative to the old geometry-cache root.
    if source.get('base_cache_reference'):
        index['base_cache_reference'] = os.path.relpath(
            (cache/source['base_cache_reference']).resolve(), output.resolve()).replace('\\','/')
    index['feature_version'] = source['feature_version']+'+'+VISIBILITY_VERSION
    index['preparation_signature'] = hashlib.sha256(json.dumps(
        dict(geometry=digest(cache/'index.json'), physics=index['physics']), sort_keys=True).encode()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'index.json').exists():
        old = json.loads((output/'index.json').read_text())
        if old != index:
            raise ValueError('Output already holds another training cache; choose a new directory')
    _json_write(output/'index.json', index)
    return index
