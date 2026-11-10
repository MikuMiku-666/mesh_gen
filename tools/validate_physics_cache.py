"""Validate every sequence in an independent visibility cache without reading GT."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.geometry import load_projected_geometry
from radar_diffusion.physics_visibility import (
    GLOBAL_FEATURE_NAMES, REGION_FEATURE_NAMES, VISIBILITY_VERSION,
)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(root, *, complete=False, verify_source=False):
    root = Path(root)
    index = json.loads((root / 'index.json').read_text(encoding='utf-8'))
    require(index['version'] == VISIBILITY_VERSION, 'Unsupported visibility version')
    require(index['regions']['region_feature_names'] == list(REGION_FEATURE_NAMES),
            'Region feature order differs')
    require(index['regions']['global_feature_names'] == list(GLOBAL_FEATURE_NAMES),
            'Global feature order differs')
    count = index['regions']['surface_points']
    base = (root / index['base_cache_reference']).resolve()
    base_index = json.loads((base / 'index.json').read_text(encoding='utf-8'))
    require(digest(base / 'index.json') == index['base_index_sha256'], 'Base index changed')
    require(not base_index.get('partial', False), 'Partial base cache')
    if index.get('geometry_cache_reference'):
        geometry = root / index['geometry_cache_reference'] / 'index.json'
        require(digest(geometry) == index['geometry_index_sha256'], 'Geometry index changed')
    limit = index['selection']['limit_per_split']
    require(index['partial'] == (limit is not None), 'Inconsistent partial selection')
    require(not complete or not index['partial'], 'A complete cache is required')
    require(set(index['splits']) == set(base_index['splits']), 'Split set differs from base')
    names = [name for group in index['splits'].values() for name in group]
    require(len(names) == len(set(names)), 'Sequence belongs to multiple splits')
    require(set(names) == set(index['sequences']), 'Sequence index differs from splits')
    with np.load(root / index['regions']['file'], allow_pickle=False) as regions:
        faces = index['mesh']['face_count']
        for key, dtype, shape in (
            ('face_region', 'int32', (faces,)),
            ('region_face_indices', 'int64', (count,)),
            ('region_face_counts', 'int64', (count,)),
            ('region_neutral_face_area_m2', 'float64', (count,)),
        ):
            require(regions[key].dtype == np.dtype(dtype) and regions[key].shape == shape,
                    f'Invalid region array: {key}')
        require(str(regions['signature']) == index['preparation_signature'], 'Region signature')
        require(str(regions['asset_sha256']) == index['mesh']['asset_sha256'], 'Region asset')
        require(((regions['face_region'] >= 0) & (regions['face_region'] < count)).all(),
                'Region IDs out of range')
        require((regions['region_face_counts'] >= 1).all(), 'Empty region')
        require(np.array_equal(np.bincount(regions['face_region'], minlength=count),
                               regions['region_face_counts']), 'Region counts differ')
        require(np.array_equal(regions['face_region'][regions['region_face_indices']],
                               np.arange(count)), 'Anchor region order differs')
        require(np.isfinite(regions['region_neutral_face_area_m2']).all(), 'Nonfinite area')
    rows = []
    for split, selected in index['splits'].items():
        expected = base_index['splits'][split]
        if limit is not None:
            expected = expected[:limit]
        require(selected == expected, f'{split}: selection differs from base')
        totals = dict(sequences=len(selected), samples=0, frames=0, visibility_valid_frames=0)
        for name in selected:
            item = index['sequences'][name]
            frames, samples = item['frames'], item['samples']
            with np.load(root / item['file'], allow_pickle=False) as data:
                for key, dtype, shape in (
                    ('region_features', 'float32', (frames, count, 13)),
                    ('global_features', 'float32', (frames, 8)),
                    ('visibility_valid', 'bool', (frames,)),
                    ('frame_indices', 'int64', (frames,)),
                    ('timestamps', 'float64', (frames,)),
                    ('label_valid', 'bool', (frames,)),
                    ('centers', 'int64', (samples,)),
                ):
                    require(data[key].dtype == np.dtype(dtype) and data[key].shape == shape,
                            f'{name}: invalid {key}')
                require(str(data['signature']) == index['preparation_signature'], name + ': signature')
                require(str(data['smpl_sha256']) == item['smpl_sha256'], name + ': SMPL signature')
                if verify_source:
                    source = Path(index['source_root']) / name / 'smpl/smpl.json'
                    require(digest(source) == item['smpl_sha256'], name + ': source changed')
                    document = json.loads(source.read_text(encoding='utf-8-sig'))
                    load_projected_geometry(source, document, index['mesh']['asset_sha256'])
                with np.load(base / base_index['sequences'][name]['file'], allow_pickle=False) as reference:
                    for key in ('frame_indices', 'timestamps', 'centers', 'label_valid'):
                        require(np.array_equal(data[key], reference[key], equal_nan=True),
                                f'{name}: alignment differs: {key}')
                region, global_ = data['region_features'], data['global_features']
                valid, centers = data['visibility_valid'], data['centers']
                require(np.isfinite(region).all() and np.isfinite(global_).all(), name + ': nonfinite')
                require(((centers >= 0) & (centers < frames)).all(), name + ': centers out of range')
                require(valid[centers].all() and data['label_valid'][centers].all(), name + ': invalid center')
                require(np.isfinite(data['timestamps'][centers]).all(), name + ': center time')
                require(valid.any() and (global_[valid, 1] > 0).any(), name + ': no visible frames')
                require(int(valid.sum()) == item['visibility_valid_frames'], name + ': valid count')
                require(int(data['label_valid'].sum()) == item['label_valid_frames'], name + ': label count')
                for region_column, global_column in ((1, 1), (2, 2), (6, 3)):
                    require(np.allclose(region[:, :, region_column].sum(axis=1),
                                        global_[:, global_column], atol=1e-5, rtol=1e-5),
                            name + ': region/global sum differs')
                require(((region[:, :, 0] >= 0) & (region[:, :, 0] <= 1)).all(), name + ': fraction')
                row = dict(split=split, sequence=name, frames=frames, samples=samples,
                           valid_frames=int(valid.sum()),
                           visible_area_mean_m2=float(global_[valid, 1].mean()),
                           anchor_visible_fraction_mean=float(global_[valid, 6].mean()))
                rows.append(row)
                print(json.dumps(row), flush=True)
                totals['samples'] += samples
                totals['frames'] += frames
                totals['visibility_valid_frames'] += int(valid.sum())
        require(totals == index['summary'][split], split + ': summary differs')
    return dict(status='passed', cache=str(root.resolve()), version=index['version'],
                partial=index['partial'], supersample=index['sampling']['supersample'],
                summary=index['summary'], sequences=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--verify-source', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args(argv)
    report = validate(args.cache, complete=args.require_complete, verify_source=args.verify_source)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print('PASS:', args.cache, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
