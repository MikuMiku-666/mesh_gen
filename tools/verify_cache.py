"""Read-only full cache verification; writes a report outside the source roots.

Checks every cache against its SMPL labels, recalculates train-only statistics,
and compares selected complete CSV files using independent channel slicing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import smpl_features, valid_centers


def verify_one(name, split, cache, source, index, check_csv):
    problems, notes = [], []
    item = index['sequences'][name]
    with np.load(BytesIO((cache/item['file']).read_bytes()), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    t, centers, off = d['timestamps'], d['centers'], d['offsets']
    f, attrs, th = d['features'], d['attributes'], d['translations']
    def require(condition, message):
        if not condition:
            problems.append(message)
    require(f.shape == (item['frames'], index['feature_dim']), 'feature shape')
    require(th.shape == (len(f), 3), 'translation shape')
    require(attrs.ndim == 2 and attrs.shape[1] == 4, 'XYZV attribute shape')
    require(len(off) == len(f)+1 and off[0] == 0 and off[-1] == len(attrs)
            and (np.diff(off) >= 0).all(), 'offset shape/range')
    for key in ('features', 'attributes', 'translations'):
        require(np.isfinite(d[key]).all(), f'nonfinite {key}')
    require(np.isfinite(t[d['radar_valid']]).all(), 'nonfinite valid timestamps')
    require(len(centers) == item['samples'] and (np.diff(centers) > 0).all(), 'center count/order')
    require(str(d['signature']) == index['preparation_signature'], 'signature mismatch')
    counts = np.diff(off)[centers]
    require(int(counts.max(initial=0)) == item['max_points'], 'max count metadata')
    require(int((counts == 0).sum()) == item['zero_point_samples'], 'empty count metadata')
    require(int((~d['label_valid']).sum()) == item['label_invalid_frames'], 'invalid label metadata')
    require(int((~d['radar_valid']).sum()) == item['radar_invalid_frames'], 'invalid radar metadata')
    for rel, saved in json.loads(str(d['source_stat'])).items():
        stat = (source/rel.replace('\\', '/')).stat()
        require(stat.st_size == saved[0], f'source size changed: {rel}')
        # SSHFS/Windows can round Linux timestamps; report rather than confuse
        # sub-millisecond precision differences with content changes.
        if abs(stat.st_mtime_ns-saved[1]) > 1_000_000:
            notes.append(f'source mtime differs: {rel}')
    frames = json.loads((source/name/'smpl/smpl.json').read_text(encoding='utf-8-sig'))['frames']
    require(len(frames) == len(f), 'source SMPL frame count')
    regenerated, translations, valid, identity, frame_ids = smpl_features(
        frames, t, index['radar_position_m'], index['max_gap_seconds'])
    require(np.array_equal(valid, d['label_valid']), 'source label-valid mask')
    require(np.array_equal(frame_ids, d['frame_indices']), 'source frame indices')
    require(np.array_equal(translations, th), 'source SMPL Th')
    feature_error = float(np.max(np.abs(regenerated-f), initial=0))
    require(np.allclose(regenerated, f, atol=2e-5, rtol=2e-5), 'SMPL condition features differ')
    expected = valid_centers(valid, identity, frame_ids, t, d['radar_valid'],
                             index['window'], index['max_gap_seconds'])
    require(np.array_equal(centers, expected), 'window eligibility differs from source labels/time/identity')
    # Independently verify frame identifiers and root translation directly from JSON.
    for i in centers:
        persons = frames[int(i)]['persons']
        require(len(persons) == 1, f'not one person at {i}')
        if len(persons) == 1:
            require(np.array_equal(np.asarray(persons[0]['Th'], np.float32).reshape(3), th[i]),
                    f'raw root translation differs at {i}')
    csv_rows = 0
    if check_csv:
        with (source/name/'pointcloud/pcdata_aligned.csv').open(
                encoding='utf-8-sig', newline='', buffering=1024*1024) as stream:
            for i, row in enumerate(csv.reader(stream)):
                csv_rows += 1
                while row and not row[-1].strip():
                    row.pop()
                try:
                    v = np.asarray(row, np.float64)
                    if len(v) < 1 or (len(v)-1) % 4 or not np.isfinite(v).all():
                        raise ValueError('invalid row')
                    n = (len(v)-1)//4
                    paired = np.stack([v[1+k*n:1+(k+1)*n] for k in range(4)], axis=1).astype(np.float32)
                    require(bool(d['radar_valid'][i]), f'valid source row marked invalid {i}')
                    require(t[i] == v[0], f'CSV timestamp differs at {i}')
                    require(np.array_equal(paired, attrs[off[i]:off[i+1]]), f'CSV XYZV differs at {i}')
                except (ValueError, OverflowError):
                    require(not bool(d['radar_valid'][i]), f'invalid source row not marked invalid {i}')
        require(csv_rows == len(f), 'CSV row count')
    aggregate = None
    if split == 'train' and len(centers):
        used = np.zeros(len(f), bool)
        half = index['window']//2
        for i in centers:
            used[i-half:i+half+1] = True
        feature = f[used].astype(np.float64)
        square, elements = 0., 0
        for i in centers:
            rel = attrs[off[i]:off[i+1], :3].astype(np.float64)-th[i]
            square += float(np.square(rel).sum())
            elements += rel.size
        aggregate = (len(feature), feature.sum(0), np.square(feature).sum(0), square, elements)
    max_i = int(centers[int(counts.argmax())]) if len(counts) else None
    result = dict(sequence=name, split=split, frames=len(f), samples=len(centers),
                  points=len(attrs), max_points=int(counts.max(initial=0)),
                  max_point_frame=max_i, smpl_feature_max_absolute_error=feature_error,
                  independent_csv_rows_checked=csv_rows, errors=problems, notes=notes)
    if max_i is not None:
        p = attrs[off[max_i]:off[max_i+1]]
        result['max_frame_xyz_min'] = p[:, :3].min(0).tolist() if len(p) else []
        result['max_frame_xyz_max'] = p[:, :3].max(0).tolist() if len(p) else []
    return result, aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    for source in (args.cache.resolve(), args.source.resolve()):
        if args.output.resolve() == source or source in args.output.resolve().parents:
            parser.error('Report must be outside both read-only input roots')
    before = (args.cache/'index.json').read_bytes()
    index = json.loads(before)
    split_bytes = args.split.read_bytes()
    split = json.loads(split_bytes.decode('utf-8-sig'))
    errors = []
    if index['split_manifest_sha256'] != hashlib.sha256(split_bytes).hexdigest():
        errors.append('split manifest bytes/hash mismatch')
    if index['split_manifest'] != split or index['splits'] != split['splits']:
        errors.append('split manifest semantic mismatch')
    names = [n for group in index['splits'].values() for n in group]
    if len(names) != len(set(names)):
        errors.append('sequence leakage across splits')
    people = {k: {split['sequence_metadata'][n]['subject'] for n in v} for k,v in index['splits'].items()}
    for a in people:
        for b in people:
            if a < b and people[a] & people[b]:
                errors.append(f'identity leakage {a}/{b}')
    samples = {v[0] for v in index['splits'].values() if v}
    samples.update(sorted(names, key=lambda n: index['sequences'][n]['max_points'], reverse=True)[:2])
    samples.add(max(names, key=lambda n: index['sequences'][n]['label_invalid_frames']))
    results, aggregates = {}, {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        jobs = {executor.submit(verify_one, n, k, args.cache, args.source, index, n in samples): n
                for k, group in index['splits'].items() for n in group}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                item, aggregate = job.result()
                results[name] = item
                if aggregate is not None:
                    aggregates[name] = aggregate
                if item['errors']:
                    errors.extend(f'{name}: {e}' for e in item['errors'])
            except Exception as exc:
                errors.append(f'{name}: {type(exc).__name__}: {exc}')
            if len(results) % 10 == 0 or name in samples:
                print(f'Checked {len(results)}/{len(names)}; errors={len(errors)}; last={name}', flush=True)
    # Sum in original train order to match the cache builder's numeric ordering.
    total, sums, squares, xyz_square, elements = 0, np.zeros(index['feature_dim']), np.zeros(index['feature_dim']), 0., 0
    for n in index['splits']['train']:
        if n not in aggregates:
            continue
        number, s, ss, x, e = aggregates[n]
        total += number; sums += s; squares += ss; xyz_square += x; elements += e
    normalizer = {}
    if total and elements:
        mean = sums/total
        scale = np.sqrt(np.maximum(squares/total-mean*mean, 0))
        scale[scale < 1e-4] = 1.
        xyz_scale = max(float(np.sqrt(xyz_square/elements)), 1e-4)
        norm = index['normalization']
        normalizer = dict(feature_mean_max_abs_error=float(np.max(np.abs(mean-norm['feature_mean']))),
                          feature_scale_max_abs_error=float(np.max(np.abs(scale-norm['feature_scale']))),
                          xyz_scale_recomputed=xyz_scale, xyz_scale_cached=norm['xyz_scale'],
                          feature_frames_used=total, xyz_elements_used=elements)
        if not (np.allclose(mean, norm['feature_mean'], atol=1e-7, rtol=1e-7)
                and np.allclose(scale, norm['feature_scale'], atol=1e-7, rtol=1e-7)
                and np.isclose(xyz_scale, norm['xyz_scale'], atol=1e-10, rtol=1e-10)):
            errors.append('train-only normalization mismatch')
    else:
        errors.append('normalization could not be recalculated')
    actual_max = max((results[n]['max_points'] for n in index['splits']['train'] if n in results), default=0)
    if actual_max != index['max_points']:
        errors.append('training point-count cap mismatch')
    if before != (args.cache/'index.json').read_bytes():
        errors.append('index changed while verification was running')
    report = dict(cache=str(args.cache), source=str(args.source), complete=not index['partial'],
                  sequences_expected=len(names), sequences_checked=len(results),
                  independent_full_csv_sequences=sorted(samples),
                  summary=index['summary'], normalization=normalizer, errors=errors,
                  passed=not errors and len(results)==len(names),
                  limitations=['Row-order numerical agreement cannot establish physical time alignment.',
                               'Geometric coordinate calibration was not validated by mesh overlays.'],
                  sequences=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='sequences'}, ensure_ascii=False, indent=2), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
