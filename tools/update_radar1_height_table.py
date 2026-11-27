"""Recover radar 1 CSV origins and maintain a sequence-to-height lookup table.

Usage on the data server:
    python tools/update_radar1_height_table.py --root /mnt/data/lzy/dataset_compact --write

The table describes the effective coordinate origin in pcdata_aligned.csv.
The physical distance from the mounting point to the floor requires a survey.
"""

import argparse
import csv
import math
import os
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


TABLE = 'radar1_height_lookup.csv'
SOURCE = Path('pointcloud/pcdata_aligned.csv')
METHOD = 'range_lattice_v1'
RANGE_STEP = 0.059765625
TOLERANCE_BINS = 0.0001
BLOCK_FRACTIONS = (0, .2, .4, .6, .8, .98)
ROWS_PER_BLOCK = 32
MIN_HEIGHT, MAX_HEIGHT = 1.7, 2.8
KNOWN_HEIGHTS = (2.404, 2.275, 2.1, 2.104, 1.975)
CANDIDATE_FIELDS = tuple(f'match_pct_at_{h:.3f}_m' for h in KNOWN_HEIGHTS)
FIELDS = (
    'sequence', 'capture_date_utc_plus_8', 'status', 'radar1_x_m', 'radar1_y_m',
    'radar1_z_m', 'coordinate_frame', 'sampled_frames', 'sampled_points',
    'distinct_xyz', 'populated_blocks', 'fit_a_z_m', 'fit_b_z_m', 'best_match_pct',
    'min_block_match_pct', 'alternate_match_pct', 'p95_range_residual_mm',
    *CANDIDATE_FIELDS, 'range_step_m', 'match_tolerance_mm', 'source_size_bytes',
    'source_mtime_ns', 'method', 'detail',
)


def discover(root):
    for base in (root, root / '1radar', root / '1radar' / 'dataset'):
        if not base.is_dir():
            continue
        for folder in sorted(base.iterdir()):
            if not folder.is_dir() or folder.name in {'1radar', 'dataset'}:
                continue
            if '_people' in folder.name or any((folder / sub).is_dir() for sub in ('pointcloud', 'smpl')):
                yield folder.relative_to(root).as_posix()


def read_block(stream, start, stop):
    stream.seek(start)
    if start:
        stream.readline()
    clouds = []
    parsed = malformed = 0
    for _ in range(ROWS_PER_BLOCK):
        if stream.tell() >= stop:
            break
        line = stream.readline().removeprefix(b'\xef\xbb\xbf').strip().rstrip(b',')
        if not line:
            continue
        fields = line.count(b',') + 1
        if (fields - 1) % 4:
            malformed += 1
            continue
        # Empty internal fields can otherwise be silently skipped by fromstring.
        values = np.fromstring(line, dtype=np.float64, sep=',')
        if len(values) != fields:
            malformed += 1
            continue
        parsed += 1
        points = values[1:].reshape(4, -1).T
        valid = np.isfinite(points).all(axis=1) & (points != 0).any(axis=1)
        clouds.append(points[valid, :3])
    return (np.concatenate(clouds) if clouds else np.empty((0, 3))), parsed, malformed


def fit_peaks(xyz):
    # Each point and integer distance bin implies one height above that point.
    # Vote with distinct points so duplicate outputs cannot dominate the fit.
    distinct = np.unique(xyz, axis=0)
    if len(distinct) > 3200:
        distinct = distinct[np.linspace(0, len(distinct) - 1, 3200, dtype=int)]
    if len(distinct) == 0:
        return []
    range_squared = (np.arange(1, 129) * RANGE_STEP) ** 2
    horizontal_squared = np.sum(distinct[:, :2] ** 2, axis=1)
    with np.errstate(invalid='ignore'):
        heights = distinct[:, 2, None] + np.sqrt(range_squared - horizontal_squared[:, None])
    heights = heights[(heights >= MIN_HEIGHT) & (heights <= MAX_HEIGHT)]
    buckets = np.rint(heights * 10000).astype(int)
    votes = np.bincount(buckets, minlength=28001)
    peaks = []
    for _ in range(5):
        bucket = int(votes.argmax())
        if votes[bucket] < 4:
            break
        peaks.append(round(float(np.median(heights[np.abs(buckets - bucket) <= 1])), 6))
        votes[max(0, bucket - 4):bucket + 5] = 0
    return peaks


def range_residual(xyz, height):
    radius_bins = np.sqrt(np.sum(xyz[:, :2] ** 2, axis=1) + (xyz[:, 2] - height) ** 2) / RANGE_STEP
    nearest_bin = np.rint(radius_bins)
    residual = np.abs(radius_bins - nearest_bin)
    residual[(nearest_bin < 1) | (nearest_bin > 128)] = np.inf
    return residual


def fraction_matching(xyz, height):
    return float(np.mean(range_residual(xyz, height) <= TOLERANCE_BINS)) if len(xyz) else 0.


def signature(path):
    try:
        file_stat = path.stat()
    except FileNotFoundError:
        return '', ''
    return str(file_stat.st_size), str(file_stat.st_mtime_ns)


def inspect(root, name, previous):
    path = root / name / SOURCE
    row = dict(sequence=name, coordinate_frame='radar1_aligned_csv', method=METHOD,
               range_step_m=RANGE_STEP, match_tolerance_mm=RANGE_STEP * TOLERANCE_BINS * 1000)
    try:
        size, mtime = signature(path)
        row.update(source_size_bytes=size, source_mtime_ns=mtime)
        old = previous.get(name)
        if old and old['status'] != 'read_error' and all(
            old[field] == str(row[field]) for field in ('source_size_bytes', 'source_mtime_ns', 'method')
        ):
            return old, True
        if not size:
            return dict(row, status='missing_radar1_csv'), False
        with path.open('rb', buffering=128 * 1024) as stream:
            timestamp = stream.readline().partition(b',')[0].removeprefix(b'\xef\xbb\xbf').strip()
            if timestamp:
                try:
                    date = datetime.fromtimestamp(float(timestamp), timezone(timedelta(hours=8)))
                    row['capture_date_utc_plus_8'] = date.date().isoformat()
                except (ValueError, OverflowError, OSError):
                    pass
            starts = [int(int(size) * fraction) for fraction in BLOCK_FRACTIONS]
            blocks = [read_block(stream, start, stop)
                      for start, stop in zip(starts, starts[1:] + [int(size)])]
        if signature(path) != (size, mtime):
            return dict(row, status='read_error', detail='Source changed during read'), False
    except (OSError, ValueError) as error:
        return dict(row, status='read_error', detail=str(error)), False

    xyz_blocks = [points for points, _, _ in blocks]
    xyz = np.concatenate(xyz_blocks)
    populated = [points for points in xyz_blocks if len(points)]
    bad = sum(malformed for _, _, malformed in blocks)
    row.update(sampled_frames=sum(count for _, count, _ in blocks), sampled_points=len(xyz),
               distinct_xyz=len(np.unique(xyz, axis=0)), populated_blocks=len(populated))
    if not len(xyz):
        return dict(row, status='insufficient_evidence', detail='No valid sampled points'), False

    # Each interleaved half independently recovers the origin. Check every
    # sampled block separately so an alignment change can invalidate the row.
    peaks_a = fit_peaks(np.concatenate(xyz_blocks[::2]))
    peaks_b = fit_peaks(np.concatenate(xyz_blocks[1::2]))
    candidates = set(KNOWN_HEIGHTS).union(peaks_a, peaks_b)
    scores = {height: fraction_matching(xyz, height) for height in candidates}
    best = max(scores, key=lambda height: (scores[height], -height))
    millimeter_height = round(best, 3)
    if fraction_matching(xyz, millimeter_height) >= scores[best] - .0001:
        best = millimeter_height
    support = fraction_matching(xyz, best)
    alternate = max((score for height, score in scores.items() if abs(height - best) > .00015), default=0.)
    min_block = min(fraction_matching(points, best) for points in populated)
    p95_bins = np.quantile(range_residual(xyz, best), .95, method='higher')
    for field, height in zip(CANDIDATE_FIELDS, KNOWN_HEIGHTS):
        row[field] = f'{100 * scores[height]:.4f}'
    peak_a = peaks_a[0] if peaks_a else None
    peak_b = peaks_b[0] if peaks_b else None
    row.update(fit_a_z_m=peak_a, fit_b_z_m=peak_b, best_match_pct=f'{100 * support:.4f}',
               min_block_match_pct=f'{100 * min_block:.4f}', alternate_match_pct=f'{100 * alternate:.4f}',
               p95_range_residual_mm=f'{p95_bins * RANGE_STEP * 1000:.6f}' if math.isfinite(p95_bins) else '')
    reasons = []
    if row['distinct_xyz'] < 100 or len(populated) < 4:
        reasons.append('Too few distinct points or populated blocks')
    if peak_a is None or peak_b is None or max(abs(peak_a - best), abs(peak_b - best)) > .0001:
        reasons.append('Independent fits disagree or are missing')
    if min_block < .99 or support - alternate < .9:
        reasons.append('Insufficient or ambiguous range-grid agreement')
    if bad:
        reasons.append(f'{bad} malformed sampled rows')
    if reasons:
        return dict(row, status='insufficient_evidence', detail=' | '.join(reasons)), False
    return dict(row, status='verified_csv_origin', radar1_x_m=0, radar1_y_m=0, radar1_z_m=best), False


def load_previous(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f'Unexpected lookup table schema in {path}. Use --rescan to rebuild it.')
        return {row['sequence']: row for row in reader}


def write_table(path, rows, before):
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.stem}-', suffix='.tmp')
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        if signature(path) != before:
            raise RuntimeError(f'{path} changed during the update. Retry against the latest table.')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path, help='Path to dataset_compact')
    parser.add_argument('--write', action='store_true', help=f'Write {TABLE} in the dataset root')
    parser.add_argument('--rescan', action='store_true', help='Recompute the sampled checks for every sequence')
    parser.add_argument('--jobs', type=int, default=8, help='Concurrent sequence readers')
    args = parser.parse_args()
    if args.jobs < 1 or not args.root.is_dir():
        parser.error('--jobs must be positive and --root must be a directory')
    names = sorted(discover(args.root))
    if not names:
        parser.error(f'No sequences found under {args.root}')
    path = args.root / TABLE
    before = signature(path)
    previous = load_previous(path) if before[0] and not args.rescan else {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda name: inspect(args.root, name, previous), names))
    rows = [row for row, _ in results]
    reused = sum(reused for _, reused in results)
    counts = Counter(str(row.get('radar1_z_m') or row['status']) for row in rows)
    changed = reused != len(rows) or len(previous) != len(rows)
    if args.write and changed:
        write_table(path, rows, before)
    print(f'{len(rows)} sequences, {reused} reused, {len(rows) - reused} checked')
    for label, count in sorted(counts.items()):
        print(f'{label}: {count}')
    for row in rows:
        if row['status'] != 'verified_csv_origin':
            print(f"{row['sequence']}: {row['status']} {row.get('detail', '')}")
    if args.write:
        print(f'{"Updated" if changed else "Current"}: {path}')


if __name__ == '__main__':
    main()
