"""Count GT radial-speed shares from a prepared RD cache, without loading a model."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.prepare import _json_write, _outside_source
from radar_diffusion.rd_init import (RD_CACHE_VERSION, RD_DOPPLER_BINS, RD_TOTAL_CELLS, file_sha256)
from radar_diffusion.rd_speed_metrics import (DEFAULT_SPEED_EDGES, aggregate_gt_speed,
                                             gt_speed_distribution, speed_buckets, speed_metadata)


def analyze_sequence(path, edges):
    with np.load(path, allow_pickle=False) as z:
        centers = np.unique(z['centers'].astype(np.int64))
        eligible = z['gt_valid'][centers].astype(bool)
        selected = centers[eligible]
        offsets, cells, counts = z['gt_offsets'], z['gt_cells'], z['gt_counts']
        cell_columns = np.zeros((len(selected), RD_DOPPLER_BINS), dtype=np.int64)
        point_columns = np.zeros_like(cell_columns)
        for i, frame in enumerate(selected):
            lo, hi = offsets[frame:frame + 2]
            ids, n = cells[lo:hi].astype(np.int64), counts[lo:hi].astype(np.int64)
            if (np.any(ids < 0) or np.any(ids >= RD_TOTAL_CELLS) or np.any(n < 1)
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError(f'Invalid sparse GT cells/counts: {path}, frame {frame}')
            columns = ids % RD_DOPPLER_BINS
            cell_columns[i] = np.bincount(columns, minlength=RD_DOPPLER_BINS)
            np.add.at(point_columns[i], columns, n)
        result = gt_speed_distribution(cell_columns, point_columns, edges)
        raw = int(z['raw_valid_points'][selected].sum())
        out_of_bounds = int(z['out_of_bounds_points'][selected].sum())
        if result['gt_points'] != raw - out_of_bounds:
            raise ValueError(f'GT counts do not match in-bounds source points: {path}')
        result.update(accepted_centers=len(centers), skipped_invalid_gt_centers=int((~eligible).sum()),
                      missing_init_centers=int((~z['init_valid'][selected].astype(bool)).sum()),
                      raw_valid_points=raw, out_of_bounds_points=out_of_bounds)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rd-cache', type=Path, required=True)
    parser.add_argument('--split', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--speed-bin-edges', type=float, nargs='+', default=DEFAULT_SPEED_EDGES)
    parser.add_argument('--allow-partial-rd', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        speed_buckets(args.speed_bin_edges)
    except ValueError as error:
        parser.error(str(error))
    root = args.rd_cache.resolve()
    _outside_source(root, args.output.resolve())
    index = json.loads((root / 'index.json').read_text(encoding='utf-8'))
    if index.get('version') != RD_CACHE_VERSION:
        raise ValueError(f'Unsupported RD cache version: {index.get("version")!r}')
    if index.get('partial') and not args.allow_partial_rd:
        raise ValueError('Complete RD cache required unless --allow-partial-rd is explicit')
    report = speed_metadata(args.speed_bin_edges) | dict(
        rd_cache=str(root), preparation_signature=index['preparation_signature'], partial=bool(index.get('partial')),
        frame_selection='Each unique accepted center with valid GT once; no overlapping-clip repetition; '
                        'no requirement for a valid RD_init',
        point_basis='gt_counts: in-bounds measured XYZV rows before point-budget resampling',
        cell_basis='Binary occupied RD cells used by Stage 1; multiplicity is counted separately',
        macro_basis='Equal mean of per-sequence pooled fractions; zero-denominator sequences skipped',
        splits={})
    for split in dict.fromkeys(args.split):
        names = index.get('splits', {}).get(split, [])
        if not names:
            raise ValueError(f'No sequences in requested split: {split}')
        sequences, actions = {}, defaultdict(list)
        for name in names:
            record = index['sequences'][name]
            path = (root / record['file']).resolve()
            if root not in path.parents:
                raise ValueError(f'RD sequence path is outside the cache: {path}')
            if file_sha256(path) != record.get('sha256'):
                raise ValueError(f'RD sequence SHA256 mismatch: {path}')
            rec = analyze_sequence(path, args.speed_bin_edges)
            if rec['skipped_invalid_gt_centers'] and not args.allow_partial_rd:
                raise ValueError(f'Accepted centers are missing GT: {name}')
            sequences[name] = rec | dict(sha256=record['sha256'])
            match = re.search(r'_people\d+_(?:fast|slow)_(.+)_\d+$', Path(name).name)
            actions[match.group(1) if match else 'unknown'].append(rec)
        summary = aggregate_gt_speed(list(sequences.values()))
        for key in ('accepted_centers', 'skipped_invalid_gt_centers', 'missing_init_centers',
                    'raw_valid_points', 'out_of_bounds_points'):
            summary[key] = sum(x[key] for x in sequences.values())
        summary['by_action'] = {name: aggregate_gt_speed(rows) for name, rows in sorted(actions.items())}
        summary['per_sequence'] = sequences
        report['splits'][split] = summary
    _json_write(args.output.resolve(), report)
    for split, summary in report['splits'].items():
        print(json.dumps(dict(split=split, frames=summary['pooled']['frames'],
                              gt_points=summary['pooled']['gt_points'], gt_cells=summary['pooled']['gt_cells'],
                              buckets={name: {key: bucket[key] for key in (
                                  'gt_points', 'gt_cells', 'gt_point_fraction', 'gt_cell_fraction',
                                  'mean_gt_points', 'frame_presence_fraction')}
                                       for name, bucket in summary['pooled']['buckets'].items()
                                       if bucket['kind'] in ('partition', 'cumulative')}),
                         indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
