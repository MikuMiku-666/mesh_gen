#!/usr/bin/env python3
"""Same-weight V6 XYZV versus V=0 on one shared, metric-finite cohort.

The residual gap includes XYZ, counts and temporal/distribution mismatch. A
gap reduction is a sensitivity diagnostic, not an additive causal attribution.
"""
import argparse
import csv
import json
from pathlib import Path

from compare_v6_synthetic_eval import METRICS, load_frames, mean

SETS = ('pred_s20261112', 'pred_s20261113', 'pred_s20261114', 'gt_s20261112')


def read_coverage(directory):
    with (directory / 'coverage.csv').open(encoding='utf-8-sig', newline='') as handle:
        return {r['sequence']: r for r in csv.DictReader(handle)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--ablation', type=Path, required=True)
    p.add_argument('--gt-dir', type=Path, required=True)
    p.add_argument('--cache-index', type=Path, required=True)
    args = p.parse_args()
    directories = {'real_v': args.gt_dir, 'real_v0': args.ablation / 'real_v0'}
    for name in SETS:
        directories[name + '_v'] = args.root / 'evaluation' / name
        directories[name + '_v0'] = args.ablation / name
    reports = {k: json.loads((d / 'summary.json').read_text(encoding='utf-8'))['metadata']
               for k, d in directories.items()}
    reference = reports['real_v']
    for key, meta in reports.items():
        expected = 'zero' if key.endswith('_v0') else 'original'
        if meta.get('input_velocity_mode', 'original') != expected:
            raise ValueError(f'{key}: incorrect velocity mode')
        if (meta['checkpoint'] != reference['checkpoint'] or
                meta['checkpoint_epoch'] != reference['checkpoint_epoch'] or
                meta['training_config'] != reference['training_config'] or
                meta['amp_effective'] != reference['amp_effective']):
            raise ValueError(f'{key}: checkpoint/config/precision mismatch')
    frames = {k: load_frames(d) for k, d in directories.items()}
    coverage = {k: read_coverage(d) for k, d in directories.items()}
    for raw, zero in [('real_v', 'real_v0')] + [(s + '_v', s + '_v0') for s in SETS]:
        # Zeroing happens after preprocessing: selected frames/counts must agree.
        raw_keys = {k for k in frames[raw] if k[0] in coverage[zero]}
        if raw_keys != set(frames[zero]):
            raise ValueError(f'{zero}: evaluated frame coverage changed')
        for key in raw_keys:
            if frames[raw][key]['valid_points'] != frames[zero][key]['valid_points']:
                raise ValueError(f'{zero}: FPS point count changed at {key}')
        for seq, row in coverage[zero].items():
            if row['fps_source'] != coverage[raw][seq]['fps_source']:
                raise ValueError(f'{zero}: FPS source changed at {seq}')
            if raw != 'real_v' and row['fps_source'] != 'in_memory_fallback':
                raise ValueError(f'{zero}: synthetic run used an FPS cache')
    common = set.intersection(*(set(rows) for rows in frames.values()))
    index = json.loads(args.cache_index.read_text(encoding='utf-8'))
    groups = {'all': common, **{s: {k for k in common if k[0] in index['splits'][s]}
                              for s in ('val', 'test')}}
    result = {'interpretation': __doc__, 'groups': {},
              'evaluated_frames': {k: len(v) for k, v in frames.items()},
              'coverage': coverage}
    for group, keys in groups.items():
        if not keys:
            raise ValueError(f'No shared frames for {group}')
        rows = []
        per_sequence = []
        for metric, label in METRICS:
            valid = sorted(k for k in keys if all(metric in f[k] for f in frames.values()))
            for name in SETS:
                for sequence in [None] + sorted({k[0] for k in valid}):
                    chosen = valid if sequence is None else [k for k in valid if k[0] == sequence]
                    if not chosen:
                        continue
                    means = {col: mean(frames[col][k][metric] for k in chosen)
                             for col in ('real_v', 'real_v0', name + '_v', name + '_v0')}
                    full_gap = means[name + '_v'] - means['real_v']
                    zero_gap = means[name + '_v0'] - means['real_v0']
                    row = dict(set=name, metric=metric, frames=len(chosen), **means,
                               gap_v=full_gap, gap_v0=zero_gap,
                               gap_reduction=full_gap-zero_gap)
                    if sequence is None:
                        seqs = sorted({k[0] for k in chosen})
                        for suffix, real_col in (('v', 'real_v'), ('v0', 'real_v0')):
                            row['sequence_macro_gap_' + suffix] = mean(
                                mean(frames[name + '_' + suffix][k][metric] - frames[real_col][k][metric]
                                     for k in chosen if k[0] == seq) for seq in seqs)
                        rows.append(row)
                    else:
                        per_sequence.append(dict(sequence=sequence, **row))
        result['groups'][group] = dict(common_frames=len(keys), metrics=rows, per_sequence=per_sequence)
        lines = [f'# V6 velocity ablation: {group}', '',
                 '| metric | set | real V | synthetic V | real V=0 | synthetic V=0 | gap V | gap V=0 | gap reduction |',
                 '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            values = [r[c] for c in ('real_v', r['set']+'_v', 'real_v0', r['set']+'_v0',
                                     'gap_v', 'gap_v0', 'gap_reduction')]
            lines.append(f"| {r['metric']} | {r['set']} | " + ' | '.join(f'{v:.3f}' for v in values) + ' |')
        lines += ['', f'Shared frames: {len(keys)}. Metrics use finite rows shared by every run.',
                  'Positive gap reduction: zeroing V reduced the synthetic/real gap. Residual includes XYZ/count/temporal mismatch.',
                  'Same-weight masking can shift both inputs out of distribution; this is not a retrained XYZ-only model.',
                  'JSON includes sequence-macro gaps, per-sequence metrics, frame counts and coverage.']
        (args.ablation / f'comparison_{group}.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    (args.ablation / 'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(args.ablation / 'comparison_test.md')


if __name__ == '__main__':
    main()
