"""Validate set-level radar metrics on synthetic cohorts, or inspect saved reports.

Synthetic mode builds cohorts with a known defect and checks that the metrics
point in the expected direction.  Nothing here touches a checkpoint or a cache.

  iid         independent draws from the same conditional distribution
  shift       +2 m world-X translation
  collapse    identical copies of GT for every repeat (no sampler diversity)
  overspread  within-condition geometry scaled x3

Report mode prints the same readings from a report written by
``python -m radar_diffusion.evaluate`` (field ``generation_validation.set_level``).

Examples:
  python tools/set_level_check.py
  python tools/set_level_check.py --report reports/v4_48k.json
  python tools/set_level_check.py --report a.json b.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from radar_diffusion.metrics import evaluate_cloud_pair
from radar_diffusion.set_metrics import SET_LEVEL_VERSION, set_level_summary

RADAR = np.asarray([0.0, 0.0, 2.1])


def _cloud(rng, offset, count=20, scale=0.12):
    return np.asarray(offset, dtype=np.float64) + rng.normal(size=(count, 3)) * scale


def _cohort(count=96, repeats=3, seed=7):
    rng = np.random.default_rng(seed)
    references, generated, strata = {}, {}, {}
    actions = ('walk', 'wave', 'squat')
    for index in range(count):
        action = actions[index % len(actions)]
        condition_id = f'{action}_subject{index % 6}_people1_normal_{action}_{index // 6}:{index}'
        offset = (0.4 * (index % 4), 0.3 * (index % 3), 1.0)
        references[condition_id] = _cloud(rng, offset)
        strata[condition_id] = (action, '1-63', '1-2m')
        generated[condition_id] = [_cloud(rng, offset) for _ in range(repeats)]
    return references, generated, strata


def _rows(references, generated):
    rows = []
    for condition_id, samples in generated.items():
        for sample in samples:
            row = evaluate_cloud_pair(sample, references[condition_id], RADAR)
            row['condition_id'] = condition_id
            rows.append(row)
    return rows


def _report(references, generated, strata, seed=17):
    return set_level_summary(_rows(references, generated), references, generated, strata,
                             RADAR, seed=seed, permutations=60)


def _scenarios():
    references, generated, strata = _cohort()
    rng = np.random.default_rng(99)
    return {
        'iid': _report(references, generated, strata),
        'shift': _report(references, {cid: [sample + np.asarray([2.0, 0.0, 0.0])
                                            for sample in samples]
                                     for cid, samples in generated.items()}, strata),
        'collapse': _report(references, {cid: [references[cid].copy() for _ in samples]
                                         for cid, samples in generated.items()}, strata),
        'overspread': _report(references, {
            cid: [sample.mean(axis=0) + (sample - sample.mean(axis=0)) * 3.0
                  + rng.normal(size=sample.shape) * 0.05
                  for sample in samples]
            for cid, samples in generated.items()}, strata),
    }


def _digest(payload):
    band = (payload.get('reference_band') or {}).get('pair_metrics') or {}
    descriptors = (payload.get('reference_band') or {}).get('descriptors') or {}
    marginal = payload.get('marginal_two_sample') or {}
    pooled = payload.get('pooled') or {}
    diversity = payload.get('conditional_variance') or {}

    def band_ratio(block, key):
        return (block.get(key) or {}).get('band_ratio')

    def pooled_ratio(key):
        return (pooled.get(key) or {}).get('ratio')

    return {
        'conditions': payload.get('conditions'),
        'chamfer_band': band_ratio(band, 'chamfer_m'),
        'f1_band': band_ratio(band, 'f1_10cm'),
        'centroid_band': band_ratio(descriptors, 'centroid_x_m'),
        'knn_band': band_ratio(descriptors, 'knn_mean_m'),
        'voxel_tv_5cm': pooled_ratio('voxel_mass_tv_5cm'),
        'count_w1': pooled_ratio('point_count_w1'),
        'mmd_tail': marginal.get('mmd2_label_shuffle_tail_fraction'),
        'nn_excess': marginal.get('one_nn_excess'),
        'diversity': diversity.get('median_ratio'),
        'rms_diversity': ((diversity.get('fields') or {}).get('rms_radius_m') or {}).get('ratio'),
    }


COLUMNS = (('chamfer', 'chamfer_band'), ('f1', 'f1_band'), ('centroid', 'centroid_band'),
           ('knn', 'knn_band'), ('voxTV5', 'voxel_tv_5cm'), ('countW1', 'count_w1'),
           ('MMDtail', 'mmd_tail'), ('1NN+', 'nn_excess'), ('divers.', 'diversity'),
           ('rmsDiv', 'rms_diversity'))

EXPECTATIONS = {
    'iid': (('chamfer', lambda v: 0.0 < v < 2.0), ('1NN+', lambda v: abs(v) < 0.2),
            ('voxTV5', lambda v: v < 2.0)),
    'shift': (('chamfer', lambda v: v > 1.5), ('centroid', lambda v: v > 2.0),
              ('MMDtail', lambda v: v < 0.05), ('1NN+', lambda v: v > 0.2)),
    'collapse': (('chamfer', lambda v: v < 0.2), ('divers.', lambda v: v < 0.1),
                 ('rmsDiv', lambda v: v < 0.1)),
    'overspread': (('knn', lambda v: v > 1.5), ('rmsDiv', lambda v: v > 5.0)),
}


def _text(value):
    if value is None:
        return 'n/a'
    value = float(value)
    if value != 0.0 and abs(value) < 1e-3:
        return f'{value:.2e}'
    return f'{value:.3f}'


def _print_table(names, digests):
    width = max(len('scenario'), *(len(name) for name in names))
    header = 'scenario'.ljust(width) + ''.join('  ' + title.rjust(9) for title, _ in COLUMNS)
    print(header)
    print('-' * len(header))
    for name, digest in zip(names, digests):
        line = name.ljust(width) + ''.join(
            '  ' + _text(digest.get(key)).rjust(9) for _, key in COLUMNS)
        print(line)


def _check(scenarios):
    key_of = dict(COLUMNS)
    failures = 0
    for name, digest in scenarios.items():
        for label, rule in EXPECTATIONS[name]:
            value = digest.get(key_of[label])
            ok = value is not None and rule(value)
            failures += int(not ok)
            print(f'{"PASS" if ok else "FAIL"}  {name:<11} {label:<10} {_text(value)}')
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report', nargs='+', type=Path,
                        help='Saved evaluate reports instead of the synthetic self-check')
    parser.add_argument('--output', type=Path, help='Optional JSON with the printed readings')
    args = parser.parse_args(argv)

    if args.report:
        names, digests, payloads = [], [], []
        fingerprints = set()
        for path in args.report:
            report = json.loads(path.read_text(encoding='utf-8'))
            generation = report.get('generation_validation') or {}
            payload = generation.get('set_level')
            if not payload:
                parser.error(f'{path} has no generation_validation.set_level; '
                             're-evaluate with --sample-steps')
            if payload.get('version') != SET_LEVEL_VERSION:
                parser.error(f'{path} uses another set-level version; re-evaluate with the current code')
            fingerprints.add(generation.get('protocol_fingerprint'))
            names.append(path.stem)
            digests.append(_digest(payload))
            payloads.append(dict(report=str(path), version=payload.get('version'),
                                 status=payload.get('status'), digest=digests[-1]))
        if len(args.report) > 1 and (None in fingerprints or len(fingerprints) != 1):
            parser.error('Report protocols differ; use the same cohort, seeds, repeats and steps')
        _print_table(names, digests)
        if args.output:
            args.output.write_text(json.dumps(payloads, indent=2) + '\n', encoding='utf-8')
        return 0

    reports = _scenarios()
    names = list(reports)
    digests = [_digest(payload) for payload in reports.values()]
    _print_table(names, digests)
    print()
    failures = _check(dict(zip(names, digests)))
    print()
    print('band ~ 1: model error near the pseudo-pair median')
    print('MMDtail: descriptive label-shuffle tail fraction, not a significance p-value')
    print('divers. ~ 0: low within-condition descriptor spread relative to the GT proxy')
    if failures:
        print(f'{failures} expectation(s) failed')
        return 1
    print('all synthetic expectations passed')
    if args.output:
        args.output.write_text(json.dumps(
            [dict(scenario=name, digest=digest) for name, digest in zip(names, digests)],
            indent=2) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
