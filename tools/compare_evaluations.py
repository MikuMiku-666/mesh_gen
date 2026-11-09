"""Compare generation reports only when cohorts and sampling protocols match."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radar_diffusion.metrics import REFERENCE_DENSITY_KEYS


def compare_reports(reports, labels=None):
    if len(reports) < 2:
        raise ValueError('Provide at least two reports')
    labels = labels or [str(i) for i in range(len(reports))]
    evaluations = [r.get('generation_validation') for r in reports]
    if any(not g or not g.get('protocol_fingerprint') for g in evaluations):
        raise ValueError('Legacy/missing generation protocol: re-evaluate every checkpoint with the shared protocol')
    fingerprints = {g['protocol_fingerprint'] for g in evaluations}
    if len(fingerprints) != 1:
        raise ValueError('Generation protocols differ: use the same cohort, seeds, repeats, steps and aggregation')
    if any(r.get('cache_partial') or r.get('checkpoint_partial') for r in reports):
        raise ValueError('Partial caches/checkpoints are not eligible for model selection')
    candidates = []
    versions=[g.get('reference_distribution_standard',{}).get('version') for g in evaluations]
    density_comparable=all(versions) and len(set(versions))==1
    set_payloads = [g.get('set_level') or {} for g in evaluations]
    set_versions = [p.get('version') for p in set_payloads]
    settings = ('version', 'seed', 'max_band_pairs', 'max_test_samples', 'label_shuffles', 'pooled_splits')
    set_comparable = (all(p.get('status') == 'ok' and p.get('version') for p in set_payloads)
                      and len({tuple(p.get(k) for k in settings) for p in set_payloads}) == 1)
    for label, r, g in zip(labels,reports,evaluations):
        if g['selection_score'] is None:
            raise ValueError('Missing selection score')
        macro = g['sequence_macro']
        candidates.append(dict(label=label,step=r.get('checkpoint_step'),
            sequence_macro_f1_10cm=g['selection_score'],
            sequence_macro_chamfer_m=macro['chamfer_m']['mean'],
            sequence_macro_centroid_l2_m=macro['centroid_l2_m']['mean'],
            count_mae=g['count_mae'],count_w1=g['count_w1'],
            reference_density_sequence_macro=({k:macro.get(k,{}).get('mean') for k in REFERENCE_DENSITY_KEYS}
                                               if density_comparable else None),
            set_level=g.get('set_level') if set_comparable else None,
            repeat_selection_scores=g['repeat_selection_scores']))
    baseline = evaluations[0]
    paired = []
    for label, g in zip(labels[1:],evaluations[1:]):
        if set(g['per_sequence']) != set(baseline['per_sequence']):
            raise ValueError('Sequence coverage differs')
        deltas = {name:g['per_sequence'][name]['selection_f1_10cm']['mean']-
                        baseline['per_sequence'][name]['selection_f1_10cm']['mean']
                  for name in sorted(g['per_sequence'])}
        paired.append(dict(label=label,reference=labels[0],sequence_f1_differences=deltas,
            sequence_macro_difference=sum(deltas.values())/len(deltas),
            sequences_improved=sum(v>0 for v in deltas.values()),
            sequences_degraded=sum(v<0 for v in deltas.values())))
    return dict(protocol_fingerprint=next(iter(fingerprints)),
        ranking_scope='F1 coverage candidate ranking only; assess GT-referenced density, count and position tradeoffs separately. No uniformity reward.',
        set_level_version=set_versions[0] if set_comparable else None,
        set_level_comparison=('descriptive reference bands and set-level tests for each candidate; '
            'they do not change numerical_ranking' if set_comparable else
            'unavailable: re-evaluate every candidate with matching set_level version and settings; missing set_level is not evidence of equivalence'),
        reference_density_version=versions[0] if density_comparable else None,
        reference_density_comparison=('matched GT-referenced density version; concentration itself is not an error'
            if density_comparable else 'unavailable: re-evaluate all candidates with the same reference-density metric version; missing metrics are not zero'),
        conditions=baseline['conditions'],sequences=baseline['sequences'],
        candidates=candidates,numerical_ranking=sorted(candidates,key=lambda x:x['sequence_macro_f1_10cm'],reverse=True),
        paired_vs_first=paired,
        interpretation='Numerical comparisons only, not significance or universal best. Repeated selection may overfit this validation cohort; confirm all candidates on a larger fixed validation cohort. No best-of-seeds.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports',nargs='+',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(argv)
    if args.output and args.output.resolve() in {p.resolve() for p in args.reports}:
        parser.error('Output must not overwrite an input report')
    result=compare_reports([json.loads(p.read_text(encoding='utf-8')) for p in args.reports],
                           [str(p) for p in args.reports])
    text=json.dumps(result,indent=2,allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(text+'\n',encoding='utf-8')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
