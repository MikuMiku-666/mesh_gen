from __future__ import annotations

import json

import numpy as np
import pytest

from radar_diffusion.metrics import evaluate_cloud_pair
from radar_diffusion.set_metrics import (DESCRIPTOR_FIELDS, _band_row, _pseudo_pairs,
                                         _two_sample_tests, condition_stratum, describe_cloud,
                                         one_nna_cd_summary, set_level_summary)

RADAR = np.asarray([0.0, 0.0, 2.1])


def _cloud(rng, offset=(0.0, 0.0, 1.0), count=20, scale=0.12):
    return np.asarray(offset, dtype=np.float64) + rng.normal(size=(count, 3)) * scale


def _cohort(count=36, repeats=3, seed=7):
    rng = np.random.default_rng(seed)
    references, generated, strata, rows = {}, {}, {}, []
    actions = ('walk', 'wave', 'squat')
    for index in range(count):
        action = actions[index % len(actions)]
        condition_id = f'{action}_subject{index % 6}_people1_normal_{action}_{index // 6}:{index}'
        offset = (0.4 * (index % 4), 0.3 * (index % 3), 1.0)
        reference = _cloud(rng, offset=offset)
        references[condition_id] = reference
        strata[condition_id] = (action, '1-63', '1-2m')
        generated[condition_id] = []
        for _ in range(repeats):
            sample = _cloud(rng, offset=offset)
            generated[condition_id].append(sample)
            row = evaluate_cloud_pair(sample, reference, RADAR)
            row['condition_id'] = condition_id
            rows.append(row)
    return references, generated, strata, rows


def _rows(references, generated):
    rows = []
    for condition_id, samples in generated.items():
        for sample in samples:
            row = evaluate_cloud_pair(sample, references[condition_id], RADAR)
            row['condition_id'] = condition_id
            rows.append(row)
    return rows


def test_descriptor_is_order_invariant_and_handles_empty_clouds() -> None:
    rng = np.random.default_rng(0)
    cloud = _cloud(rng)
    forward = describe_cloud(cloud, RADAR)
    backward = describe_cloud(cloud[::-1], RADAR)
    for field in DESCRIPTOR_FIELDS:
        assert forward[field] == pytest.approx(backward[field], rel=1e-9, abs=1e-12)

    empty = describe_cloud(np.empty((0, 3)), RADAR)
    assert empty['log1p_count'] == 0.0
    assert all(np.isnan(empty[field]) for field in DESCRIPTOR_FIELDS if field != 'log1p_count')


def test_condition_stratum_bins_by_action_count_and_range() -> None:
    name = 'radar_s01_people1_fast_walk_0'
    near = condition_stratum(name, _cloud(np.random.default_rng(1), offset=(0.1, 0.0, 1.0)),
                             np.asarray([0.0, 0.0, 2.1]))
    far = condition_stratum(name, _cloud(np.random.default_rng(2), offset=(3.0, 0.0, 1.0)),
                            np.asarray([0.0, 0.0, 2.1]))
    assert near[0] == far[0] == 'walk'
    assert near[1] == far[1] == '1-63'
    assert near[2] == '1-2m' and far[2] == '3m+'


def test_pseudo_pairs_stay_inside_a_stratum_and_prefer_new_sequences() -> None:
    conditions = [f'{name}:0' for name in 'abcd'] + [f'{name}:1' for name in 'efgh']
    strata = {cid: ('walk', '1-63', '1-2m') if i < 4 else ('wave', '1-63', '1-2m')
              for i, cid in enumerate(conditions)}
    pairs = _pseudo_pairs(strata, conditions, max_pairs=8, seed=1)
    assert pairs
    for item in pairs:
        assert strata[item['left']] == strata[item['right']] == item['stratum']
        assert item['left'] != item['right']
    assert all(not item['same_sequence'] for item in pairs)


def test_iid_generation_sits_inside_the_reference_band() -> None:
    references, generated, strata, _ = _cohort(count=120, repeats=2)
    rows = _rows(references, generated)
    report = set_level_summary(rows, references, generated, strata, RADAR, seed=3, permutations=60)

    assert report['status'] == 'ok'
    # The reference band pairs different conditions in a stratum, so an iid
    # conditional model is expected to sit below its median, not around one.
    assert 0.0 < report['reference_band']['pair_metrics']['chamfer_m']['band_ratio'] < 2.0
    assert abs(report['marginal_two_sample']['one_nn_excess']) < 0.15
    assert report['pooled']['voxel_mass_tv_5cm']['ratio'] < 2.0


def test_band_ratio_has_a_common_error_direction_and_leaves_zero_baselines_undefined() -> None:
    assert _band_row([0.6, 0.6], [0.8], better='higher')['band_ratio'] == pytest.approx(0.5)
    assert _band_row([0.6, 0.6], [0.2], better='higher')['band_ratio'] == pytest.approx(2.0)
    assert _band_row([0.4, 0.4], [0.2])['band_ratio'] == pytest.approx(0.5)
    assert _band_row([1.0, 1.0], [1.0], better='higher')['band_ratio'] is None


def test_band_compares_only_matched_conditions_and_uses_both_precision_directions() -> None:
    references, generated, strata, _ = _cohort(count=4)
    strata = {cid: ('only',) if i < 2 else (cid,) for i, cid in enumerate(references)}
    for cid in list(generated)[2:]:
        generated[cid] = [sample + 100.0 for sample in generated[cid]]
    report = set_level_summary(_rows(references, generated), references, generated, strata, RADAR)
    band = report['reference_band']
    assert report['conditions'] == 4
    assert band['matched_conditions'] == 2
    metrics = band['pair_metrics']
    assert metrics['chamfer_m']['model_values'] == 6
    assert metrics['precision_10cm']['reference_values'] == metrics['recall_10cm']['reference_values'] == 2
    assert metrics['precision_10cm']['reference_pairs'] == 1
    assert metrics['precision_10cm']['band_ratio'] is None


def test_descriptor_1nn_does_not_favor_a_class_for_exact_ties() -> None:
    tied = np.zeros((8, 2))
    report = _two_sample_tests(tied, tied, seed=1, permutations=8, max_samples=8)
    assert report['one_nn_accuracy'] == pytest.approx(7 / 15)
    assert report['one_nn_excess'] == pytest.approx(0.0)


def test_translated_generation_exceeds_the_reference_band() -> None:
    references, generated, strata, _ = _cohort()
    shift = np.asarray([1.0, 0.0, 0.0])
    moved = {cid: [sample + shift for sample in samples] for cid, samples in generated.items()}
    rows = _rows(references, moved)
    report = set_level_summary(rows, references, moved, strata, RADAR, seed=3, permutations=60)

    metrics = report['reference_band']['pair_metrics']
    assert metrics['centroid_l2_m']['band_ratio'] > 1.0
    assert metrics['chamfer_m']['band_ratio'] > 1.0
    assert report['reference_band']['descriptors']['centroid_x_m']['band_ratio'] > 1.0
    assert report['marginal_two_sample']['mmd2_label_shuffle_tail_fraction'] < 0.05
    assert report['marginal_two_sample']['one_nn_excess'] > 0.0


def test_repeated_identical_samples_expose_zero_conditional_diversity() -> None:
    references, generated, strata, _ = _cohort()
    collapsed = {cid: [references[cid].copy() for _ in samples]
                 for cid, samples in generated.items()}
    rows = _rows(references, collapsed)
    report = set_level_summary(rows, references, collapsed, strata, RADAR, seed=3, permutations=20)

    assert report['reference_band']['pair_metrics']['chamfer_m']['band_ratio'] == pytest.approx(0.0)
    assert report['conditional_variance']['fields']
    assert report['conditional_variance']['median_ratio'] == pytest.approx(0.0, abs=1e-12)
    # Per-pair copying scores perfectly but is still a distinguishable sample set.
    assert report['marginal_two_sample']['one_nn_accuracy'] < 0.4


def test_overspread_generation_is_detected_by_dispersion() -> None:
    references, generated, strata, _ = _cohort()
    rng = np.random.default_rng(11)
    wide = {cid: [sample.mean(axis=0) + (sample - sample.mean(axis=0)) * 3.0
                  + rng.normal(size=sample.shape) * 0.05 for sample in samples]
            for cid, samples in generated.items()}
    rows = _rows(references, wide)
    report = set_level_summary(rows, references, wide, strata, RADAR, seed=3, permutations=20)

    assert report['conditional_variance']['fields']['rms_radius_m']['ratio'] > 5.0
    assert report['reference_band']['descriptors']['rms_radius_m']['band_ratio'] > 1.0


def test_report_is_json_safe_and_degrades_on_a_tiny_cohort() -> None:
    references, generated, strata, rows = _cohort(count=36, repeats=2)
    report = set_level_summary(rows, references, generated, strata, RADAR, seed=5, permutations=20)
    json.dumps(report, allow_nan=False)

    condition_id = next(iter(references))
    tiny = set_level_summary(
        rows[:1], {condition_id: references[condition_id]},
        {condition_id: [generated[condition_id][0]]},
        {condition_id: ('walk', '1-63', '1-2m')}, RADAR)
    assert tiny['status'] == 'insufficient_conditions'
    json.dumps(tiny, allow_nan=False)


def test_pooled_report_ignores_references_outside_the_generated_cohort() -> None:
    references, generated, strata, rows = _cohort(count=36, repeats=2)
    base = set_level_summary(rows, references, generated, strata, RADAR, seed=5, permutations=20)
    extra = {**references, 'unused:99': _cloud(np.random.default_rng(0), offset=(9.0, 9.0, 1.0))}
    report = set_level_summary(rows, extra, generated, strata, RADAR, seed=5, permutations=20)

    assert report['conditions'] == base['conditions']
    assert report['pooled'] == base['pooled']


def test_one_nna_cd_reports_paired_retrieval_and_unmatched_two_sample() -> None:
    references = {'a': [[0, 0, 0]], 'b': [[0, 0, 0], [3, 0, 0]]}
    generated = {'a': [[[1, 0, 0]], [[100, 0, 0]]],
                 'b': [[[100, 0, 0]], [[101, 0, 0]]]}
    summary = one_nna_cd_summary(references, generated, 2)

    assert summary['version'] == 'one_nna_cd_v2'
    assert summary['paired']['direction'] == 'lower_is_better'
    assert summary['unmatched']['direction'] == 'closer_to_chance_is_better'
    cross_class, same_class = summary['paired']['draws']
    unmatched_cross, unmatched_same = summary['unmatched']['draws']

    # For query [0], squared Chamfer prefers [1] (2) over [0, 3] (4.5).
    assert cross_class['accuracy'] == 0.0
    assert cross_class['gt_accuracy'] == 0.0
    assert cross_class['generated_accuracy'] == 0.0
    assert same_class['accuracy'] == 1.0
    assert same_class['conditions_per_class'] == 2
    # Removing the matched counterpart restores a two-sample comparison.
    assert unmatched_cross['accuracy'] == 0.5
    assert unmatched_cross['chance_accuracy'] == 0.5
    assert unmatched_same['accuracy'] == 1.0


def test_one_nna_cd_balances_empty_conditions_and_averages_tied_neighbours() -> None:
    cloud = [[0, 0, 0]]
    references = {'a': cloud, 'b': cloud, 'c': []}
    generated = {'a': [cloud, []], 'b': [cloud, cloud], 'c': [cloud, []]}
    summary = one_nna_cd_summary(references, generated, 2)
    ties, insufficient = summary['paired']['draws']
    unmatched_ties, unmatched_insufficient = summary['unmatched']['draws']

    assert ties['condition_ids'] == ['a', 'b']
    assert ties['tied_queries'] == 4
    assert ties['accuracy'] == ties['chance_accuracy'] == pytest.approx(1 / 3)
    assert unmatched_ties['tied_queries'] == 4
    assert unmatched_ties['accuracy'] == unmatched_ties['chance_accuracy'] == pytest.approx(0.5)
    assert insufficient['status'] == 'insufficient_nonempty_conditions'
    assert insufficient['empty_gt_clouds'] == 1
    assert insufficient['empty_generated_clouds'] == 2
    assert insufficient['accuracy'] is None
    assert unmatched_insufficient['accuracy'] is None
