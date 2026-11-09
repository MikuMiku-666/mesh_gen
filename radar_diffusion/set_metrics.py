"""Set-level distribution diagnostics with GT reference bands.

Per-pair metrics compare one generated cloud with one observed GT cloud.  A
single GT cloud is one random realization, so a per-pair value alone cannot
separate model error from ordinary capture-to-capture variation.  This module
builds that reference from the data itself:

* pseudo-pairs of real clouds in the same stratum give the discrepancy that
  two real captures already show, with no generation involved;
* pooled statistics compare the whole generated set with the whole real set,
  so sample k no longer has to match frame k;
* MMD and 1-NN compare descriptor distributions with a descriptive label-shuffle
  baseline;
* within-condition spread is compared with the spread of GT pseudo-pairs.

Everything here is descriptive and is not part of the checkpoint selection
score.  A model that is inside the reference band is not proven correct; it is
only no further from GT than another real capture of a similar condition.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import torch
from scipy.spatial import cKDTree

from .metrics import (KNN_K, QUANTILE_HIGH, QUANTILE_LOW, REFERENCE_SCALE_LABELS,
                      VOXEL_SIZE_M, _knn_mean_distances, _neighbor_fractions,
                      _wasserstein_1d, evaluate_cloud_pair)
from .splits import parse_sequence_name

SET_LEVEL_VERSION = 'set_level_v2'
DEFAULT_SEED = 20261105
MAX_BAND_PAIRS = 240
MAX_TEST_SAMPLES = 512
PERMUTATIONS = 100
POOLED_SPLITS = 8
POOLED_SCALES_M = (0.05, 0.10, 0.20)

DESCRIPTOR_GROUPS = {
    'count': ('log1p_count',),
    'position': ('centroid_x_m', 'centroid_y_m', 'centroid_z_m', 'range_q50_m'),
    'shape': ('extent_x_m', 'extent_y_m', 'extent_z_m', 'rms_radius_m',
              'occupied_voxels_10cm'),
    'density': ('knn_mean_m', 'neighbor_fraction_5cm', 'neighbor_fraction_10cm',
                'neighbor_fraction_20cm', 'voxel_mass_entropy_10cm'),
    'radar': ('range_q10_m', 'range_q90_m', 'offaxis_q50_rad',
              'azimuth_circstd_rad', 'height_q10_m', 'height_q90_m'),
}
DESCRIPTOR_FIELDS = tuple(field for group in DESCRIPTOR_GROUPS.values() for field in group)

# Per-pair metrics that are calibrated against pseudo-pairs of real clouds.
# "better" records the direction of improvement; it is never used to aggregate.
PAIR_BAND_METRICS = {
    'chamfer_m': 'lower',
    'chamfer_top10pct_m': 'lower',
    'precision_10cm': 'higher',
    'recall_10cm': 'higher',
    'f1_10cm': 'higher',
    'voxel_iou_10cm': 'higher',
    'voxel_mass_tv_10cm': 'lower',
    'knn8_mean_distance_w1_m': 'lower',
    'centroid_l2_m': 'lower',
}


def condition_stratum(sequence, reference_points, radar_position):
    """Coarse matching stratum so only comparable real frames are paired."""
    try:
        action = str(parse_sequence_name(str(sequence))['action'])
    except (TypeError, ValueError):
        action = str(sequence).rsplit(':', 1)[0] if sequence else 'unknown'
    count = len(reference_points)
    count_bin = ('0' if count == 0 else '1-63' if count < 64 else '64-127'
                 if count < 128 else '128-255' if count < 256 else '256+')
    if count:
        centroid = np.asarray(reference_points, dtype=np.float64).reshape(-1, 3).mean(axis=0)
        distance = float(np.linalg.norm(centroid - np.asarray(radar_position, dtype=np.float64)))
        range_bin = ('0-1m' if distance < 1.0 else '1-2m' if distance < 2.0
                     else '2-3m' if distance < 3.0 else '3m+')
    else:
        range_bin = 'empty'
    return (action, count_bin, range_bin)


def describe_cloud(points, radar_position, direction=(0.0, 0.0, -1.0)):
    """Interpretable scalar summary used for set-level and dispersion tests."""
    cloud = np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3)
    description = {field: float('nan') for field in DESCRIPTOR_FIELDS}
    description['log1p_count'] = float(np.log1p(len(cloud)))
    if len(cloud) == 0:
        return description

    position = np.asarray(radar_position, dtype=np.float64).reshape(-1)
    axis = np.asarray(direction, dtype=np.float64).reshape(-1)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    centroid = cloud.mean(axis=0)
    for name, value in zip(DESCRIPTOR_GROUPS['position'][:3], centroid):
        description[name] = float(value)

    low, high = np.quantile(cloud, [QUANTILE_LOW, QUANTILE_HIGH], axis=0)
    for name, value in zip(DESCRIPTOR_GROUPS['shape'][:3], high - low):
        description[name] = float(value)
    description['rms_radius_m'] = float(np.sqrt(np.mean(np.sum((cloud - centroid) ** 2, axis=1))))

    voxels, counts = np.unique(np.floor(cloud / VOXEL_SIZE_M).astype(np.int64),
                               axis=0, return_counts=True)
    description['occupied_voxels_10cm'] = float(len(voxels))
    if len(counts) > 1:
        mass = counts / len(cloud)
        description['voxel_mass_entropy_10cm'] = float(
            -np.sum(mass * np.log(mass)) / np.log(len(counts)))
    else:
        description['voxel_mass_entropy_10cm'] = 0.0

    offset = cloud - position
    ranges = np.linalg.norm(offset, axis=1)
    (description['range_q10_m'], description['range_q50_m'],
     description['range_q90_m']) = (float(value) for value in
                                    np.quantile(ranges, (0.10, 0.50, 0.90)))
    unit = offset / np.maximum(ranges[:, None], 1e-12)
    description['offaxis_q50_rad'] = float(np.median(np.arccos(np.clip(unit @ axis, -1.0, 1.0))))
    azimuth = np.arctan2(offset[:, 1], offset[:, 0])
    resultant = float(np.hypot(np.cos(azimuth).mean(), np.sin(azimuth).mean()))
    description['azimuth_circstd_rad'] = float(np.sqrt(max(-2.0 * np.log(max(resultant, 1e-12)), 0.0)))
    (description['height_q10_m'],
     description['height_q90_m']) = (float(value) for value in np.quantile(cloud[:, 2], (0.10, 0.90)))

    if len(cloud) >= 2:
        tensor = torch.as_tensor(cloud, dtype=torch.float32)
        shared_k = min(KNN_K, len(cloud) - 1)
        description['knn_mean_m'] = float(_knn_mean_distances(tensor, shared_k).mean())
        for label, values in zip(REFERENCE_SCALE_LABELS, _neighbor_fractions(tensor)):
            description[f'neighbor_fraction_{label}'] = float(values.mean())
    return description


def _pseudo_pairs(strata, condition_ids, max_pairs, seed):
    """Pair real clouds only inside a stratum; prefer different sequences."""
    groups = defaultdict(list)
    for condition_id in sorted(condition_ids):
        groups[strata.get(condition_id, ('unknown', 'unknown', 'unknown'))].append(condition_id)
    rng = np.random.default_rng(seed)
    selected = []
    for key in sorted(groups):
        members = groups[key]
        if len(members) < 2:
            continue
        sequence = {cid: cid.rsplit(':', 1)[0] for cid in members}
        order = [members[int(i)] for i in rng.permutation(len(members))]
        position = 0
        while position + 1 < len(order):
            left = order[position]
            partner = position + 1
            if sequence[order[partner]] == sequence[left]:
                swap = next((j for j in range(position + 2, len(order))
                             if sequence[order[j]] != sequence[left]), None)
                if swap is not None:
                    order[partner], order[swap] = order[swap], order[partner]
            right = order[partner]
            selected.append(dict(left=left, right=right, stratum=key,
                                 same_sequence=sequence[left] == sequence[right]))
            position += 2

    if len(selected) > max_pairs:
        by_stratum = defaultdict(list)
        for item in selected:
            by_stratum[item['stratum']].append(item)
        quota = max(1, max_pairs // max(len(by_stratum), 1))
        capped = []
        for key in sorted(by_stratum):
            items = by_stratum[key]
            if len(items) > quota:
                picks = np.sort(rng.choice(len(items), size=quota, replace=False))
                items = [items[int(index)] for index in picks]
            capped.extend(items)
        selected = capped[:max_pairs]
    return selected


def _band_row(reference_values, model_values, better='lower', *, orientations=1):
    reference = np.asarray([value for value in reference_values
                            if value is not None and np.isfinite(value)], dtype=np.float64)
    model = np.asarray([value for value in model_values
                        if value is not None and np.isfinite(value)], dtype=np.float64)
    row = dict(reference_values=int(len(reference)), reference_pairs=len(reference) // orientations)
    has_band = row['reference_pairs'] >= 2
    if has_band:
        row.update(reference_q10=float(np.quantile(reference, 0.10)),
                   reference_q50=float(np.quantile(reference, 0.50)),
                   reference_q90=float(np.quantile(reference, 0.90)))
    if not len(model):
        row.update(model_median=None, model_values=int(0),
                   model_median_percentile=None, band_ratio=None)
        return row
    median = float(np.median(model))
    row.update(model_median=median, model_values=int(len(model)),
               model_median_percentile=(float(100.0 * (np.mean(reference < median)
                   + 0.5 * np.mean(reference == median))) if has_band else None))
    if has_band:
        baseline = float(np.quantile(reference, 0.50))
        if better == 'higher':
            median, baseline = 1.0 - median, 1.0 - baseline
        if baseline > 0:
            row['band_ratio'] = median / baseline
        else:
            row['band_ratio'] = None
    else:
        row['band_ratio'] = None
    return row


def _paired_field_differences(reference_descriptions, pairs):
    differences = {field: [] for field in DESCRIPTOR_FIELDS}
    squared = {field: [] for field in DESCRIPTOR_FIELDS}
    for pair in pairs:
        left = reference_descriptions[pair['left']]
        right = reference_descriptions[pair['right']]
        for field in DESCRIPTOR_FIELDS:
            a, b = left[field], right[field]
            if np.isfinite(a) and np.isfinite(b):
                differences[field].append(abs(a - b))
                squared[field].append((a - b) ** 2)
    return differences, squared


def _model_field_differences(reference_descriptions, generated_descriptions):
    differences = {field: [] for field in DESCRIPTOR_FIELDS}
    for condition_id, samples in generated_descriptions.items():
        reference = reference_descriptions[condition_id]
        for description in samples:
            for field in DESCRIPTOR_FIELDS:
                a, b = reference[field], description[field]
                if np.isfinite(a) and np.isfinite(b):
                    differences[field].append(abs(a - b))
    return differences


def _robust_center_scale(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return None
    center = float(np.median(values))
    q25, q75 = np.quantile(values, [0.25, 0.75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale <= 0:
        scale = float(values.std())
    if not np.isfinite(scale) or scale <= 0:
        return None
    return center, scale


def _descriptor_matrix(descriptions, fields):
    return np.asarray([[description[field] for field in fields] for description in descriptions],
                      dtype=np.float64)


def _sq_distances(left, right):
    squared = (left * left).sum(axis=1)[:, None] + (right * right).sum(axis=1)[None, :]
    squared -= 2.0 * left @ right.T
    return np.maximum(squared, 0.0)


def _mmd2(kernel, mask):
    """Unbiased MMD^2 from a pooled kernel and a boolean group mask."""
    n = len(mask)
    group = mask.astype(np.float64)
    other = 1.0 - group
    diagonal = np.diag(kernel)
    within = group @ (kernel @ group) - float(group @ diagonal)
    across = other @ (kernel @ other) - float(other @ diagonal)
    between = group @ (kernel @ other)
    nx, ny = float(group.sum()), float(other.sum())
    return float(within / (nx * (nx - 1)) + across / (ny * (ny - 1))
                 - 2.0 * between / (nx * ny))


def _subsample(matrix, count, rng):
    if len(matrix) <= count:
        return matrix
    indices = np.sort(rng.choice(len(matrix), size=count, replace=False))
    return matrix[indices]


def _two_sample_tests(reference, generated, seed, permutations, max_samples):
    size = min(len(reference), len(generated), max_samples)
    if size < 8:
        return dict(status='insufficient_rows', rows_per_side=int(size))
    rng = np.random.default_rng(seed)
    pooled = np.vstack([_subsample(reference, size, rng), _subsample(generated, size, rng)])
    squared = _sq_distances(pooled, pooled)
    positive = squared[squared > 0]
    bandwidth = float(np.median(positive)) if len(positive) else 1.0
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = 1.0
    kernel = np.exp(-squared / bandwidth)
    labels = np.zeros(len(pooled), dtype=bool)
    labels[size:] = True
    np.fill_diagonal(squared, np.inf)
    tied_queries, tied_neighbours = np.nonzero(squared == squared.min(axis=1, keepdims=True))
    weights = 1.0 / np.bincount(tied_queries, minlength=len(pooled))[tied_queries]

    def nn_accuracy(group):
        return float(np.sum(weights[group[tied_queries] == group[tied_neighbours]]) / len(pooled))

    observed_mmd = _mmd2(kernel, labels)
    observed_nn = nn_accuracy(labels)
    null_mmd, null_nn, exceed = [], [], 0
    for _ in range(permutations):
        permuted = rng.permutation(labels)
        value = _mmd2(kernel, permuted)
        null_mmd.append(value)
        null_nn.append(nn_accuracy(permuted))
        exceed += int(value >= observed_mmd)
    null_mmd = np.asarray(null_mmd)
    return dict(
        status='ok', rows_per_side=int(size), bandwidth=bandwidth,
        mmd2=observed_mmd, mmd2_null_median=float(np.median(null_mmd)),
        mmd2_label_shuffle_tail_fraction=float((1 + exceed) / (permutations + 1)),
        one_nn_accuracy=observed_nn, one_nn_null_median=float(np.median(null_nn)),
        one_nn_excess=observed_nn - float(np.median(null_nn)),
        permutations=int(permutations),
    )


def _chamfer_distance_matrix(clouds):
    """Pairwise symmetric mean squared-L2 Chamfer distances between whole clouds."""
    trees = [cKDTree(cloud) for cloud in clouds]
    distances = np.full((len(trees), len(trees)), np.inf)
    for left, right in combinations(range(len(trees)), 2):
        forward = trees[right].query(trees[left].data, k=1)[0]
        backward = trees[left].query(trees[right].data, k=1)[0]
        value = np.square(forward).mean() + np.square(backward).mean()
        distances[left, right] = distances[right, left] = value
    return distances


def _nearest_votes(distances, class_size, exclude_matched=False):
    """Fractional same-class votes for each cloud's nearest neighbours.

    Clouds are ordered GT first, then one generated cloud per GT condition.
    ``exclude_matched`` removes each query's same-condition counterpart from
    the candidate set, turning the score into a two-sample test.
    """
    distance = distances.copy()
    np.fill_diagonal(distance, np.inf)
    if exclude_matched:
        index = np.arange(class_size)
        distance[index, index + class_size] = np.inf
        distance[index + class_size, index] = np.inf
    nearest = distance.min(axis=1)
    is_nearest = distance == nearest[:, None]
    tied = is_nearest.sum(axis=1)
    labels = np.arange(len(distance)) < class_size
    same_class = labels[:, None] == labels[None, :]
    same_label = (is_nearest & same_class).sum(axis=1)
    return same_label / tied, int((tied > 1).sum())


def one_nna_cd_summary(references, generated, repeats):
    """Per-draw paired retrieval and unmatched two-sample 1-NNA-CD."""
    conditions = sorted(references)
    paired_draws, unmatched_draws = [], []
    for sample_id in range(repeats):
        gt_empty = generated_empty = 0
        reference_clouds, generated_clouds, included = [], [], []
        for condition_id in conditions:
            reference = references[condition_id]
            sample = generated[condition_id][sample_id]
            gt_empty += int(len(reference) == 0)
            generated_empty += int(len(sample) == 0)
            if len(reference) and len(sample):
                reference_clouds.append(reference)
                generated_clouds.append(sample)
                included.append(condition_id)
        size = len(included)
        base = dict(sample_id=sample_id, conditions_per_class=size, condition_ids=included,
                    excluded_conditions=len(conditions) - size,
                    empty_gt_clouds=gt_empty, empty_generated_clouds=generated_empty,
                    accuracy=None, gt_accuracy=None, generated_accuracy=None,
                    chance_accuracy=None, tied_queries=None,
                    status='insufficient_nonempty_conditions')
        paired, unmatched = dict(base), dict(base)
        if size >= 2:
            clouds = reference_clouds + generated_clouds
            distances = _chamfer_distance_matrix(clouds)
            votes, tied_queries = _nearest_votes(distances, size)
            paired.update(status='ok', accuracy=float(votes.mean()),
                          gt_accuracy=float(votes[:size].mean()),
                          generated_accuracy=float(votes[size:].mean()),
                          chance_accuracy=(size - 1) / (2 * size - 1),
                          tied_queries=tied_queries)
            votes, tied_queries = _nearest_votes(distances, size, exclude_matched=True)
            unmatched.update(status='ok', accuracy=float(votes.mean()),
                             gt_accuracy=float(votes[:size].mean()),
                             generated_accuracy=float(votes[size:].mean()),
                             chance_accuracy=0.5, tied_queries=tied_queries)
        paired_draws.append(paired)
        unmatched_draws.append(unmatched)
    return dict(
        version='one_nna_cd_v2', distance='symmetric squared-L2 Chamfer in world m^2',
        empty_policy='exclude the condition from both classes if either cloud is empty',
        ties='fractional same-label vote among equally close clouds',
        paired=dict(direction='lower_is_better',
                    interpretation=('matched GT/generated counterpart included; near zero means '
                                    'each draw is closest to its own condition GT, so do not '
                                    'compare with 0.5'),
                    draws=paired_draws),
        unmatched=dict(direction='closer_to_chance_is_better',
                       interpretation=('matched counterpart excluded; chance is 0.5, above 0.5 '
                                       'means generated clouds cluster together, below 0.5 means '
                                       'they are less mutually similar than GT clouds'),
                       draws=unmatched_draws),
    )


def _pooled_voxel_mass(clouds, size):
    mass = defaultdict(float)
    used = 0
    for cloud in clouds:
        if len(cloud) == 0:
            continue
        used += 1
        keys, counts = np.unique(np.floor(cloud / size).astype(np.int64), axis=0,
                                 return_counts=True)
        for key, count in zip(keys, counts):
            mass[tuple(int(value) for value in key)] += float(count) / len(cloud)
    if used == 0:
        return {}
    return {key: value / used for key, value in mass.items()}


def _total_variation(left, right):
    if not left or not right:
        return None
    return float(0.5 * sum(abs(left.get(key, 0.0) - right.get(key, 0.0))
                           for key in left.keys() | right.keys()))


def _half_splits(count, splits, seed):
    rng = np.random.default_rng(seed)
    size = count // 2
    for _ in range(splits):
        order = rng.permutation(count)
        yield order[:size], order[size:2 * size]


def _pooled_report(references, generated, seed, splits):
    reference_clouds = [references[cid] for cid in sorted(references)]
    generated_clouds = [cloud for cid in sorted(generated) for cloud in generated[cid]]
    report = {}
    for size in POOLED_SCALES_M:
        label = f'{int(round(size * 100))}cm'
        model = _total_variation(_pooled_voxel_mass(generated_clouds, size),
                                 _pooled_voxel_mass(reference_clouds, size))
        null = []
        for left, right in _half_splits(len(reference_clouds), splits, seed):
            null.append(_total_variation(
                _pooled_voxel_mass([reference_clouds[int(i)] for i in left], size),
                _pooled_voxel_mass([reference_clouds[int(i)] for i in right], size)))
        null = [value for value in null if value is not None]
        baseline = float(np.median(null)) if null else None
        report[f'voxel_mass_tv_{label}'] = dict(
            model=model, reference_half_median=baseline,
            ratio=(model / baseline if model is not None and baseline and baseline > 0 else None))
    reference_counts = np.asarray([len(references[cid]) for cid in sorted(references)], dtype=np.float64)
    generated_counts = np.asarray([len(cloud) for cid in sorted(generated) for cloud in generated[cid]],
                                  dtype=np.float64)
    model = _wasserstein_1d(generated_counts, reference_counts)
    null = []
    for left, right in _half_splits(len(reference_counts), splits, seed + 1):
        null.append(_wasserstein_1d(reference_counts[left], reference_counts[right]))
    null = [value for value in null if value is not None]
    baseline = float(np.median(null)) if null else None
    report['point_count_w1'] = dict(
        model=model, reference_half_median=baseline,
        ratio=(model / baseline if model is not None and baseline and baseline > 0 else None))
    report['scope'] = ('pooled over nonempty clouds; each frame contributes its own normalized '
                       'mass, so empty frames affect point_count_w1 only')
    return report


def _variance_report(generated_descriptions, squared):
    per_field = {}
    for field in DESCRIPTOR_FIELDS:
        within = []
        for condition_id, samples in generated_descriptions.items():
            values = np.asarray([description[field] for description in samples], dtype=np.float64)
            values = values[np.isfinite(values)]
            if len(values) >= 2:
                within.append(float(np.var(values, ddof=1)))
        if len(within) < 2 or not squared[field]:
            continue
        reference_variance = 0.5 * float(np.mean(squared[field]))
        if not np.isfinite(reference_variance) or reference_variance <= 0:
            continue
        generated_variance = float(np.mean(within))
        per_field[field] = dict(generated_within_variance=generated_variance,
                                reference_variance_proxy=reference_variance,
                                generated_conditions=len(within), reference_pairs=len(squared[field]),
                                ratio=generated_variance / reference_variance)
    ratios = [row['ratio'] for row in per_field.values()]
    return dict(
        fields=per_field,
        median_ratio=float(np.median(ratios)) if ratios else None,
        conditions=int(len(generated_descriptions)),
        caveat=('one real realization per condition: the denominator is a same-stratum '
                'pseudo-pair proxy, not a bound on physical variance or a collapse test'),
    )


def set_level_summary(rows, references, generated, strata, radar_position,
                      direction=(0.0, 0.0, -1.0), seed=DEFAULT_SEED,
                      max_pairs=MAX_BAND_PAIRS, max_test_samples=MAX_TEST_SAMPLES,
                      permutations=PERMUTATIONS, splits=POOLED_SPLITS):
    """Build the set-level report; every field is descriptive, never a score."""
    conditions = sorted(cid for cid in references
                        if cid in generated and len(generated[cid]))
    header = dict(version=SET_LEVEL_VERSION, conditions=int(len(conditions)),
                  generated_samples=int(sum(len(generated[cid]) for cid in conditions)),
                  seed=int(seed), max_band_pairs=int(max_pairs),
                  max_test_samples=int(max_test_samples), label_shuffles=int(permutations),
                  pooled_splits=int(splits))
    if len(conditions) < 2 or not rows:
        header.update(status='insufficient_conditions',
                      note='need at least two conditions with generated samples')
        return header

    references = {cid: references[cid] for cid in conditions}
    generated = {cid: generated[cid] for cid in conditions}
    reference_descriptions = {cid: describe_cloud(references[cid], radar_position, direction)
                              for cid in conditions}
    generated_descriptions = {cid: [describe_cloud(cloud, radar_position, direction)
                                    for cloud in generated[cid]] for cid in conditions}

    pairs = _pseudo_pairs({cid: strata.get(cid, ('unknown',) * 3) for cid in conditions},
                          conditions, max_pairs, seed)
    pair_rows = [evaluate_cloud_pair(references[item['left']], references[item['right']],
                                     radar_position, direction) for item in pairs]
    band_conditions = {item[side] for item in pairs for side in ('left', 'right')}
    band_rows = [row for row in rows if row['condition_id'] in band_conditions]
    band_generated = {cid: generated_descriptions[cid] for cid in conditions if cid in band_conditions}
    pair_differences, pair_squared = _paired_field_differences(
        reference_descriptions, pairs)
    model_differences = _model_field_differences(reference_descriptions, band_generated)

    pair_metrics = {}
    for key, better in PAIR_BAND_METRICS.items():
        reference_values = [row[key] for row in pair_rows]
        # Swapping the arbitrary left/right order swaps precision and recall.
        reverse_key = {'precision_10cm': 'recall_10cm', 'recall_10cm': 'precision_10cm'}.get(key)
        if reverse_key:
            reference_values.extend(row[reverse_key] for row in pair_rows)
        pair_metrics[key] = _band_row(reference_values, [row.get(key) for row in band_rows],
                                      better, orientations=2 if reverse_key else 1)
    descriptor_bands = {field: _band_row(pair_differences[field], model_differences[field])
                        for field in DESCRIPTOR_FIELDS}

    fields, scales = [], {}
    for field in DESCRIPTOR_FIELDS:
        reference_values = [reference_descriptions[cid][field] for cid in conditions]
        center_scale = _robust_center_scale(reference_values)
        if center_scale is None:
            continue
        fields.append(field)
        scales[field] = center_scale
    marginal = dict(status='insufficient_fields', fields=fields)
    if len(fields) >= 2:
        reference_matrix = _descriptor_matrix([reference_descriptions[cid] for cid in conditions],
                                              fields)
        generated_matrix = _descriptor_matrix(
            [description for cid in conditions for description in generated_descriptions[cid]],
            fields)
        centers = np.asarray([scales[field][0] for field in fields])
        widths = np.asarray([scales[field][1] for field in fields])
        valid_reference = np.isfinite(reference_matrix).all(axis=1)
        valid_generated = np.isfinite(generated_matrix).all(axis=1)
        tests = _two_sample_tests((reference_matrix[valid_reference] - centers) / widths,
                                  (generated_matrix[valid_generated] - centers) / widths,
                                  seed + 1, permutations, max_test_samples)
        marginal.update(tests)
        marginal['dropped_reference_conditions'] = int((~valid_reference).sum())
        marginal['dropped_generated_samples'] = int((~valid_generated).sum())
        marginal['space'] = ('robust z-scores from reference median/IQR; custom fields are raw '
                             'descriptor units, so MMD^2 has no physical unit')
        marginal['null'] = ('unrestricted label shuffles in a fixed GT-scaled descriptor space; '
                            'descriptive only, as frames and repeated draws are dependent')

    return dict(
        **header,
        status='ok',
        reference_band=dict(
            pairs=int(len(pairs)),
            matched_conditions=len(band_conditions),
            strata=int(len({item['stratum'] for item in pairs})),
            same_sequence_pairs=int(sum(item['same_sequence'] for item in pairs)),
            pair_metrics=pair_metrics,
            descriptors=descriptor_bands,
            direction={key: value for key, value in PAIR_BAND_METRICS.items()},
            definition=('each metric is recomputed on randomly paired real clouds from the same '
                        'action/count-bin/range-bin stratum; model values are paired '
                        'generated-vs-GT rows only for the paired conditions; precision and '
                        'recall use both pair orientations. For scores where higher is better, '
                        'the ratio compares 1 - score; zero reference error yields no ratio'),
        ),
        marginal_two_sample=marginal,
        pooled=_pooled_report({cid: references[cid] for cid in conditions},
                              generated, seed + 2, splits),
        conditional_variance=_variance_report(band_generated, pair_squared),
        interpretation=('band_ratio near or below one means the median model error is at or '
                        'below the pseudo-pair median; label-shuffle and pooled half-split '
                        'baselines are descriptive, with no significance or equivalence claim'),
        caveats=[
            'A single GT is one realization; pseudo-pairs are a proxy for irreducible variation.',
            'Same-stratum pseudo-pairs still include subject, anatomy and reach variation; '
            'they do not measure fixed-condition capture noise.',
            'Metrics are descriptive; they do not enter checkpoint ranking or composite scores.',
            'Compare reports only with identical set_level version and cohort.',
        ],
    )
