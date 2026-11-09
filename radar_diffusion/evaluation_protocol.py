"""Shared generation protocol for online selection and offline evaluation."""
from __future__ import annotations
import hashlib
import json
from collections import Counter, defaultdict
import numpy as np
import torch
from .data import RadarFrameDataset, MODEL_CONDITION_KEYS
from .metrics import (evaluate_cloud_pair, summarize_metric_rows,
                      CHAMFER_TAIL_KEYS, REFERENCE_DENSITY_KEYS, reference_distribution_standard)

PROTOCOL_VERSION = "generation_v2_condition_seed_sequence_macro"
DEFAULT_SEED = 20261103

def stratified_indices(dataset: RadarFrameDataset, limit: int, seed: int) -> list[int]:
    """Select a seeded sample proportionally within sequences, not a prefix."""
    total = len(dataset)
    if limit <= 0 or limit >= total:
        return list(range(total))
    strata: list[tuple[int, int]] = []
    start = 0
    for end in dataset.cumulative:
        if end > start:
            strata.append((start, end))
        start = end
    if not strata:
        return []

    rng = np.random.default_rng(seed)
    if limit < len(strata):
        sizes = np.asarray([end - start for start, end in strata], dtype=np.float64)
        probabilities = sizes / sizes.sum()
        chosen = rng.choice(len(strata), size=limit, replace=False, p=probabilities)
        selections = []
        for stratum_id in chosen:
            start, end = strata[int(stratum_id)]
            selections.append(int(rng.integers(start, end)))
        return sorted(selections)

    sizes = np.asarray([end - start for start, end in strata], dtype=np.int64)
    ideal = limit * sizes / sizes.sum()
    allocation = np.minimum(np.floor(ideal).astype(np.int64), sizes)
    allocation = np.maximum(allocation, 1)
    while int(allocation.sum()) < limit:
        available = np.flatnonzero(allocation < sizes)
        if not len(available):
            break
        deficits = ideal[available] - allocation[available]
        best = available[deficits == deficits.max()]
        allocation[int(rng.choice(best))] += 1
    while int(allocation.sum()) > limit:
        available = np.flatnonzero(allocation > 1)
        if not len(available):
            available = np.flatnonzero(allocation > 0)
        deficits = ideal[available] - allocation[available]
        best = available[deficits == deficits.min()]
        allocation[int(rng.choice(best))] -= 1

    selections: list[int] = []
    for (start, end), quota in zip(strata, allocation):
        if quota:
            selections.extend(rng.choice(np.arange(start, end), size=int(quota), replace=False).tolist())
    return sorted(int(index) for index in selections)


def condition_seed(seed, condition_id, sample_id):
    data = f'{seed}|{condition_id}|{sample_id}'.encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little') % (2**63-1)


def to_world(points, center, xyz_scale):
    """Selected normalized model-space points -> world meters."""
    selected = points.detach().cpu().numpy() if isinstance(points, torch.Tensor) else points
    origin = center.detach().cpu().numpy() if isinstance(center, torch.Tensor) else center
    return (np.asarray(selected, dtype=np.float64) * float(xyz_scale)
            + np.asarray(origin, dtype=np.float64))


def sample_condition(model, batch, i, steps, seed, sample_id, normalization, radar, direction):
    """One condition per RNG stream, independent of outer batch size/order."""
    sequence = str(batch['sequence'][i])
    frame = int(batch['frame_index'][i])
    identity = f'{sequence}:{frame}'
    draw_seed = condition_seed(seed, identity, sample_id)
    device = batch['features'].device
    try:
        generator = torch.Generator(device=device).manual_seed(draw_seed)
    except (RuntimeError, TypeError):
        generator = torch.Generator().manual_seed(draw_seed)
    geometry = {k:batch[k][i:i+1] for k in MODEL_CONDITION_KEYS if k in batch}
    result = model.sample(batch['features'][i:i+1], steps=steps, generator=generator, **geometry)
    generated = result['points'][0][result['mask'][0]]
    reference = batch['points'][i][batch['mask'][i]]
    if len(generated) != int(result['counts'][0]):
        raise ValueError('Generated mask/count disagree')
    scale = float(normalization['xyz_scale'])
    center = batch['center'][i].detach().cpu().numpy().astype(np.float64)
    world = to_world(generated, center, scale)
    truth = to_world(reference, center, scale)
    row = evaluate_cloud_pair(world,truth,radar,direction)
    digest = hashlib.sha256(np.round(truth,6).tobytes()+np.round(center,6).tobytes()).hexdigest()
    row.update(condition_id=identity,sequence=sequence,frame_index=frame,sample_id=sample_id,
               generation_seed=draw_seed,reference_digest=digest,
               generated_point_count=len(generated),reference_point_count=len(reference),
               count_absolute_error=abs(len(generated)-len(reference)))
    n = len(reference)
    row['reference_count_bin'] = ('0' if n==0 else '1-63' if n<64 else
                                  '64-127' if n<128 else '128-255' if n<256 else '256+')
    # Spatial F1 remains undefined for two empty clouds; selection explicitly
    # counts a correct empty decision as 1 and a one-sided empty failure as 0.
    row['selection_f1_10cm'] = row['f1_10cm'] if row['f1_10cm'] is not None else row['empty_match']
    return generated, reference, world, row


def generation_summary(rows, steps, seed, cohort_seed, split='val', radar=None, direction=None):
    by_sequence = defaultdict(list)
    references, counts = Counter(), Counter()
    cohort = {}
    for row in rows:
        by_sequence[row['sequence']].append(row)
        references[row['reference_point_count']] += 1
        counts[row['generated_point_count']] += 1
        cohort[row['condition_id']] = row['reference_digest']
    sequence_metric_keys = ('selection_f1_10cm', 'chamfer_m', *CHAMFER_TAIL_KEYS,
        'centroid_l2_m', 'f1_5cm', 'f1_10cm', 'f1_20cm', 'voxel_iou_10cm',
        'count_absolute_error', *REFERENCE_DENSITY_KEYS)
    summaries = {k:summarize_metric_rows(v, metric_keys=sequence_metric_keys)
        for k,v in sorted(by_sequence.items())}
    macro = {}
    for key in sequence_metric_keys:
        values = [v[key]['mean'] for v in summaries.values() if v[key]['mean'] is not None]
        macro[key] = dict(mean=float(np.mean(values)) if values else None,sequences=len(values))
    repeat_scores = []
    for sample_id in sorted({r['sample_id'] for r in rows}):
        values = []
        for seq in by_sequence.values():
            values.append(float(np.mean([r['selection_f1_10cm'] for r in seq if r['sample_id']==sample_id])))
        repeat_scores.append(float(np.mean(values)))
    repeats = max((r['sample_id']+1 for r in rows),default=0)
    definition = dict(version=PROTOCOL_VERSION,split=split,cohort_seed=cohort_seed,
        radar_position_m=np.asarray(radar,dtype=float).tolist() if radar is not None else None,
        radar_direction=np.asarray(direction,dtype=float).tolist() if direction is not None else None,
        sampling_seed=seed,sampling_steps=steps,samples_per_condition=repeats,
        cohort=[dict(condition_id=k,reference_digest=v) for k,v in sorted(cohort.items())],
        primary_metric='sequence_macro_selection_f1_10cm',
        aggregation='mean seeds per condition, mean conditions per sequence, mean sequences',
        double_empty_selection_score=1.,single_empty_selection_score=0.,
        sampling='one independent hash-seeded RNG stream per condition and repeat; one condition per sample call')
    fingerprint = hashlib.sha256(json.dumps(definition,sort_keys=True).encode()).hexdigest()
    w1 = None
    if rows:
        nr = len(rows)
        w1 = float(sum(abs(sum(n for k,n in references.items() if k<=i)/nr-
                           sum(n for k,n in counts.items() if k<=i)/nr)
                       for i in range(max(max(references),max(counts)))))
    return dict(protocol=definition,protocol_fingerprint=fingerprint,
        reference_distribution_standard=reference_distribution_standard(),
        selection_interpretation='F1 is a coverage-based candidate selector, not a complete measure of conditional radar distribution quality; inspect GT-matched density, position and count metrics together.',
        conditions=len(cohort),generated_samples=len(rows),sequences=len(by_sequence),
        cohort=list(sorted(cohort)),samples_per_condition=repeats,seed=seed,cohort_seed=cohort_seed,
        sampling_steps=steps,selection_metric='sequence macro empty-aware F1@10cm',
        selection_score=macro['selection_f1_10cm']['mean'],sequence_macro=macro,
        per_sequence=summaries,repeat_selection_scores=repeat_scores,
        repeat_score_std=float(np.std(repeat_scores)) if repeat_scores else None,
        count_mae=float(np.mean([r['count_absolute_error'] for r in rows])) if rows else None,
        count_w1=w1,spatial=summarize_metric_rows(rows),condition_samples=rows,
        scope='fixed validation generation protocol; world coordinates; no alignment; no best-of-seeds')

