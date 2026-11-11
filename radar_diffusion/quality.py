"""Fixed expanded generation validation using the shared offline protocol."""
from collections import defaultdict
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import Subset
from tqdm import tqdm
from .data import collate_frames, MODEL_CONDITION_KEYS
from .evaluation_protocol import (stratified_indices, sample_condition, generation_summary,
                                  condition_seed, to_world, DEFAULT_SEED)
from .set_metrics import condition_stratum, set_level_summary
from .metrics import batched_squared_chamfer


def generation_validation(model, dataset, device, samples=128, steps=50, seed=DEFAULT_SEED,
                          repeats=2, cohort_seed=DEFAULT_SEED, split='val'):
    if not len(dataset) or samples < 1:
        return None
    if repeats < 1:
        raise ValueError('repeats must be positive')
    indices = stratified_indices(dataset, samples, cohort_seed)
    was_training = model.training
    model.eval()
    rows = []
    reference_world, strata = {}, {}
    generated_world = defaultdict(list)
    norm = dataset.index['normalization']
    radar = dataset.index['radar_position_m']
    direction = (dataset.index.get('geometry') or {}).get('radar_direction',[0,0,-1])
    try:
        with torch.no_grad():
            for index in indices:
                raw = collate_frames([dataset[index]])
                batch = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
                for sample_id in range(repeats):
                    _, _, world, row = sample_condition(model,batch,0,steps,seed,sample_id,norm,radar,direction)
                    rows.append(row)
                    condition_id = row['condition_id']
                    if condition_id not in reference_world:
                        reference_world[condition_id] = to_world(
                            raw['points'][0][raw['mask'][0]], raw['center'][0], norm['xyz_scale'])
                        strata[condition_id] = condition_stratum(
                            row['sequence'], reference_world[condition_id], radar)
                    generated_world[condition_id].append(world)
    finally:
        model.train(was_training)
    summary = generation_summary(rows,steps,seed,cohort_seed,split=split,radar=radar,direction=direction)
    summary['set_level'] = set_level_summary(rows,reference_world,generated_world,strata,
        radar,direction,seed=seed)
    return summary


def generation_chamfer_validation(model, dataset, device, *, samples=0, steps=50,
                                   seed=DEFAULT_SEED, repeats=1, cohort_seed=DEFAULT_SEED,
                                   batch_size=8, workers=0, prefetch_factor=2, split='test',
                                   show_progress=False, fixed512=None):
    """Select autonomous variable-count D2M generation by full-point squared CD."""
    from .train import _loader, make_generator

    indices = stratified_indices(dataset, samples, cohort_seed)
    if not indices:
        return None
    loader = _loader(Subset(dataset, indices), batch_size, workers, device,
                     seed=seed, prefetch_factor=prefetch_factor)
    scale = float(dataset.index['normalization']['xyz_scale'])
    rows, cohort = [], {}
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), tqdm(loader, desc=f'{split} generation CD', unit='batch',
                                   dynamic_ncols=True, position=1, leave=False,
                                   disable=not show_progress) as progress:
            for raw in progress:
                features = raw['features'].to(device, non_blocking=True)
                geometry = {k: raw[k].to(device, non_blocking=True)
                            for k in MODEL_CONDITION_KEYS if k in raw}
                reference = raw['points'].to(device, non_blocking=True).float()
                reference_mask = raw['mask'].to(device, non_blocking=True)
                identities = []
                for i, sequence in enumerate(raw['sequence']):
                    identity = f'{sequence}:{int(raw["frame_index"][i])}'
                    identities.append(identity)
                    points = raw['points'][i][raw['mask'][i]].numpy()
                    cohort[identity] = hashlib.sha256(points.tobytes()).hexdigest()
                for sample_id in range(repeats):
                    noise, uniforms = [], []
                    for identity in identities:
                        generator = make_generator(device, condition_seed(seed, identity, sample_id))
                        uniforms.append(torch.rand((), generator=generator, device=generator.device).to(device))
                        noise.append(torch.randn((model.config.max_points, 3), generator=generator,
                                                  device=generator.device).to(device))
                    result = model.sample(features, count_uniform=torch.stack(uniforms), steps=steps,
                                          initial_noise=torch.stack(noise), **geometry)
                    generated_counts = result['mask'].sum(1)
                    reference_counts = reference_mask.sum(1)
                    if not torch.equal(generated_counts, result['counts']):
                        raise ValueError('Generated mask and point count disagree')
                    cd = batched_squared_chamfer(result['points'].float(), reference,
                                                 result['mask'], reference_mask) * scale**2
                    values = cd.cpu().tolist()
                    if fixed512 is not None:
                        comparison_batch = dict(raw, features=features, points=reference,
                                                mask=reference_mask, **geometry)
                        fixed512.add_batch(model, comparison_batch, result, scale=scale,
                                           steps=steps, sample_id=sample_id, native_cd=values)
                    for identity, value, generated_n, reference_n in zip(
                            identities, values, generated_counts.cpu().tolist(),
                            reference_counts.cpu().tolist(), strict=True):
                        if generated_n and reference_n and not np.isfinite(value):
                            raise ValueError('Nonfinite variable-count generation Chamfer')
                        rows.append(dict(condition_id=identity, sample_id=sample_id,
                                         generated_point_count=generated_n, reference_point_count=reference_n,
                                         chamfer_l2_m2=value if generated_n and reference_n else None,
                                         empty_mismatch=bool(generated_n == 0) != bool(reference_n == 0)))
                progress.set_postfix(frames=f'{len(cohort)}/{len(indices)}',
                                     generated_max=int(generated_counts.max().item()))
    finally:
        model.train(was_training)
    defined = [row['chamfer_l2_m2'] for row in rows if row['chamfer_l2_m2'] is not None]
    mean_cd = float(np.mean(defined)) if defined else None
    empty_mismatches = sum(row['empty_mismatch'] for row in rows)
    score = None if empty_mismatches else -(mean_cd if mean_cd is not None else 0.)
    protocol = dict(version='generation_d2m_variable_count_l2_cd_v1', split=split,
                    primary_metric='frame_mean_bidirectional_squared_chamfer_m2',
                    selection_direction='minimize', count='autonomously sampled from model', sampling_steps=steps,
                    seed=seed, cohort_seed=cohort_seed, repeats=repeats,
                    evaluation_batch_size=batch_size, reference_sampling='all measured points',
                    empty_policy='CD undefined for empty pairs; one-sided empties prevent checkpoint selection; all matched empties score zero',
                    coordinates='original world coordinates; common annotation translation cancels in distances',
                    cohort=[dict(condition_id=k, reference_digest=v) for k, v in sorted(cohort.items())])
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    report = dict(protocol=protocol, protocol_fingerprint=fingerprint,
                selection_metric='negative frame-mean D2M variable-count squared CD in m^2',
                selection_score=score, chamfer_l2_m2=mean_cd,
                cd_defined_samples=len(defined), empty_mismatches=empty_mismatches,
                count_mae=float(np.mean([abs(r['generated_point_count'] - r['reference_point_count']) for r in rows])),
                conditions=len(cohort), generated_samples=len(rows),
                condition_samples=rows,
                selection_interpretation='Autonomous counts and full measured clouds; inspect count MAE and empty mismatches alongside CD.')
    if fixed512 is not None:
        report['mmwaveflow_fixed512'] = fixed512.report(dataset.index, split=split, steps=steps,
                                                       selected_conditions=len(indices), cohort_seed=cohort_seed)
    return report
