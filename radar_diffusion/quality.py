"""Fixed expanded generation validation using the shared offline protocol."""
from collections import defaultdict
import hashlib
import json

import numpy as np
import torch
from torch.utils.data import Subset
from .data import collate_frames, MODEL_CONDITION_KEYS
from .evaluation_protocol import (stratified_indices, sample_condition, generation_summary,
                                  condition_seed, to_world, DEFAULT_SEED)
from .set_metrics import condition_stratum, set_level_summary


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
                                   batch_size=8, workers=0, prefetch_factor=2, split='test'):
    """Select D2M generation by frame-mean, bidirectional squared CD at fixed N=512."""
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
        with torch.no_grad():
            for raw in loader:
                features = raw['features'].to(device, non_blocking=True)
                geometry = {k: raw[k].to(device, non_blocking=True)
                            for k in MODEL_CONDITION_KEYS if k in raw}
                references, identities = [], []
                for i, sequence in enumerate(raw['sequence']):
                    identity = f'{sequence}:{int(raw["frame_index"][i])}'
                    identities.append(identity)
                    points = raw['points'][i][raw['mask'][i]].numpy()
                    if len(points) == 0:
                        raise ValueError('Fixed-512 comparison requires nonempty reference clouds')
                    rng = np.random.default_rng(condition_seed(seed, 'reference:' + identity, 0))
                    if len(points) > 512:
                        chosen = rng.choice(len(points), 512, replace=False)
                    else:
                        repeat, remainder = divmod(512, len(points))
                        chosen = np.concatenate((np.tile(np.arange(len(points)), repeat),
                                                 rng.choice(len(points), remainder, replace=False)))
                    reference = points[chosen]
                    references.append(torch.from_numpy(reference))
                    cohort[identity] = hashlib.sha256(reference.tobytes()).hexdigest()
                reference = torch.stack(references).to(device, non_blocking=True)
                counts = torch.full((len(identities),), 512, dtype=torch.long, device=device)
                for sample_id in range(repeats):
                    noise = []
                    for identity in identities:
                        generator = make_generator(device, condition_seed(seed, identity, sample_id))
                        noise.append(torch.randn((512, 3), generator=generator,
                                                  device=generator.device).to(device))
                    result = model.sample(features, counts=counts, steps=steps,
                                          initial_noise=torch.stack(noise), **geometry)
                    if result['points'].shape != reference.shape or not bool(result['mask'].all()):
                        raise ValueError('Fixed-512 generation returned inconsistent points or masks')
                    distances = torch.cdist(result['points'].float(), reference.float()).square()
                    cd = (distances.amin(2).mean(1) + distances.amin(1).mean(1)) * scale**2
                    values = cd.cpu().tolist()
                    if not np.isfinite(values).all():
                        raise ValueError('Nonfinite fixed-512 generation Chamfer')
                    rows.extend(dict(condition_id=identity, sample_id=sample_id, chamfer_l2_m2=value)
                                for identity, value in zip(identities, values, strict=True))
    finally:
        model.train(was_training)
    mean_cd = float(np.mean([row['chamfer_l2_m2'] for row in rows]))
    protocol = dict(version='generation_d2m_fixed512_l2_cd_v1', split=split,
                    primary_metric='frame_mean_bidirectional_squared_chamfer_m2',
                    selection_direction='minimize', count=512, sampling_steps=steps,
                    seed=seed, cohort_seed=cohort_seed, repeats=repeats,
                    evaluation_batch_size=batch_size, reference_sampling='uniform subsample or repeat to 512',
                    coordinates='original world coordinates; common annotation translation cancels in distances',
                    cohort=[dict(condition_id=k, reference_digest=v) for k, v in sorted(cohort.items())])
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    return dict(protocol=protocol, protocol_fingerprint=fingerprint,
                selection_metric='negative frame-mean D2M fixed-512 squared CD in m^2',
                selection_score=-mean_cd, chamfer_l2_m2=mean_cd,
                conditions=len(cohort), generated_samples=len(rows),
                condition_samples=rows,
                selection_interpretation='Fixed-512 geometry comparison; variable-count distribution is evaluated separately.')
