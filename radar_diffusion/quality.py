"""Fixed expanded generation validation using the shared offline protocol."""
from collections import defaultdict

import torch
from .data import collate_frames
from .evaluation_protocol import (stratified_indices, sample_condition, generation_summary,
                                  to_world, DEFAULT_SEED)
from .set_metrics import condition_stratum, set_level_summary


def generation_validation(model, dataset, device, samples=128, steps=50, seed=DEFAULT_SEED,
                          repeats=2, cohort_seed=DEFAULT_SEED):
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
    summary = generation_summary(rows,steps,seed,cohort_seed,radar=radar,direction=direction)
    summary['set_level'] = set_level_summary(rows,reference_world,generated_world,strata,
        radar,direction,seed=seed)
    return summary
