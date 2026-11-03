"""Fixed expanded generation validation using the shared offline protocol."""
import torch
from .data import collate_frames
from .evaluation_protocol import stratified_indices, sample_condition, generation_summary, DEFAULT_SEED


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
    norm = dataset.index['normalization']
    radar = dataset.index['radar_position_m']
    direction = (dataset.index.get('geometry') or {}).get('radar_direction',[0,0,-1])
    try:
        with torch.no_grad():
            for index in indices:
                raw = collate_frames([dataset[index]])
                batch = {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
                for sample_id in range(repeats):
                    _, _, _, row = sample_condition(model,batch,0,steps,seed,sample_id,norm,radar,direction)
                    rows.append(row)
    finally:
        model.train(was_training)
    return generation_summary(rows,steps,seed,cohort_seed,radar=radar,direction=direction)
