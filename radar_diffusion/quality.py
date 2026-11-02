"""Fixed, sequence-balanced validation generation; never reads the test split."""
import numpy as np
import torch
from .data import collate_frames
from .metrics import evaluate_cloud_pair, summarize_metric_rows


def generation_validation(model, dataset, device, samples=32, steps=50, seed=1234):
    if not len(dataset) or samples < 1:
        return None
    # A fixed number per sequence avoids selecting only the first action.
    active = [(start,end) for start,end in zip([0]+dataset.cumulative[:-1],dataset.cumulative)
              if end > start]
    chosen = [active[i] for i in np.unique(np.linspace(0,len(active)-1,min(samples,len(active)),dtype=int))]
    indices = []
    quota = max(1,samples//len(chosen))
    for start,end in chosen:
        indices.extend((start+np.linspace(0,end-start-1,min(quota,end-start)+2,dtype=int)[1:-1]).tolist())
    try:
        generator = torch.Generator(device=device).manual_seed(seed)
    except (RuntimeError, TypeError):
        generator = torch.Generator().manual_seed(seed)
    was_training = model.training
    model.eval()
    rows, count_errors = [], []
    norm = dataset.index['normalization']
    radar = dataset.index['radar_position_m']
    direction = (dataset.index.get('geometry') or {}).get('radar_direction',[0,0,-1])
    try:
        with torch.no_grad():
            for start in range(0,len(indices),4):
                raw=collate_frames([dataset[i] for i in indices[start:start+4]])
                batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
                geometry={k:batch[k] for k in ('joint_features','surface_features') if k in batch}
                result=model.sample(batch['features'],steps=steps,generator=generator,**geometry)
                for i in range(len(batch['counts'])):
                    center=raw['center'][i].numpy()
                    generated=result['points'][i][result['mask'][i]].cpu().numpy()*norm['xyz_scale']+center
                    reference=raw['points'][i][raw['mask'][i]].numpy()*norm['xyz_scale']+center
                    row=evaluate_cloud_pair(generated,reference,radar,direction)
                    row['condition_id']=f"{raw['sequence'][i]}/{int(raw['frame_index'][i])}"
                    rows.append(row)
                    count_errors.append(abs(int(result['counts'][i])-len(reference)))
    finally:
        model.train(was_training)
    summary=summarize_metric_rows(rows)
    return dict(conditions=len(rows),seed=seed,sampling_steps=steps,
                cohort=[r['condition_id'] for r in rows],count_mae=float(np.mean(count_errors)),
                spatial=summary,selection_metric='mean F1 at 10cm on fixed small validation cohort',
                selection_score=summary['f1_10cm']['mean'],
                scope='fixed validation subset; generation from noise with sampled N; no alignment')
