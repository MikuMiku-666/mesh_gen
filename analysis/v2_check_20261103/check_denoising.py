"""Read-only run diagnosis; artifacts stay local. Not a training entry point."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radar_diffusion.data import RadarFrameDataset, collate_frames
from radar_diffusion.train import load_model_checkpoint, make_generator, model_geometry_kwargs


def main():
    out = Path(__file__).resolve().parent
    data = RadarFrameDataset('Z:/workspace/mesh_gen/data_cache/single_person_v2', 'val')
    items = []
    chosen = np.unique(np.linspace(0, len(data.names)-1, 10, dtype=int))
    for sequence_id in chosen:
        start = data.cumulative[sequence_id-1] if sequence_id else 0
        end = data.cumulative[sequence_id]
        for q in (.2, .5, .8):
            item = data[start + round((end-start-1)*q)]
            if int(item['counts']) > 0:
                items.append(item)
        print('Read diagnostic sequence:', data.names[sequence_id], flush=True)
    batch = collate_frames(items)
    features, clean, mask, counts = [batch[k].cuda() for k in ('features', 'points', 'mask', 'counts')]
    geo = {k: v.cuda() for k, v in model_geometry_kwargs(batch).items()}
    scale = data.index['normalization']['xyz_scale']
    rows = []
    with torch.no_grad():
        for name in ('last', 'best_generated'):
            model, cp, norm = load_model_checkpoint(out/'checkpoints'/f'{name}.pt', torch.device('cuda'))
            assert norm == data.index['normalization']
            for timestep in (100, 250, 500, 750, 999):
                a_bar = model.alpha_bars[timestep]
                a, b = a_bar.sqrt(), (1-a_bar).sqrt()
                eps = torch.randn(clean.shape, device='cuda', generator=make_generator(torch.device('cuda'), 20261103+timestep))
                noisy = (a*clean+b*eps).masked_fill(~mask[..., None], 0)
                ts = torch.full((len(items),), timestep, dtype=torch.long, device='cuda')
                v = model.predict_v(noisy, ts, features, counts, mask, **geo)
                restored, _ = model.v_to_x0_epsilon(noisy, v, a_bar)
                shuffled_v = model.predict_v(noisy, ts, features.roll(1, 0), counts, mask,
                    **{k: value.roll(1, 0) for k, value in geo.items()})
                shuffled, _ = model.v_to_x0_epsilon(noisy, shuffled_v, a_bar)
                # Posterior mean for a unit-Gaussian x0 prior, in normalized coordinates.
                gaussian = a*noisy
                def mse(prediction):
                    return ((prediction-clean).square().masked_fill(~mask[..., None], 0).sum((1, 2))
                            / (3*counts)).mean()
                model_mse, shuffled_mse, gaussian_mse = [float(mse(p)) for p in (restored, shuffled, gaussian)]
                rows.append(dict(checkpoint=name, checkpoint_step=cp['step'], diffusion_step=timestep,
                    x0_coordinate_rmse_m=scale*np.sqrt(model_mse),
                    shuffled_condition_coordinate_rmse_m=scale*np.sqrt(shuffled_mse),
                    gaussian_prior_coordinate_rmse_m=scale*np.sqrt(gaussian_mse)))
            del model
    report = dict(scope='30 fixed nonempty validation frames across 10 sequences; controlled noise reconstruction uses true N and point correspondence; condition permutation is an OOD diagnostic',
                  conditions=[f"{x['sequence']}/{x['frame_index']}" for x in items], rows=rows)
    (out/'denoising.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['rows'], indent=2), flush=True)


if __name__ == '__main__':
    main()
