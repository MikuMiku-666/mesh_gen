"""Small reproducible held-out noise-prediction and autonomous-generation check.

Reads an existing checkpoint/cache. Outputs diagnostics locally, never trains.
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import collate_frames, standardize_features
from radar_diffusion.train import load_model_checkpoint, make_generator, resolve_device


def per_frame_mse(error, mask, counts):
    return error.square().masked_fill(~mask[..., None], 0).sum((1, 2))/(3*counts.clamp_min(1))


def chamfer(a, b):
    if not len(a) or not len(b):
        return None
    distance = torch.cdist(a, b)
    return float(.5*(distance.min(1).values.mean()+distance.min(0).values.mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--cache', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='auto')
    p.add_argument('--sequences', type=int, default=10)
    p.add_argument('--seed', type=int, default=20261102)
    args = p.parse_args()
    device = resolve_device(args.device)
    model, checkpoint, norm = load_model_checkpoint(args.checkpoint, device)
    index = json.loads((args.cache/'index.json').read_text(encoding='utf-8'))
    if norm != index['normalization'] or checkpoint['feature_version'] != index['feature_version']:
        raise ValueError('Checkpoint/cache feature normalization mismatch')
    names = index['splits']['val']
    selected = [names[i] for i in np.unique(np.linspace(0, len(names)-1, min(args.sequences, len(names)), dtype=int))]
    items = []
    for name in selected:
        with np.load(BytesIO((args.cache/index['sequences'][name]['file']).read_bytes()), allow_pickle=False) as z:
            d = {k:z[k] for k in ('features','centers','translations','attributes','offsets','frame_indices')}
        centers = d['centers']
        half = index['window']//2
        for q in (.2, .5, .8):
            c = int(centers[round((len(centers)-1)*q)])
            xyz = d['attributes'][d['offsets'][c]:d['offsets'][c+1], :3]
            if not len(xyz):
                continue
            items.append(dict(features=torch.from_numpy(standardize_features(d['features'][c-half:c+half+1], norm)),
                points=torch.from_numpy(((xyz-d['translations'][c])/norm['xyz_scale']).astype(np.float32)),
                counts=torch.tensor(len(xyz), dtype=torch.long),
                center=torch.from_numpy(d['translations'][c].copy()),
                sequence=name, frame_index=int(d['frame_indices'][c])))
        print('Read held-out samples:', name, flush=True)
    batch = collate_frames(items)
    features, clean, mask, counts = [batch[k].to(device) for k in ('features','points','mask','counts')]
    levels = [0, 50, 100, 250, 500, 750, model.config.diffusion_steps-1]
    levels = sorted(set(s for s in levels if s < model.config.diffusion_steps))
    scale = norm['xyz_scale']
    # Select the illustration by point count, before observing model errors.
    display = int((counts.float()-150).abs().argmin())
    rows, illustration = [], None
    with torch.no_grad():
        for s in levels:
            metrics = []
            for repeat in range(2):
                generator = make_generator(device, args.seed+s*10+repeat)
                epsilon = torch.randn(clean.shape, device=device, generator=generator)
                abar = model.alpha_bars[s]
                a, b = abar.sqrt(), (1-abar).sqrt()
                noisy = (a*clean+b*epsilon).masked_fill(~mask[...,None], 0)
                ts = torch.full((len(items),), s, device=device, dtype=torch.long)
                estimate = model.predict_noise(noisy, ts, features, counts, mask)
                shuffled = model.predict_noise(noisy, ts, features.roll(1,0), counts, mask)
                gaussian = b*noisy  # Generic unit-Gaussian prior; not a learned radar model.
                mse = per_frame_mse(estimate-epsilon, mask, counts)
                raw_mse = per_frame_mse(epsilon, mask, counts)
                gauss_mse = per_frame_mse(gaussian-epsilon, mask, counts)
                shuffled_mse = per_frame_mse(shuffled-epsilon, mask, counts)
                metrics.append([float(x.mean()) for x in (mse, raw_mse, gauss_mse, shuffled_mse)])
                if s == 250 and repeat == 0:
                    valid = mask[display]
                    illustration = dict(clean=clean[display][valid].cpu().numpy()*scale,
                        noisy=(noisy[display][valid]/a).cpu().numpy()*scale,
                        restored=((noisy-b*estimate)/a)[display][valid].cpu().numpy()*scale)
            values = np.mean(metrics, axis=0)
            factor = float((1-abar)/abar)*scale**2
            rows.append(dict(diffusion_step=s, alpha_bar=float(abar),
                epsilon_mse_model=float(values[0]), epsilon_mse_zero_predictor=float(values[1]),
                epsilon_mse_gaussian_prior=float(values[2]), epsilon_mse_shuffled_condition=float(values[3]),
                reconstruction_coordinate_rmse_m=float(np.sqrt(factor*values[0])),
                zero_predictor_coordinate_rmse_m=float(np.sqrt(factor*values[1])),
                gaussian_prior_coordinate_rmse_m=float(np.sqrt(factor*values[2]))))
            print('Noise level checked:', s, 'model MSE', round(float(values[0]), 5), flush=True)
        generated = model.sample(features, steps=50, generator=make_generator(device, args.seed+123))
        gaussian_generator = make_generator(device, args.seed+124)
        free_metrics = []
        for i in range(len(items)):
            output = generated['points'][i][generated['mask'][i]]*scale
            target = clean[i][mask[i]]*scale
            prior = torch.randn(output.shape, device=device, generator=gaussian_generator)*scale
            free_metrics.append(dict(sequence=items[i]['sequence'], frame_index=items[i]['frame_index'],
                true_count=int(counts[i]), generated_count=int(generated['counts'][i]),
                chamfer_generated_m=chamfer(output, target),
                chamfer_same_count_gaussian_m=chamfer(prior, target)))
            if i == display and illustration is not None:
                illustration['generated'] = output.cpu().numpy()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint=str(args.checkpoint), checkpoint_step=checkpoint['step'],
        samples=len(items), sequences=selected, split='val', seed=args.seed,
        noise_levels=rows, autonomous_generation=free_metrics,
        autonomous_chamfer_mean_m=float(np.mean([x['chamfer_generated_m'] for x in free_metrics if x['chamfer_generated_m'] is not None])),
        same_count_gaussian_chamfer_mean_m=float(np.mean([x['chamfer_same_count_gaussian_m'] for x in free_metrics if x['chamfer_same_count_gaussian_m'] is not None])),
        limitations=['Small fixed validation sample, not full-test generation quality.',
            'Noise-reconstruction uses true point counts and artificial correspondence.',
            'Gaussian prior is a weak generic baseline, not a radar simulator.',
            'Shuffled conditions can be out of distribution; diagnostic only.'])
    (args.output/'diagnostic.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if illustration is not None:
        np.savez(args.output/'illustration.npz', **illustration)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(14,7))
        titles = [('clean','Real radar'),('noisy','Added noise, s=250'),('restored','One-step reconstruction'),('generated','Autonomous generation')]
        for row,(i,j,label) in enumerate([(0,1,'Y'),(0,2,'Z')]):
            all_points = np.concatenate(list(illustration.values()))
            low, high = all_points[:,[i,j]].min(0)-.05, all_points[:,[i,j]].max(0)+.05
            for col,(key,title) in enumerate(titles):
                ax = axes[row,col]; cloud=illustration[key]
                ax.scatter(cloud[:,i],cloud[:,j],s=5,alpha=.65)
                ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_aspect('equal',adjustable='box')
                ax.set_xlabel('X relative to SMPL Th (m)');ax.set_ylabel(label+' relative to SMPL Th (m)')
                if row==0:ax.set_title(title+f'\nN={len(cloud)}')
                ax.grid(alpha=.2)
        fig.suptitle(f"Held-out sample: {items[display]['sequence']}, frame {items[display]['frame_index']}\nReconstruction knows N; autonomous generation samples N. Shared axes; no point matching across generated frames.",fontsize=10)
        fig.tight_layout(rect=(0,0,1,.91));fig.savefig(args.output/'comparison.png',dpi=150);plt.close(fig)
        fig, axes = plt.subplots(2, 3, figsize=(12,7))
        for row,(i,j,label) in enumerate([(0,1,'Y'),(0,2,'Z')]):
            all_points = np.concatenate([illustration[key] for key,_ in titles[:3]])
            low,high=all_points[:,[i,j]].min(0)-.05,all_points[:,[i,j]].max(0)+.05
            for col,(key,title) in enumerate(titles[:3]):
                ax=axes[row,col];cloud=illustration[key]
                ax.scatter(cloud[:,i],cloud[:,j],s=7,alpha=.65)
                ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_aspect('equal',adjustable='box')
                ax.set_xlabel('X relative to SMPL Th (m)');ax.set_ylabel(label+' relative to SMPL Th (m)')
                if row==0: ax.set_title(title)
                ax.grid(alpha=.2)
        fig.suptitle('Controlled denoising of a held-out real radar frame (known count)\nNot autonomous generation; all columns use shared axes.',fontsize=11)
        fig.tight_layout(rect=(0,0,1,.91));fig.savefig(args.output/'denoising.png',dpi=150);plt.close(fig)
    print(json.dumps({k:v for k,v in report.items() if k not in {'autonomous_generation','noise_levels','limitations'}},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
