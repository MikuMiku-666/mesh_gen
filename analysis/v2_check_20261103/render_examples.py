"""Preselected action midpoints, world coordinates, no alignment or point clipping."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radar_diffusion.data import RadarFrameDataset, collate_frames, relative_to_world
from radar_diffusion.train import load_model_checkpoint, make_generator, model_geometry_kwargs


def main():
    out = Path(__file__).resolve().parent
    dataset = RadarFrameDataset('Z:/workspace/mesh_gen/data_cache/single_person_v2', 'val')
    model, cp, norm = load_model_checkpoint(out/'checkpoints/last.pt', torch.device('cuda'))
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    metadata, arrays = [], {}
    for col, action in enumerate(('frontfall', 'bend', 'sit', 'walking')):
        name = next(n for n in dataset.names if f'_move_{action}_' in n)
        i = dataset.names.index(name)
        start = dataset.cumulative[i-1] if i else 0
        count = dataset.cumulative[i]-start
        item = dataset[start + count//2]
        raw = collate_frames([item])
        batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
        center = item['center'].numpy()
        real = relative_to_world(item['points'].numpy(), center, norm['xyz_scale'])
        generated = []
        for seed in (20261103, 20261104):
            with torch.no_grad():
                result = model.sample(batch['features'], steps=50,
                    generator=make_generator(torch.device('cuda'), seed), **model_geometry_kwargs(batch))
            generated.append(relative_to_world(result['points'][0][result['mask'][0]].cpu().numpy(), center, norm['xyz_scale']))
        all_points = np.concatenate([real] + generated)
        metadata.append(dict(sequence=name, frame_index=item['frame_index'], reference_count=len(real),
                             generated_counts=[len(x) for x in generated]))
        arrays[f'{action}_real'] = real
        for seed, cloud in enumerate(generated):
            arrays[f'{action}_generated_{seed}'] = cloud
        for row, (x, y, y_label) in enumerate(((0, 1, 'Y'), (0, 2, 'Z'))):
            ax = axes[row, col]
            ax.scatter(real[:, x], real[:, y], s=12, c='#888888', alpha=.65, label='Real')
            for j, cloud in enumerate(generated):
                ax.scatter(cloud[:, x], cloud[:, y], s=9, c=('#137cbd', '#f08c21')[j],
                           alpha=.50, label=f'Generated seed {j+1}')
            ax.scatter(center[x], center[y], marker='D', s=35, c='#883e8b', label='SMPL Th')
            low, high = all_points[:, [x, y]].min(0)-.05, all_points[:, [x, y]].max(0)+.05
            ax.set_xlim(low[0], high[0]); ax.set_ylim(low[1], high[1])
            ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.2)
            ax.set_xlabel('World X (m)'); ax.set_ylabel(f'World {y_label} (m)')
            if row == 0:
                ax.set_title(f'{action}; frame {item["frame_index"]}\nN real={len(real)}, generated={len(generated[0])}/{len(generated[1])}')
            if col == 0 and row == 0:
                ax.legend(fontsize=8)
        print('Rendered', name, flush=True)
    fig.suptitle('V2 step 20000, EMA: held-out action midpoints, 2 independent seeds, 50 DDIM steps\nAbsolute world coordinates; shared axes within each action; no centering, alignment, or outlier clipping', fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93)); fig.savefig(out/'generation_examples.png', dpi=150); plt.close(fig)
    np.savez_compressed(out/'generation_examples.npz', **arrays)
    (out/'generation_examples.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    log = json.loads((out/'training_summary.json').read_text())
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    val, gen = log['validation'], log['generation']
    ax[0].plot([r['step'] for r in val], [r['diffusion_loss'] for r in val]);ax[0].set_title('Validation v-MSE')
    ax[1].plot([r['step'] for r in gen], [r['f1_10cm'] for r in gen]);ax[1].set_title('Generated F1 @ 10 cm (31 fixed conditions)')
    ax[2].plot([r['step'] for r in gen], [r['chamfer_m'] for r in gen]);ax[2].set_title('Generated Chamfer (m)')
    for a in ax:
        a.set_xlabel('Optimizer step');a.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/'training_curves.png', dpi=150);plt.close(fig)


if __name__ == '__main__':
    main()
