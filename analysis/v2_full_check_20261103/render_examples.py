"""Render fixed held-out action midpoints with the final full V2 checkpoint."""
import json
import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from radar_diffusion.data import collate_frames, relative_to_world, world_to_relative, standardize_features, standardize_geometry
from radar_diffusion.metrics import evaluate_cloud_pair
from radar_diffusion.train import load_model_checkpoint, make_generator, model_geometry_kwargs
from tools.visualize_generation import _validate_checkpoint_cache


def main():
    out = Path(__file__).resolve().parent / 'visual_examples'
    out.mkdir(exist_ok=True)
    device = torch.device('cuda')
    snapshot = np.load(io.BytesIO(base64.b64decode((out/'conditions.b64').read_text())), allow_pickle=False)
    index = json.loads(str(snapshot['index_json']))
    selected = json.loads(str(snapshot['records_json']))
    model, checkpoint, norm = load_model_checkpoint(out.parent/'checkpoints/last.pt', device)
    scale, radar, _, _ = _validate_checkpoint_cache(model, checkpoint, norm, index)
    seeds = (20261103, 20261104)
    colors = ('#747b85', '#147bc1', '#ea8a24')
    records, arrays = [], {}
    previous = np.load(out/'point_clouds.npz') if (out/'point_clouds.npz').exists() else None
    overview, axes = plt.subplots(2, 4, figsize=(16, 8), layout='constrained')
    for column, action in enumerate(('frontfall', 'bend', 'sit', 'walking')):
        # Preselected first validation sequence and accepted midpoint, as in the old review.
        record = next(r for r in selected if r['action']==action)
        name = record['sequence']
        center = snapshot[action+'_center']
        real = snapshot[action+'_world']
        item = dict(sequence=name, frame_index=record['frame_index'],
                    center=torch.from_numpy(center.copy()),
                    points=torch.from_numpy(world_to_relative(real,center,scale).astype(np.float32)),
                    counts=torch.tensor(len(real),dtype=torch.long),
                    features=torch.from_numpy(standardize_features(snapshot[action+'_features'],norm)),
                    joint_features=torch.from_numpy(standardize_geometry(snapshot[action+'_joints'],norm)),
                    surface_features=torch.from_numpy(standardize_geometry(snapshot[action+'_surfaces'],norm)))
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                 for k, v in collate_frames([item]).items()}
        center = item['center'].numpy()
        real = relative_to_world(item['points'].numpy(), center, scale)
        clouds, metrics = [real], []
        for seed_id, seed in enumerate(seeds):
            if previous is not None:
                cloud = previous[f'{action}_generated_{"ab"[seed_id]}'].copy()
            else:
                with torch.no_grad():
                    generated = model.sample(batch['features'], steps=50,
                        generator=make_generator(device, seed), **model_geometry_kwargs(batch))
                cloud = relative_to_world(generated['points'][0][generated['mask'][0]].cpu().numpy(), center, scale)
            clouds.append(cloud)
            metrics.append(evaluate_cloud_pair(cloud, real, radar_position=radar))
        all_points = np.concatenate([c for c in clouds if len(c)] + [center[None]])
        lower, upper = all_points.min(0), all_points.max(0)
        midpoint = (lower+upper)/2
        radius = max(float((upper-lower).max())/2 + .06, .15)
        limits = np.stack([midpoint-radius, midpoint+radius])
        labels = (f'Real radar | N={len(real)}',
                  f'Generated A | N={len(clouds[1])}', f'Generated B | N={len(clouds[2])}')
        fig = plt.figure(figsize=(12, 9), layout='constrained')
        for j, cloud in enumerate(clouds):
            ax = fig.add_subplot(2, 3, j+1, projection='3d')
            if len(cloud): ax.scatter(*cloud.T, c=colors[j], s=9, alpha=.65, depthshade=False)
            ax.scatter(*center, c='#9346a5', s=35, marker='D')
            ax.set(xlim=limits[:,0], ylim=limits[:,1], zlim=limits[:,2],
                   xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)', title=labels[j])
            ax.tick_params(labelsize=8)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis): axis.set_major_locator(MaxNLocator(4))
            ax.xaxis.labelpad=0; ax.yaxis.labelpad=0; ax.zaxis.labelpad=0
            ax.set_box_aspect((1,1,1)); ax.view_init(elev=20, azim=-60)
            side = fig.add_subplot(2, 3, j+4)
            if len(cloud): side.scatter(cloud[:,0], cloud[:,2], c=colors[j], s=12, alpha=.7)
            side.scatter(center[0], center[2], c='#9346a5', marker='D', s=35, label='SMPL Th')
            side.set(xlim=limits[:,0], ylim=limits[:,2], xlabel='World X (m)', ylabel='World Z (m)')
            side.set_aspect('equal'); side.grid(alpha=.2)
            if j: side.set_title(f"F1@10cm={metrics[j-1]['f1_10cm']*100:.1f}%\nCentroid error={metrics[j-1]['centroid_l2_m']*100:.1f} cm",fontsize=10)
            else: side.set_title('Side view (XZ)'); side.legend(fontsize=8)
        fig.suptitle(f'{action} | validation frame {item["frame_index"]} | final V2 step {checkpoint["step"]} (EMA)\n'
                     '50 DDIM steps; two independent samples; shared world axes; all points shown', fontsize=12)
        fig.savefig(out/f'{action}.png', dpi=145, bbox_inches='tight', pad_inches=.2); plt.close(fig)
        for row, (x,y) in enumerate(((0,1),(0,2))):
            ax = axes[row,column]
            for j, cloud in enumerate(clouds):
                if len(cloud): ax.scatter(cloud[:,x], cloud[:,y], c=colors[j], s=11, alpha=.55,
                                         label=('Real','Generated A','Generated B')[j])
            ax.scatter(center[x], center[y], c='#9346a5', marker='D', s=25, label='SMPL Th')
            pad = np.maximum((upper-lower)*.08, .05)
            ax.set(xlim=(lower[x]-pad[x],upper[x]+pad[x]), ylim=(lower[y]-pad[y],upper[y]+pad[y]),
                   xlabel='World X (m)', ylabel=f'World {"XYZ"[y]} (m)')
            ax.set_aspect('equal'); ax.grid(alpha=.2)
            if row==0: ax.set_title(f'{action}\nN real / A / B = {len(real)} / {len(clouds[1])} / {len(clouds[2])}')
            if row==0 and column==0: ax.legend(fontsize=8)
        records.append(dict(action=action, sequence=name, frame_index=int(item['frame_index']),
                            reference_count=len(real),generated_counts=[len(c) for c in clouds[1:]],
                            seeds=seeds,metrics=metrics))
        for j, cloud in enumerate(clouds): arrays[f'{action}_{("real","generated_a","generated_b")[j]}']=cloud
        print(action, 'counts', [len(c) for c in clouds], flush=True)
    overview.suptitle(f'Final V2 step {checkpoint["step"]} (EMA) | top: XY; bottom: XZ\n'
                      'Fixed validation action midpoints; 2 seeds; no alignment or outlier clipping', fontsize=12)
    overview.savefig(out/'overview.png', dpi=150); plt.close(overview)
    if previous is not None: previous.close()
    np.savez_compressed(out/'point_clouds.npz', **arrays)
    (out/'examples.json').write_text(json.dumps(dict(checkpoint_step=checkpoint['step'],
        weight_source='ema', sampling_steps=50, selection='first val sequence per action; accepted midpoint',
        examples=records),indent=2),encoding='utf-8')
    print('Saved to',out,flush=True)


if __name__ == '__main__':
    main()
