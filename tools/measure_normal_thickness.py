"""Measure how clouds scatter along the posed SMPL surface normal.

Compares the canonical GT cloud and the VQ-VAE 2 reconstruction of the same
validation clips. Reads caches, one checkpoint and the SMPL asset; writes
nothing unless --json is given.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT))

from radar_diffusion.data_v5 import collate_clips
from radar_diffusion.evaluate_v5 import cohort_indices, to_device
from radar_diffusion.evaluate_vqvae2 import codec_dataset
from radar_diffusion.geometry import SMPLGeometry
from radar_diffusion.train import load_checkpoint_file, resolve_device
from radar_diffusion.vqvae2 import RadarVQVAE2, RadarVQVAEConfig


SHARES_M = (0.02, 0.03, 0.05, 0.10)


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def surface_planes(mesh):
    triangles = mesh['vertices'][mesh['faces']]
    return triangles.mean(1), unit(np.cross(triangles[:, 1] - triangles[:, 0],
                                            triangles[:, 2] - triangles[:, 0]))


def normal_offset(points, centroids, normals):
    """Signed offset to the nearest face plane, positive along its normal."""
    chunk = max(1, 4_000_000 // max(1, len(centroids)))
    offsets, nearest_normals = [], []
    for start in range(0, len(points), chunk):
        block = points[start:start + chunk]
        nearest = ((block[:, None] - centroids[None]) ** 2).sum(-1).argmin(-1)
        offsets.append(((block - centroids[nearest]) * normals[nearest]).sum(-1))
        nearest_normals.append(normals[nearest])
    if not offsets:
        return np.zeros(0), np.zeros((0, 3))
    return np.concatenate(offsets), np.concatenate(nearest_normals)


def stacked_pairs(points, normals, tangential_m=.02, normal_m=.03):
    """Pairs that differ mostly along one normal: stacked at different heights."""
    if len(points) < 2:
        return 0
    delta = points[:, None] - points[None]
    along = (delta * normals[:, None]).sum(-1)
    tangential_squared = (delta ** 2).sum(-1) - along ** 2
    stacked = (tangential_squared < tangential_m ** 2) & (np.abs(along) > normal_m)
    return int(stacked.sum()) // 2


def frame_thickness(points, mask, center, scale, centroids, normals):
    world = points[mask] * scale + center
    if not len(world):
        return None
    offset, nearest = normal_offset(world, centroids, normals)
    return offset, stacked_pairs(world, nearest)


def summarize(rows):
    if not rows:
        return dict(frames=0)
    signed = np.concatenate([row['offset'] for row in rows])
    absolute = np.abs(signed)
    frame_abs = [np.abs(row['offset']).mean() for row in rows]
    frame_bias = [row['offset'].mean() for row in rows]
    frame_std = [row['offset'].std() for row in rows]
    pairs = np.asarray([row['pairs'] for row in rows])
    return dict(
        frames=len(rows), points=int(absolute.size),
        signed_mean_mm=float(signed.mean() * 1e3),
        signed_median_mm=float(np.median(signed) * 1e3),
        outside=float((signed > 0).mean()),
        median_mm=float(np.percentile(absolute, 50) * 1e3),
        p90_mm=float(np.percentile(absolute, 90) * 1e3),
        p99_mm=float(np.percentile(absolute, 99) * 1e3),
        share={f'over_{int(t * 100)}cm': float((absolute > t).mean()) for t in SHARES_M},
        frame_abs_mm=float(np.mean(frame_abs) * 1e3),
        frame_bias_mm=float(np.mean(np.abs(frame_bias)) * 1e3),
        frame_std_mm=float(np.mean(frame_std) * 1e3),
        stacked_pairs=float(pairs.mean()),
        stacked_frames=float((pairs > 0).mean()))


def describe(name, summary):
    if not summary['frames']:
        return f'{name}: no frames'
    shares = '/'.join(f'{100 * value:.1f}' for value in summary['share'].values())
    return (f"{name}: |d| mm median {summary['median_mm']:.1f} p90 {summary['p90_mm']:.1f} "
            f"p99 {summary['p99_mm']:.1f} | signed mean {summary['signed_mean_mm']:.1f} "
            f"median {summary['signed_median_mm']:.1f} outside {100 * summary['outside']:.0f}% | "
            f">2/3/5/10cm {shares}% | "
            f"frame |bias| {summary['frame_bias_mm']:.1f} spread {summary['frame_std_mm']:.1f} | "
            f"stacked {summary['stacked_pairs']:.2f}/frame in {100 * summary['stacked_frames']:.0f}% frames")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--smpl-model', required=True, type=Path)
    parser.add_argument('--source-root', type=Path, help='Defaults to the cache index source_root')
    parser.add_argument('--clips', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args(argv)
    if args.clips < 1 or args.batch_size < 1:
        parser.error('clips and batch size must be positive')
    torch.set_num_threads(1)
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    saved = load_checkpoint_file(args.checkpoint)
    config = RadarVQVAEConfig(**saved['identity']['model'])
    data = saved['identity']['data']
    device = resolve_device(args.device)
    model = RadarVQVAE2(config).to(device)
    model.load_state_dict(saved['model_state_dict'])
    model.eval()
    dataset = codec_dataset(args.cache, 'val', config, seed=data['seed'], voxel_m=data['voxel_m'],
                            stride=config.clip_frames, preload=False,
                            memory_sequences=data['memory_sequences'])
    indices = cohort_indices(dataset, args.clips, args.seed)
    scale = index['normalization']['xyz_scale']
    geometry = SMPLGeometry(str(args.smpl_model), surface_points=index['geometry']['surface_points'])
    root = Path(args.source_root or index['source_root'])
    offsets, base_arrays, documents = {}, {}, {}
    total = 0
    for name in dataset.base.names:
        offsets[name] = total
        total += index['sequences'][name]['samples']
    rows = {'gt': [], 'pred': []}
    batches = (len(indices) + args.batch_size - 1) // args.batch_size
    with torch.inference_mode():
        for start in range(0, len(indices), args.batch_size):
            chunk = [dataset[indices[item]]
                     for item in range(start, min(start + args.batch_size, len(indices)))]
            batch = collate_clips(chunk)
            output = model(to_device(batch, device))
            predicted = output['points'].cpu().numpy()
            predicted_mask = output['mask'].cpu().numpy()
            observed = batch['points'].numpy()
            observed_mask = batch['mask'].numpy()
            budget = batch['budget'].numpy()
            center = batch['center'].numpy()
            for row in range(len(chunk)):
                clip = indices[start + row]
                name = dataset.sequence_names[clip]
                local = dataset.starts[clip] - offsets[name]
                if name not in base_arrays:
                    with np.load(dataset.root / index['sequences'][name]['file'],
                                 allow_pickle=False) as stream:
                        base_arrays[name] = dict(centers=stream['centers'].copy(),
                                                 frame_indices=stream['frame_indices'].copy())
                    document = json.loads((root / name / 'smpl' / 'smpl.json')
                                          .read_text(encoding='utf-8-sig'))
                    documents[name] = document['frames']
                for frame in range(dataset.frames):
                    position = int(base_arrays[name]['centers'][local + frame])
                    record = documents[name][position]
                    if record.get('frame_index') != int(base_arrays[name]['frame_indices'][position]):
                        raise ValueError(f'{name}: raw SMPL labels are not aligned at frame {position}')
                    centroids, normals = surface_planes(geometry.world_mesh(record))
                    for kind, points, mask in (
                            ('gt', observed[row, frame], observed_mask[row, frame]),
                            ('pred', predicted[row, frame], predicted_mask[row, frame])):
                        result = frame_thickness(points, mask, center[row, frame], scale,
                                                 centroids, normals)
                        if result is not None:
                            offset, pairs = result
                            rows[kind].append(dict(budget=int(budget[row]), offset=offset,
                                                   pairs=pairs))
            print(f'batch {start // args.batch_size + 1}/{batches}', flush=True)
    summaries = {kind: summarize(items) for kind, items in rows.items()}
    print(f"checkpoint step {saved.get('step')} | clips {len(indices)} | "
          f"gt frames {summaries['gt'].get('frames')} pred frames {summaries['pred'].get('frames')} | "
          f"surface {len(geometry.faces)} faces | scale {scale:.4f}")
    for kind in ('gt', 'pred'):
        print(describe(kind, summaries[kind]))
    if summaries['gt'].get('median_mm', 0) > 100:
        print('warning: GT median normal distance is large; check mesh/translation alignment')
    by_budget = {}
    for tier in sorted({row['budget'] for row in rows['gt']}):
        parts = {kind: summarize([row for row in rows[kind] if row['budget'] == tier])
                 for kind in ('gt', 'pred')}
        if parts['gt']['frames'] < 20:
            continue
        by_budget[str(tier)] = parts
        print(f"tier {tier}: " + ' | '.join(describe(kind, parts[kind]) for kind in ('gt', 'pred')))
    if args.json:
        args.json.write_text(json.dumps(dict(checkpoint=str(args.checkpoint), step=saved.get('step'),
                                             clips=len(indices), summary=summaries,
                                             by_budget=by_budget), indent=2), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())