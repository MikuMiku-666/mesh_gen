"""Read-only CPU reference baselines for coarse-slot temporal diagnostics.

Samples GT budget clouds instead of decoding a checkpoint, so the coarse-slot
metrics from ``analyze_vqvae2_coarse.py`` can be read against two extremes:
independent per-frame resampling and nearest-GT tracking of fixed anchors.
Prints JSON to stdout; writes nothing.
"""

import argparse
import json
import sys
import time
import zlib

import numpy as np
from scipy.optimize import linear_sum_assignment


# Same anatomical proxies as the checkpoint diagnostics: not scatterer identities.
BODY_SEGMENTS = ((16, 18), (18, 20), (20, 22), (1, 4), (4, 7), (7, 10),
                 (17, 19), (19, 21), (21, 23), (2, 5), (5, 8), (8, 11),
                 (0, 3), (3, 6), (6, 9), (9, 12), (9, 13), (13, 16), (9, 14), (14, 17), (12, 15))
BODY_NAMES = ('l_upperarm', 'l_forearm', 'l_hand', 'l_thigh', 'l_shin', 'l_foot',
              'r_upperarm', 'r_forearm', 'r_hand', 'r_thigh', 'r_shin', 'r_foot',
              *('torso',) * 8, 'head')


def body_labels(centers, joints, radius=.25, margin=.02):
    segments = joints[np.asarray(BODY_SEGMENTS)]
    start, end = segments[:, 0], segments[:, 1]
    direction = end - start
    delta = centers[:, None] - start[None]
    fraction = np.sum(delta * direction, -1) / np.maximum(np.sum(direction**2, -1), 1e-12)
    distances = np.linalg.norm(delta - np.clip(fraction, 0, 1)[..., None] * direction, axis=-1)
    names = sorted(set(BODY_NAMES))
    grouped = np.stack([distances[:, np.asarray(BODY_NAMES) == name].min(-1) for name in names], -1)
    order = np.argsort(grouped, axis=-1)
    nearest = grouped[np.arange(len(centers)), order[:, 0]]
    gap = grouped[np.arange(len(centers)), order[:, 1]] - nearest
    labels = [names[i] if d <= radius else 'off_body' for i, d in zip(order[:, 0], nearest)]
    return labels, (nearest <= radius) & (gap >= margin)


def transition_metrics(previous, current):
    a, b = np.asarray(previous['centers']), np.asarray(current['centers'])
    cost = np.linalg.norm(a[:, None] - b[None], axis=-1)
    row, col = linear_sum_assignment(cost)
    identity = np.diag(cost)
    optimal = cost[row, col]
    confident = np.asarray(previous['confident']) & np.asarray(current['confident'])
    changed = [bool(left != right)
               for valid, left, right in zip(confident, previous['parts'], current['parts']) if valid]
    return dict(identity_step_mean_m=float(identity.mean()),
                assignment_step_mean_m=float(optimal.mean()),
                assignment_gain_mean_m=float((identity - optimal).mean()),
                reassigned_fraction=float(np.mean(col != row)),
                substantial_reassigned_fraction=float(np.mean((col != row) & (identity - optimal > .05))),
                switch_sum=float(sum(changed)), confident_sum=float(len(changed)))


def aggregate(items):
    keys = [key for key in items[0] if key not in ('switch_sum', 'confident_sum')]
    out = {key: float(np.mean([item[key] for item in items])) for key in keys}
    out['part_switch_pooled'] = float(sum(item['switch_sum'] for item in items)
                                      / max(1, sum(item['confident_sum'] for item in items)))
    out['confident_slots_mean'] = float(np.mean([item['confident_sum'] for item in items]))
    out['pairs'] = len(items)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--checkpoint', required=True,
                        help='Unused weights; supplies protocol, config and loader settings only')
    parser.add_argument('--max-clips', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--queries', type=int, default=32)
    args = parser.parse_args(argv)
    if args.max_clips < 1 or args.queries < 2:
        parser.error('max-clips and queries must be positive, queries at least two')
    sys.path.insert(0, '.')
    import torch
    from radar_diffusion.data_v5 import collate_clips
    from radar_diffusion.evaluate_v5 import cohort_indices
    from radar_diffusion.evaluate_vqvae2 import codec_dataset
    from radar_diffusion.train import load_checkpoint_file
    from radar_diffusion.vqvae2 import RadarVQVAEConfig
    torch.set_num_threads(1)
    started = time.monotonic()
    checkpoint = load_checkpoint_file(args.checkpoint)
    identity = checkpoint['identity']
    config = (RadarVQVAEConfig.from_checkpoint(identity['model'])
              if hasattr(RadarVQVAEConfig, 'from_checkpoint') else RadarVQVAEConfig(**identity['model']))
    data = identity['data']
    del checkpoint
    dataset = codec_dataset(args.cache, 'val', config, seed=data['seed'], voxel_m=data['voxel_m'],
                            stride=config.clip_frames, preload=False, memory_sequences=4)
    indices = cohort_indices(dataset, args.max_clips, args.seed)
    indices.sort(key=lambda index: (dataset.sequence_names[index], index))
    random_items, tracked_items = [], []
    seen_frames, seen_pairs = set(), set()
    for clip in indices:
        item = dataset[clip]
        batch = collate_clips([item])
        sequence = item['sequence']
        previous, track = None, None
        for frame in range(config.clip_frames):
            mask = batch['mask'][0, frame].numpy()
            frame_index = int(item['frame_index'][frame])
            if not mask.any():
                previous = None
                continue
            gt = batch['points'][0, frame].numpy()[mask] * config.xyz_scale
            joints = batch['joint_features'][0, frame, config.window // 2, :, :3].numpy() * config.xyz_scale
            query = min(args.queries, len(gt))
            rng = np.random.default_rng([args.seed, zlib.crc32(sequence.encode()), frame_index])
            random_centers = gt[rng.choice(len(gt), query, replace=False)]
            if track is None:
                track = gt[rng.choice(len(gt), query, replace=False)].copy()
            else:
                track = gt[((track[:, None] - gt[None]) ** 2).sum(-1).argmin(1)]
            random_labels, random_confident = body_labels(random_centers, joints)
            track_labels, track_confident = body_labels(track, joints)
            row = dict(frame=frame_index,
                       random=dict(centers=random_centers, parts=random_labels, confident=random_confident),
                       tracked=dict(centers=track.copy(), parts=track_labels, confident=track_confident))
            if (sequence, frame_index) not in seen_frames:
                seen_frames.add((sequence, frame_index))
            pair = (sequence, frame_index - 1, frame_index)
            if previous is not None and previous['frame'] == frame_index - 1 and pair not in seen_pairs:
                random_items.append(transition_metrics(previous['random'], row['random']))
                tracked_items.append(transition_metrics(previous['tracked'], row['tracked']))
                seen_pairs.add(pair)
            previous = row
    print(json.dumps(dict(pairs=len(seen_pairs), frames=len(seen_frames), queries=args.queries,
                          elapsed_seconds=round(time.monotonic() - started, 1),
                          random=aggregate(random_items), tracked=aggregate(tracked_items)), indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())