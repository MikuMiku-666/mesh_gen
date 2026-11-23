"""Read-only CPU diagnostics for the original all-free VQ-VAE folding decoder.

Works with the old server code through a coordinate-head hook; no modified
model files or GT-dependent inference inputs are needed. JSON goes to stdout.
Run from the repository root, or pipe this file to ``python -B -`` there.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


# Anatomical distance proxies, not scatterer identities or segmentation GT.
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
    """Geometric reassignment and confident anatomical transitions within a clip."""
    a, b = np.asarray(previous['centers']), np.asarray(current['centers'])
    cost = np.linalg.norm(a[:, None] - b[None], axis=-1)
    row, col = linear_sum_assignment(cost)
    identity = np.diag(cost)
    optimal = cost[row, col]
    confident = np.asarray(previous['confident']) & np.asarray(current['confident'])
    changed, arm_cross = [], []
    arms = {'l_upperarm', 'l_forearm', 'l_hand', 'r_upperarm', 'r_forearm', 'r_hand'}
    for valid, left, right in zip(confident, previous['parts'], current['parts']):
        changed.append(bool(left != right) if valid else None)
        arm_cross.append(bool(left in arms and right in arms and left[0] != right[0]) if valid else None)
    valid_changes = [x for x in changed if x is not None]
    return dict(identity_step_mean_m=float(identity.mean()), assignment_step_mean_m=float(optimal.mean()),
        assignment_gain_mean_m=float((identity - optimal).mean()),
        reassigned_fraction=float(np.mean(col != row)),
        substantial_reassigned_fraction=float(np.mean((col != row) & (identity - optimal > .05))),
        confident_part_switch_fraction=float(np.mean(valid_changes)) if valid_changes else None,
        confident_slots=int(confident.sum()), slot_part_changed=changed, slot_arm_cross=arm_cross,
        same_slot_step_m=identity.tolist(), permutation=col.tolist())


def frame_metrics(centers, final, gt):
    """All inputs in meters in the same frame; retains every GT row."""
    q = len(centers)
    patch = np.arange(len(final)) % q
    coarse_distance = np.linalg.norm(centers[:, None] - gt[None], axis=-1)
    fine_distance = np.linalg.norm(final[:, None] - gt[None], axis=-1)
    coarse_nearest, fine_nearest = coarse_distance.min(-1), fine_distance.min(-1)
    coarse_mass = np.mean(coarse_distance <= .15, axis=-1)
    gt_distance = np.linalg.norm(gt[:, None] - gt[None], axis=-1)
    gt_mass = np.mean(gt_distance <= .15, axis=-1)
    offsets = np.linalg.norm(final - centers[patch], axis=-1)
    group_centroid_offsets, group_fine_distance = [], []
    for slot in range(q):
        children = patch == slot
        group_centroid_offsets.append(float(np.linalg.norm(final[children].mean(0) - centers[slot])))
        group_fine_distance.append(float(fine_nearest[children].mean()))
    return dict(coarse_gt_distance_m=coarse_nearest.tolist(), coarse_mass15=coarse_mass.tolist(),
        patch_centroid_offset_m=group_centroid_offsets, patch_final_gt_distance_m=group_fine_distance,
        coarse_to_gt_mean_m=float(coarse_nearest.mean()), coarse_to_gt_p90_m=float(np.quantile(coarse_nearest, .9)),
        coarse_within_10cm_fraction=float(np.mean(coarse_nearest <= .1)),
        coarse_within_20cm_fraction=float(np.mean(coarse_nearest <= .2)),
        coarse_zero_gt_mass15_fraction=float(np.mean(coarse_mass == 0)),
        coarse_gt_mass15_mean=float(coarse_mass.mean()), gt_query_mass15_mean=float(gt_mass.mean()),
        coarse_near_dense_gt_fraction=float(np.mean((coarse_nearest <= .1) &
            (gt_mass[coarse_distance.argmin(-1)] >= np.quantile(gt_mass, .75)))),
        gt_to_coarse_mean_m=float(coarse_distance.min(0).mean()),
        final_to_gt_mean_m=float(fine_nearest.mean()), gt_to_final_mean_m=float(fine_distance.min(0).mean()),
        fine_offset_mean_m=float(offsets.mean()), fine_offset_p90_m=float(np.quantile(offsets, .9)),
        patch_centroid_offset_mean_m=float(np.mean(group_centroid_offsets)),
        far_coarse_close_children_fraction=float(np.mean((coarse_nearest > .2) & (np.asarray(group_fine_distance) <= .1))))


def stats(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), mean=float(a.mean()), median=float(np.median(a)),
        p90=float(np.quantile(a, .9)), p95=float(np.quantile(a, .95)), max=float(a.max())) if len(a) else dict(n=0)


def summarize(rows):
    if not rows:
        return {}
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and k not in ('frame', 'budget', 'clip')]
    return {k: stats([r.get(k) for r in rows]) for k in keys}


def analyze(args):
    import torch
    sys.path.insert(0, str(Path.cwd()))
    from radar_diffusion.data_v5 import collate_clips
    from radar_diffusion.evaluate_v5 import cohort_indices
    from radar_diffusion.evaluate_vqvae2 import PROTOCOL, codec_dataset
    from radar_diffusion.train import cache_manifest, load_checkpoint_file
    from radar_diffusion.vqvae2 import RadarVQVAE2, RadarVQVAEConfig

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    checkpoint = load_checkpoint_file(args.checkpoint)
    identity = checkpoint['identity']
    index = json.loads((args.cache / 'index.json').read_text())
    if checkpoint.get('protocol') != PROTOCOL or identity['cache_fingerprint'] != cache_manifest(args.cache, index)['fingerprint']:
        raise ValueError('checkpoint protocol/cache fingerprint mismatch')
    saved = identity['model']
    if saved.get('limb_region_queries', False):
        raise ValueError('this experiment requires the all-free baseline decoder')
    config = (RadarVQVAEConfig.from_checkpoint(saved) if hasattr(RadarVQVAEConfig, 'from_checkpoint')
              else RadarVQVAEConfig(**saved))
    model = RadarVQVAE2(config).cpu().eval()
    model.load_state_dict(checkpoint['model_state_dict'])
    data = identity['data']
    dataset = codec_dataset(args.cache, args.split, config, seed=data['seed'], voxel_m=data['voxel_m'],
        stride=config.clip_frames, preload=False, memory_sequences=4)
    indices = cohort_indices(dataset, args.max_clips, args.seed)
    # Keep the same balanced cohort but group disk accesses by sequence.
    indices.sort(key=lambda i: (dataset.sequence_names[i], i))
    captured = {}
    handle = model.decoder.coarse_xyz.register_forward_hook(
        lambda module, inputs, output: captured.update(centers=output.detach().clone()))
    rows, transitions, examples = [], [], []
    seen_frames, seen_pairs = set(), set()
    empty_frames = 0
    with torch.inference_mode():
        for clip_no, clip_index in enumerate(indices):
            item = dataset[clip_index]
            batch = collate_clips([item])
            result = model(batch)
            centers = captured['centers'].reshape(config.clip_frames, config.coarse_points, 3).numpy() * config.xyz_scale
            sequence = item['sequence']
            previous = None
            for f in range(config.clip_frames):
                frame = int(item['frame_index'][f])
                valid = batch['mask'][0, f].numpy()
                if not valid.any():
                    empty_frames += 1
                    previous = None
                    continue
                gt = batch['points'][0, f].numpy()[valid] * config.xyz_scale
                final = result['points'][0, f].numpy()[result['mask'][0, f].numpy()] * config.xyz_scale
                if len(final) < config.coarse_points:
                    raise ValueError('baseline diagnostics require all coarse slots to have output children')
                joints = batch['joint_features'][0, f, config.window // 2, :, :3].numpy() * config.xyz_scale
                labels, confident = body_labels(centers[f], joints)
                row = dict(sequence=sequence, frame=frame, clip=clip_index, budget=int(item['budget']),
                    centers=centers[f].tolist(), parts=labels, confident=confident.tolist(),
                    joints=joints.tolist(), th_m=item['center'][f].tolist(),
                    confident_part_fraction=float(confident.mean()), off_body_fraction=float(np.mean(np.asarray(labels) == 'off_body')),
                    **frame_metrics(centers[f], final, gt))
                row['raw_gt_to_coarse_mean_m'] = float(np.linalg.norm(centers[f][:, None] -
                    item['raw_points'][f].numpy()[None] * config.xyz_scale, axis=-1).min(0).mean())
                if (sequence, frame) not in seen_frames:
                    rows.append(row)
                    seen_frames.add((sequence, frame))
                    example = dict(sequence=sequence, frame=frame, budget=int(item['budget']),
                        gt=gt.tolist(), final=final.tolist(), centers=centers[f].tolist(), joints=joints.tolist(),
                        score=row['fine_offset_mean_m'])
                    examples.append(example)
                    examples = sorted(examples, key=lambda x: x['score'], reverse=True)[:8]
                pair = (sequence, frame - 1, frame)
                if previous is not None and previous['frame'] == frame - 1 and pair not in seen_pairs:
                    transitions.append(dict(sequence=sequence, frame=frame, clip=clip_index,
                                            **transition_metrics(previous, row)))
                    seen_pairs.add(pair)
                previous = row
            if (clip_no + 1) % 8 == 0:
                print(f'{clip_no + 1}/{len(indices)} clips; {len(rows)} frames; {time.monotonic()-started:.1f}s', file=sys.stderr, flush=True)
    handle.remove()
    if not rows:
        raise ValueError('no nonempty frames')
    per_sequence = {s: summarize([r for r in rows if r['sequence'] == s]) for s in sorted({r['sequence'] for r in rows})}
    macro = {k: stats([s[k]['mean'] for s in per_sequence.values() if s[k]['n']]) for k in summarize(rows)}
    slot_summary = []
    for slot in range(config.coarse_points):
        changes = [t['slot_part_changed'][slot] for t in transitions]
        crosses = [t['slot_arm_cross'][slot] for t in transitions]
        slot_summary.append(dict(slot=slot, gt_distance_m=stats([r['coarse_gt_distance_m'][slot] for r in rows]),
            patch_centroid_offset_m=stats([r['patch_centroid_offset_m'][slot] for r in rows]),
            gt_mass15=stats([r['coarse_mass15'][slot] for r in rows]),
            step_m=stats([t['same_slot_step_m'][slot] for t in transitions]),
            part_switch=stats(changes), left_right_arm_switch=stats(crosses),
            parts=dict((name, sum(r['parts'][slot] == name for r in rows)) for name in sorted({r['parts'][slot] for r in rows}))))
    return dict(version='vqvae2_coarse_slots_v1', checkpoint=str(args.checkpoint), step=checkpoint['step'],
        split=args.split, seed=args.seed, selected_indices=indices, clips=len(indices), frames=len(rows),
        empty_frames=empty_frames, sequences=len(per_sequence), pairs=len(transitions), elapsed_seconds=time.monotonic()-started,
        definition=dict(coordinates='Meters relative to known frame Th; no GT-centroid alignment. Temporal matching removes global Th translation.',
            reference='All valid budget-canonical GT points. Raw GT coverage also reported.',
            anatomy='Nearest named SMPL segment, <=25cm, runner-up part margin >=2cm for switches; proxy only.',
            assignment='Hungarian Euclidean matching in Th-relative coordinates. Substantial requires >5cm gain; not proof of identity swap.',
            density='GT mass within 15cm of query; GT-query reference includes its own row. No uniform target.',
            limitation='GT-latent reconstruction; within-clip transitions only; no ground-truth scatterer identities; no stability claim from low motion alone.'),
        overall=summarize(rows), sequence_macro=macro, per_sequence=per_sequence,
        by_budget={str(b): summarize([r for r in rows if r['budget'] == b]) for b in sorted({r['budget'] for r in rows})},
        temporal=summarize(transitions), slots=slot_summary, examples=examples, frames_detail=rows, transitions_detail=transitions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--max-clips', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261116)
    args = parser.parse_args()
    if args.max_clips < 1:
        parser.error('--max-clips must be positive for this bounded CPU diagnostic')
    with redirect_stdout(sys.stderr):
        report = analyze(args)
    print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()
