"""Measure validation clip continuity and compare inference-only noise coupling."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import wasserstein_distance
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset, relative_to_world
from radar_diffusion.density import hard_local_counts
from radar_diffusion.evaluation_protocol import condition_seed
from radar_diffusion.metrics import (SPATIAL_METRIC_KEYS, evaluate_cloud_pair,
                                     summarize_metric_rows, reference_distribution_standard)
from radar_diffusion.train import load_model_checkpoint, resolve_device, model_geometry_kwargs
from tools.render_sequence_batch import choose_clip
from tools.render_sequence_video import pack_clouds, select_clip
from tools.visualize_generation import _validate_checkpoint_cache


MODES = ('independent', 'count', 'noise', 'both')
LAGS = (1, 2, 5)
SCALES = (.05, .10, .20)
DEFAULT_CLIPS = (
    'normal_fzz_people1_fast_move_walking_001',
    'normal_sjy_people1_fast_move_waving_001',
    'fall_fzz_people1_fast_move_frontfall_001',
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def plan_clips(dataset, specifications, frames):
    clips = []
    for spec in specifications:
        name, separator, start = spec.partition(':')
        if name not in dataset.names:
            raise ValueError(f'Clip must belong to val: {name}')
        first = int(start) if separator else choose_clip(
            dataset.root, dataset.index['sequences'][name], frames,
            float(dataset.index.get('max_gap_seconds', .25)))['start_frame']
        indices, _, times = select_clip(dataset, name, first, frames)
        clips.append((dict(sequence=name, start_frame=first, frames=len(indices)), indices, times))
    return clips


def innovations(seed, sequence, frame, repeats, max_points):
    identity = f'{sequence}:{frame}'
    count_rng = np.random.default_rng(condition_seed(seed, identity, 'temporal_count'))
    point_rng = np.random.default_rng(condition_seed(seed, identity, 'temporal_noise'))
    return count_rng.standard_normal(repeats), point_rng.standard_normal(
        (repeats, max_points, 3), dtype=np.float32)


def ar_step(previous, innovation, rho):
    return innovation if previous is None else rho * previous + math.sqrt(1 - rho**2) * innovation


def sampling_modes(args):
    configs = {mode: dict(count=mode in ('count', 'both'),
                          noise=mode in ('noise', 'both'), rho=args.rho)
               for mode in dict.fromkeys(['independent', *args.modes])}
    for rho in getattr(args, 'noise_rhos', None) or []:
        name = 'noise_rho_' + str(float(rho)).replace('.', 'p')
        configs[name] = dict(count=False, noise=True, rho=rho)
    return configs


def cloud_stats(points, anchors, radius):
    tensor = torch.as_tensor(points)[None]
    mask = torch.ones((1, len(points)), dtype=torch.bool)
    counts = hard_local_counts(tensor, mask, torch.as_tensor(anchors)[None], radius)[0].numpy()
    centroid = points.mean(axis=0) if len(points) else np.full(3, np.nan)
    regions = counts / len(points) if len(points) else np.full_like(counts, np.nan)
    return np.r_[len(points), centroid, counts, regions]


def voxel_mass(points, scale):
    if not len(points):
        return {}
    keys, counts = np.unique(np.floor(points.astype(np.float64) / scale).astype(np.int64),
                             axis=0, return_counts=True)
    return dict(zip(map(tuple, keys), counts / len(points)))


def mass_tv(a, b):
    if not a and not b:
        return np.nan
    if not a or not b:
        return 1.
    return .5 * sum(abs(a.get(k, 0.) - b.get(k, 0.)) for k in a.keys() | b.keys())


def summary(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    valid = values[np.isfinite(values)]
    if not len(valid):
        return dict(n=0, skipped=len(values), mean=None, median=None, p95=None)
    return dict(n=len(valid), skipped=len(values) - len(valid), mean=float(valid.mean()),
                median=float(np.median(valid)), p95=float(np.quantile(valid, .95)))


def lag_metrics(stats, clouds, region_count):
    frames, repeats = stats.shape[:2]
    grids = [[voxel_mass(c, scale) for c in clouds] for scale in SCALES]
    results = {}
    for lag in LAGS:
        if lag >= frames:
            continue
        delta = stats[lag:] - stats[:-lag]
        metrics = dict(count_delta=delta[..., 0], abs_count_delta=np.abs(delta[..., 0]),
                       centroid_shift_m=np.linalg.norm(delta[..., 1:4], axis=-1),
                       region_count_l1=np.abs(delta[..., 4:4+region_count]).sum(-1),
                       region_mass_tv=.5 * np.abs(delta[..., 4+region_count:]).sum(-1))
        for scale, grid in zip(SCALES, grids):
            changes = [mass_tv(grid[i], grid[i+lag*repeats]) for i in range((frames-lag)*repeats)]
            metrics[f'world_mass_tv_{round(scale*100)}cm'] = np.asarray(changes).reshape(-1, repeats)
        results[lag] = metrics
    return results


def describe_lags(results, times):
    return {str(lag): dict(dt_seconds=summary(times[lag:] - times[:-lag]),
                           **{name: summary(value) for name, value in metrics.items()})
            for lag, metrics in results.items()}


def compare_lags(generated, reference):
    comparison = {}
    for lag, metrics in generated.items():
        comparison[str(lag)] = {}
        for name, draws in metrics.items():
            truth = np.broadcast_to(reference[lag][name], draws.shape)
            valid = np.isfinite(draws) & np.isfinite(truth)
            g, r = draws[valid], truth[valid]
            comparison[str(lag)][name] = dict(
                pairs=int(valid.sum()), skipped=int(valid.size-valid.sum()),
                mean_generated_minus_gt=float((g-r).mean()) if len(g) else None,
                change_distribution_w1=float(wasserstein_distance(g, r)) if len(g) else None)
    return comparison


def decompose(stats, region_count):
    """Finite-repeat correction for squared change under independent sampling."""
    groups = {'count': stats[..., :1], 'centroid_m': stats[..., 1:4],
              'region_counts': stats[..., 4:4+region_count],
              'region_mass': stats[..., 4+region_count:]}
    result = {}
    repeats = stats.shape[1]
    for name, values in groups.items():
        # Use a common, fully defined repeat cohort for all terms of each pair.
        complete = np.isfinite(values).all(axis=(1, 2))
        mean = values.mean(axis=1)
        variance = values.var(axis=1, ddof=1).sum(axis=1)
        result[name] = {}
        for lag in LAGS:
            if lag >= len(values):
                continue
            ok = complete[lag:] & complete[:-lag]
            noise = np.where(ok, variance[lag:] + variance[:-lag], np.nan)
            drift = np.where(ok, np.square(mean[lag:] - mean[:-lag]).sum(-1), np.nan) - noise/repeats
            result[name][str(lag)] = dict(
                sampling_squared_change=summary(noise),
                corrected_mean_squared_change=summary(drift),
                expected_total_squared_change=summary(noise + drift),
                negative_corrected_pairs=int(np.count_nonzero(drift < 0)))
    return result


def plot_clip(path, times, truth, generated, auxiliary, region_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = times - times[0]
    scores = truth[:, 0, 4:4+region_count-1].mean(0)
    regions = list(np.argsort(-scores, kind='stable')[:2]) + [region_count-1]
    columns = [0] + [4+region_count+int(r) for r in regions]
    labels = ['Total count'] + [f'Anchor {r} mass fraction' for r in regions[:-1]] + ['Unmatched mass fraction']
    figure, axes = plt.subplots(len(columns), 1, sharex=True, figsize=(12, 9))
    for axis, col, label in zip(axes, columns, labels):
        axis.plot(x, truth[:, 0, col], color='black', label='GT')
        for mode, values in generated.items():
            draws = values[..., col]
            count = np.isfinite(draws).sum(axis=1)
            mean = np.divide(np.nansum(draws, axis=1), count,
                             out=np.full(len(x), np.nan), where=count > 0)
            line, = axis.plot(x, mean, label=f'{mode} draw mean', alpha=.85)
            if mode == 'independent':
                low = np.where(count > 0, np.min(np.where(np.isfinite(draws), draws, np.inf), axis=1), np.nan)
                high = np.where(count > 0, np.max(np.where(np.isfinite(draws), draws, -np.inf), axis=1), np.nan)
                axis.fill_between(x, low, high, color=line.get_color(), alpha=.13)
                axis.plot(x, draws[:, 0], color=line.get_color(), alpha=.38, lw=.8, label='independent draw 0')
        if col == 0:
            axis.plot(x, auxiliary[:, 0], ':', label='count head expectation')
        axis.set_ylabel(label)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel('Elapsed time (s)')
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


@torch.inference_mode()
def run_clip(args, out, model, dataset, clip, indices, times, device, scale, radar, direction):
    sequence = clip['sequence']
    name = f"{sequence}_{clip['start_frame']}"
    configs = sampling_modes(args)
    modes = list(configs)
    clouds = {mode: [] for mode in modes}
    stats = {mode: [] for mode in modes}
    quality = {mode: [] for mode in modes}
    truth, truth_stats, auxiliary, frame_ids, surface_world = [], [], [], [], []
    translations, joint_velocities, surface_velocities = [], [], []
    states = {mode: (None, None) for mode in modes}
    radius = model.config.local_radius_m
    for index in tqdm(indices, desc=name, unit='frame'):
        item = dataset[index]
        fid = item['frame_index']
        frame_ids.append(fid)
        center = item['center'].numpy()
        anchors = relative_to_world(item['surface_features'][:, :3].numpy(), center, scale)
        target = relative_to_world(item['points'].numpy(), center, scale)
        truth.append(target)
        truth_stats.append(cloud_stats(target, anchors, radius))
        surface_world.append(anchors)
        translations.append(center)
        joint_velocities.append(item['joint_features'][dataset.index['window']//2, :, 14:17].numpy())
        surface_velocities.append(item['surface_features'][:, 18:21].numpy())
        feature, joint, surface = (item[k].unsqueeze(0).to(device)
                                   for k in ('features', 'joint_features', 'surface_features'))
        geometry = model_geometry_kwargs({k: v.unsqueeze(0).to(device)
                                          for k,v in item.items() if isinstance(v, torch.Tensor)})
        condition = model._prepare_condition(feature, **geometry)
        probs = model.count_head(condition.count_feature).double().softmax(-1)[0]
        counts = torch.arange(len(probs), device=device)
        expected = (probs * counts).sum()
        variance = (probs * (counts-expected).square()).sum()
        auxiliary.append(np.r_[float(expected), float(variance), condition.intensity[0].cpu().numpy(),
                               condition.occupancy_logits[0].sigmoid().cpu().numpy(),
                               item['surface_features'][:, 21].numpy()])
        count_i, point_i = innovations(args.seed, sequence, fid, args.repeats, model.config.max_points)
        for mode, config in configs.items():
            previous_count, previous_points = states[mode]
            count_state = ar_step(previous_count, count_i, config['rho']) if config['count'] else count_i
            point_state = ar_step(previous_points, point_i, config['rho']) if config['noise'] else point_i
            states[mode] = count_state, point_state
            uniforms = ndtr(count_state)
            uniforms = torch.from_numpy(np.minimum(uniforms, np.nextafter(1., 0.)))
            noise = torch.from_numpy(point_state)
            frame_stats = []
            for start in range(0, args.repeats, args.batch_size):
                end = min(start+args.batch_size, args.repeats)
                size = end-start
                result = model.sample(feature.expand(size, -1, -1), steps=args.steps,
                                      **{k:v.expand(size, *v.shape[1:]) for k,v in geometry.items()},
                                      count_uniform=uniforms[start:end], initial_noise=noise[start:end])
                for points, n in zip(result['points'].cpu().numpy(), result['counts'].tolist()):
                    cloud = relative_to_world(points[:n], center, scale)
                    clouds[mode].append(cloud)
                    frame_stats.append(cloud_stats(cloud, anchors, radius))
                    quality[mode].append(dict(evaluate_cloud_pair(cloud, target, radar, direction),
                                              condition_id=fid, abs_count_error=abs(n-len(target))))
            stats[mode].append(frame_stats)

    real = np.asarray(truth_stats)[:, None, :]
    generated = {mode: np.asarray(values) for mode, values in stats.items()}
    aux = np.asarray(auxiliary)
    regions = model.config.surface_points + 1
    truth_points, truth_offsets = pack_clouds(truth)
    arrays = dict(frame_indices=np.asarray(frame_ids), timestamps=times, anchors_world=np.asarray(surface_world),
                  gt_points=truth_points, gt_offsets=truth_offsets, gt_statistics=real, auxiliary=aux,
                  translations_world=np.asarray(translations), joint_velocity_world=np.asarray(joint_velocities),
                  surface_velocity_world=np.asarray(surface_velocities))
    reference_lags = lag_metrics(real, truth, regions)
    report = dict(clip=clip, reference_temporal=describe_lags(reference_lags, times),
                  modes={}, independent_squared_change=decompose(generated['independent'], regions))
    for mode, values in generated.items():
        points, offsets = pack_clouds(clouds[mode])
        arrays.update({f'{mode}_points': points, f'{mode}_offsets': offsets, f'{mode}_statistics': values})
        generated_lags = lag_metrics(values, clouds[mode], regions)
        report['modes'][mode] = dict(empty_rate=float(np.mean(values[..., 0] == 0)),
                                    temporal=describe_lags(generated_lags, times),
                                    temporal_vs_gt=compare_lags(generated_lags, reference_lags),
                                    per_frame_vs_gt=summarize_metric_rows(quality[mode], (*SPATIAL_METRIC_KEYS, 'abs_count_error')))
    report['reference_empty_rate'] = float(np.mean(real[..., 0] == 0))
    np.savez_compressed(out/f'{name}.npz', **arrays)
    plot_clip(out/f'{name}.png', times, real, generated, aux, regions)
    write_json(out/f'{name}.json', report)
    return report


def macro(reports):
    """Equal weight per clip within sequence, then equal weight per sequence."""
    def walk(value, path=()):
        for key, child in value.items():
            if isinstance(child, dict):
                yield from walk(child, (*path, key))
            elif isinstance(child, (int, float)) and key not in {
                    'n', 'skipped', 'pairs', 'conditions', 'samples', 'skipped_samples', 'negative_corrected_pairs'}:
                yield '.'.join((*path, key)), child

    groups = {}
    for report in reports:
        seq = groups.setdefault(report['clip']['sequence'], {})
        for key, value in walk({k: v for k, v in report.items() if k != 'clip'}):
            seq.setdefault(key, []).append(value)
    aggregate = {}
    for seq in groups.values():
        for key, values in seq.items():
            aggregate.setdefault(key, []).append(float(np.mean(values)))
    return {key: summary(values) for key, values in aggregate.items()}


def write_tradeoffs(path, reports, configs):
    rows = []
    for report in reports:
        for mode, result in report['modes'].items():
            for lag, reference in report['reference_temporal'].items():
                errors = result['temporal_vs_gt'][lag]
                quality = result['per_frame_vs_gt']
                rows.append(dict(
                    sequence=report['clip']['sequence'], start_frame=report['clip']['start_frame'],
                    mode=mode, lag=int(lag),
                    count_rho=configs[mode]['rho'] if configs[mode]['count'] else 0.,
                    noise_rho=configs[mode]['rho'] if configs[mode]['noise'] else 0.,
                    gt_centroid_step_m=reference['centroid_shift_m']['mean'],
                    generated_centroid_step_m=result['temporal'][lag]['centroid_shift_m']['mean'],
                    centroid_step_w1_m=errors['centroid_shift_m']['change_distribution_w1'],
                    local_mass_step_w1=errors['region_mass_tv']['change_distribution_w1'],
                    world_mass_10cm_step_w1=errors['world_mass_tv_10cm']['change_distribution_w1'],
                    f1_10cm=quality['f1_10cm']['mean'], chamfer_m=quality['chamfer_m']['mean']))
    if rows:
        with path.open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True, help='New output directory')
    parser.add_argument('--clip', action='append', metavar='SEQUENCE[:START_FRAME]')
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261103)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=['independent'])
    parser.add_argument('--rho', type=float, default=.8, help='Adjacent-frame Gaussian latent correlation')
    parser.add_argument('--noise-rhos', type=float, nargs='+',
                        help='Add coordinate-noise-only branches sharing one independent baseline')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args(argv)
    if min(args.frames, args.repeats) < 2 or min(args.batch_size, args.steps, args.cpu_threads) < 1:
        parser.error('frames/repeats must be >= 2 and batch-size/steps/cpu-threads >= 1')
    if not 0 <= args.rho < 1:
        parser.error('rho must be in [0, 1)')
    if any(not 0 <= rho < 1 for rho in args.noise_rhos or []):
        parser.error('noise-rhos must all be in [0, 1)')
    torch.set_num_threads(args.cpu_threads)
    dataset = RadarFrameDataset(args.cache, 'val')
    clips = plan_clips(dataset, args.clip or DEFAULT_CLIPS, args.frames)
    names = [(clip['sequence'], clip['start_frame']) for clip, _, _ in clips]
    if len(set(names)) != len(names):
        parser.error('duplicate clips')
    out = Path(args.output)
    plan = dict(arguments=vars(args), split='val', modes=list(sampling_modes(args)),
                mode_parameters=sampling_modes(args),
                clips=[c for c, _, _ in clips], reference_distribution_standard=reference_distribution_standard(),
                sampling='Matched independent innovations across modes; stationary Gaussian AR(1) by frame for selected streams; categorical inverse CDF and fixed-width noise prefix; state resets per clip.',
                array_layout='clouds and offsets flattened frame-major then draw; statistics are N, centroid XYZ, local counts, local fractions; last region unmatched. Auxiliary is N mean, N variance, expected local counts, occupancy probabilities, surface radial velocity.')
    if not args.plan_only:
        device = resolve_device(args.device)
        model, checkpoint, norm = load_model_checkpoint(args.checkpoint, device)
        if model.config.architecture not in ('radar_density_v3', 'radar_visibility_v4'):
            parser.error('A v3 density checkpoint is required')
        scale, radar, direction, _ = _validate_checkpoint_cache(model, checkpoint, norm, dataset.index)
        if args.steps > model.config.diffusion_steps:
            parser.error('steps exceeds the checkpoint diffusion schedule')
        plan.update(checkpoint_step=checkpoint['step'],
                    weight_source='EMA' if checkpoint.get('ema_state_dict') is not None else 'online')
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'plan.json', plan)
    if not args.plan_only:
        reports = [run_clip(args, out, model, dataset, clip, indices, times, device, scale, radar, direction)
                   for clip, indices, times in clips]
        write_json(out/'summary.json', dict(plan=plan, sequence_macro=macro(reports), clips=reports))
        write_tradeoffs(out/'tradeoffs.csv', reports, sampling_modes(args))
    print(out.resolve())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
