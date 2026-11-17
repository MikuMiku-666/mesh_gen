"""Evaluate one checkpoint on a selected cache split."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Subset

from radar_diffusion.evaluation_protocol import (stratified_indices, sample_condition,
    generation_summary, to_world, DEFAULT_SEED)
from radar_diffusion.data import RadarFrameDataset
from radar_diffusion.set_metrics import condition_stratum, one_nna_cd_summary, set_level_summary
from radar_diffusion.metrics import (
    CHAMFER_TAIL_KEYS,
    CHAMFER_TAIL_PERCENTAGES,
    F1_THRESHOLDS_M,
    KNN_K,
    KNN_MAX_POINTS,
    QUANTILE_HIGH,
    QUANTILE_LOW,
    SPATIAL_METRIC_KEYS,
    VOXEL_SIZE_M,
    chamfer_distance,
    evaluate_cloud_pair,
    reference_distribution_standard,
    summarize_metric_rows,
)
from radar_diffusion.splits import parse_sequence_name
from radar_diffusion.train import (
    _fixed_torch_rng,
    _loader,
    _to_device,
    cache_manifest,
    load_model_checkpoint,
    make_generator,
    model_geometry_kwargs,
    resolve_device,
)


def _normalization_matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    try:
        return (np.allclose(left["feature_mean"], right["feature_mean"], rtol=0, atol=1e-7)
                and np.allclose(left["feature_scale"], right["feature_scale"], rtol=0, atol=1e-7)
                and math.isclose(float(left["xyz_scale"]), float(right["xyz_scale"]),
                                 rel_tol=0, abs_tol=1e-7))
    except (KeyError, TypeError, ValueError):
        return False


def empirical_count_w1(reference: Counter, generated: Counter) -> float | None:
    nr, ng = sum(reference.values()), sum(generated.values())
    if not nr or not ng:
        return None
    largest = max(max(reference, default=0), max(generated, default=0))
    cdf_ref = cdf_gen = distance = 0.0
    for value in range(largest):
        cdf_ref += reference.get(value, 0) / nr
        cdf_gen += generated.get(value, 0) / ng
        distance += abs(cdf_ref - cdf_gen)
    return float(distance)


_stratified_indices = stratified_indices


def _action_for_sequence(sequence: str) -> str:
    try:
        return str(parse_sequence_name(sequence)["action"])
    except (TypeError, ValueError):
        return "unknown"


def _spatial_strata(center: np.ndarray, radar_position: np.ndarray) -> tuple[str, str, float]:
    relative = center-radar_position
    quadrant = ("x_pos" if relative[0] >= 0 else "x_neg") + "_" + (
        "y_pos" if relative[1] >= 0 else "y_neg")
    distance = float(np.linalg.norm(center - radar_position))
    if distance < 1.0:
        range_bin = "0-1m"
    elif distance < 2.0:
        range_bin = "1-2m"
    elif distance < 3.0:
        range_bin = "2-3m"
    else:
        range_bin = "3m+"
    return quadrant, range_bin, distance


def _group_summaries(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(row)
    return {name: summarize_metric_rows(group) for name, group in sorted(groups.items())}


def _metric_report(rows: list[dict[str, Any]], conditions: int,
                   double_empty: int, one_empty: int) -> dict[str, Any]:
    return {
        "reference_distribution_standard": reference_distribution_standard(),
        "coordinate_space": (
            "world meters: normalized point XYZ * normalization.xyz_scale + the paired SMPL Th center; "
            "no ICP, cloud-centroid, or other point-cloud alignment is applied"
        ),
        "samples_per_condition": None,
        "generated_conditions": int(conditions),
        "generated_condition_samples": int(len(rows)),
        "double_empty_pairs": int(double_empty),
        "one_empty_pairs": int(one_empty),
        "point_count_summary": {
            "generated_min": min((int(row["generated_point_count"]) for row in rows), default=0),
            "generated_max": max((int(row["generated_point_count"]) for row in rows), default=0),
            "reference_min": min((int(row["reference_point_count"]) for row in rows), default=0),
            "reference_max": max((int(row["reference_point_count"]) for row in rows), default=0),
        },
        "local_density_sampling": {
            "target_k": KNN_K,
            "observed_shared_k": sorted({int(row["knn8_k_used"]) for row in rows
                                          if row.get("knn8_k_used", 0) > 0}),
            "max_points_per_cloud": KNN_MAX_POINTS,
            "generated_sample_points_max": max((int(row["knn8_generated_sample_points"]) for row in rows), default=0),
            "reference_sample_points_max": max((int(row["knn8_reference_sample_points"]) for row in rows), default=0),
            "pairs_with_density_distribution": sum(int(row.get("knn8_k_used", 0) > 0) for row in rows),
            "pairs_without_density_distribution": sum(int(row.get("knn8_k_used", 0) == 0) for row in rows),
        },
        "metric_summary": summarize_metric_rows(rows),
        "by_sequence": _group_summaries(rows, "sequence"),
        "by_action": _group_summaries(rows, "action"),
        "by_reference_count_bin": _group_summaries(rows, "reference_count_bin"),
        "by_smpl_th_quadrant": _group_summaries(rows, "quadrant"),
        "by_smpl_th_radar_distance_bin": _group_summaries(rows, "range_bin"),
        "strata_definition": {
            "quadrant": "fixed world SMPL Th x/y signs; zero belongs to the positive side",
            "radar_distance_bins_m": {"0-1m": "[0,1)", "1-2m": "[1,2)",
                                       "2-3m": "[2,3)", "3m+": "[3,infinity)"},
        },
        "metric_definitions": {
            "centroid_and_bbox_differences": "signed generated minus reference; XYZ components and L2 in meters",
            "bbox_quantiles": f"coordinate quantiles q{QUANTILE_LOW:.2f} and q{QUANTILE_HIGH:.2f}; extents are q{QUANTILE_HIGH:.2f}-q{QUANTILE_LOW:.2f}",
            "chamfer_m": "symmetric mean Euclidean nearest-neighbor distance in meters",
            **{
                key: (
                    f"symmetric mean of the largest {percent}% Euclidean nearest-neighbor distances "
                    "in each direction, rounding each tail count up; in meters; null if either cloud is empty"
                )
                for percent, key in zip(CHAMFER_TAIL_PERCENTAGES, CHAMFER_TAIL_KEYS)
            },
            "precision_recall_f1": "nearest-neighbor hit fractions at 5, 10, and 20 cm; for one-empty pairs P/R/F1=0, double-empty pairs are undefined",
            "voxel_iou_10cm": f"3D voxel IoU at {VOXEL_SIZE_M:g}m resolution on a fixed world-origin grid; outliers are included",
            "radar_distributions": "empirical 1D Wasserstein-1: range in meters, off-axis and circular azimuth in radians, and world Z height in meters",
            "radar_direction": "from radar toward the scene; default is world down (0,0,-1); azimuth uses world XY from +X toward +Y",
            "local_density": f"W1 of per-point mean shared-k nearest-neighbor distances in meters, where shared-k=min({KNN_K}, generated_count-1, reference_count-1); each cloud is lexicographically ordered and evenly subsampled to at most {KNN_MAX_POINTS} points; actual k and sampled counts are recorded above",
            "voxel_mass_tv": "Normalized per-cloud mass discrepancy against GT at 5/10/20cm; compares where dense/sparse regions occur, not uniformity. Total N is scored separately.",
            "neighbor_fraction_w1": "W1 against GT of radius-neighbor fractions at 5/10/20cm; a dense GT matched by dense generation has zero discrepancy. This is not a raw crowding penalty.",
            "empty_match": "1 when both clouds agree on empty/nonempty status, otherwise 0; double-empty geometric metrics are None",
            "aggregation": "seed samples are averaged within each real condition before condition-macro mean/std; sample_mean/std are pooled across condition-seed pairs",
            "distance_memory": "nearest-neighbor calculations use chunks of at most 512 points",
        },
        "metric_units": {
            "meters": [key for key in SPATIAL_METRIC_KEYS if key.endswith("_m") or "_m_" in key],
            "radians": [key for key in SPATIAL_METRIC_KEYS if key.endswith("_rad")],
            "unit_interval": [key for key in SPATIAL_METRIC_KEYS
                              if key.startswith(("precision_", "recall_", "f1_", "voxel_mass_tv_", "neighbor_fraction_w1_"))
                              or key in {"voxel_iou_10cm", "empty_match"}],
        },
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a radar diffusion checkpoint")
    parser.add_argument("--cache", required=True, help="Prepared local cache directory")
    parser.add_argument("--checkpoint", required=True, help="Trusted local checkpoint")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Maximum batches after sampling; 0 evaluates the selected split")
    parser.add_argument("--max-examples", type=int, default=0,
                        help="Seeded, sequence-stratified frame limit; 0 keeps the full split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-steps", type=int, default=0,
                        help="Also sample autonomously for count/spatial diagnostics; 0 disables sampling")
    parser.add_argument("--samples-per-condition", type=int, default=2,
                        help="Independent generated samples for each selected frame")
    parser.add_argument("--one-nna-cd", action="store_true",
                        help="Offline paired and unmatched 1-NNA-CD per draw; requires --sample-steps and --max-examples")
    parser.add_argument('--mmwaveflow-512', action='store_true',
                        help='Append fixed-512 sampling and generation comparisons using public mmWaveFlow CD/EMD')
    parser.add_argument('--mmwaveflow-emd-repo', type=Path,
                        help='Optional checkout containing the official PyTorchEMD emd.py and compiled emd_cuda')
    parser.add_argument('--mmwaveflow-require-emd', action='store_true',
                        help='Require the original PyTorchEMD backend instead of reporting EMD unavailable')
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Generation seed; independent of cohort selection")
    parser.add_argument("--cohort-seed", type=int, default=DEFAULT_SEED, help="Fixed frame selection seed")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", help="Optional JSON report path")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.max_batches < 0 or args.max_examples < 0 or args.num_workers < 0:
        raise ValueError("max-batches/max-examples/num-workers must be nonnegative")
    if args.batch_size < 1 or args.samples_per_condition < 1:
        raise ValueError("batch-size and samples-per-condition must be positive")
    if args.sample_steps < 0:
        raise ValueError("sample-steps must be nonnegative")
    if args.one_nna_cd and (args.sample_steps == 0 or args.max_examples == 0):
        raise ValueError("--one-nna-cd requires positive --sample-steps and --max-examples")
    if args.mmwaveflow_512 and args.sample_steps == 0:
        raise ValueError('--mmwaveflow-512 requires positive --sample-steps')
    if (args.mmwaveflow_require_emd or args.mmwaveflow_emd_repo is not None) and not args.mmwaveflow_512:
        raise ValueError('mmWaveFlow EMD settings require --mmwaveflow-512')
    device = resolve_device(args.device)
    model, checkpoint, checkpoint_norm = load_model_checkpoint(args.checkpoint, device)
    if getattr(model.config, 'architecture', None) == 'radar_temporal_v5':
        raise ValueError('V5 requires python -m radar_diffusion.evaluate_v5')
    root = Path(args.cache)
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    if args.split not in index.get("splits", {}):
        raise ValueError(f"Cache has no {args.split!r} split")
    if int(index["feature_dim"]) != int(model.config.feature_dim):
        raise ValueError("Checkpoint feature dimension does not match cache")
    if int(index["window"]) != int(model.config.window):
        raise ValueError("Checkpoint window does not match cache")
    if (checkpoint.get("feature_version") is not None
            and checkpoint["feature_version"] != index.get("feature_version")):
        raise ValueError("Checkpoint and cache use different feature versions")
    saved_radar_position = checkpoint.get("radar_position_m")
    cache_radar_position = index.get("radar_position_m")
    if saved_radar_position is not None and cache_radar_position is not None:
        if not np.allclose(saved_radar_position, cache_radar_position, rtol=0, atol=1e-6):
            raise ValueError("Checkpoint and cache use different radar positions")
    radar_position = np.asarray(
        cache_radar_position if cache_radar_position is not None
        else saved_radar_position if saved_radar_position is not None
        else [0.0, 0.0, 2.1], dtype=np.float64)
    radar_direction = np.asarray((index.get('geometry') or {}).get('radar_direction',
        index.get("radar_direction", [0.0, 0.0, -1.0])), dtype=np.float64)
    if checkpoint.get('physics') != index.get('physics'):
        raise ValueError('Checkpoint and cache physics provenance/normalization differ')
    cache_norm = index.get("normalization")
    if not _normalization_matches(checkpoint_norm, cache_norm):
        raise ValueError("Checkpoint and cache use different feature/XYZ normalization")
    xyz_scale = float(checkpoint_norm["xyz_scale"])

    dataset = RadarFrameDataset(root, split=args.split)
    if len(dataset) == 0:
        raise ValueError(f"Cache split {args.split!r} contains no frames")
    selected_indices = _stratified_indices(dataset, args.max_examples, args.cohort_seed)
    if not selected_indices:
        raise ValueError("No frames selected for evaluation")
    evaluation_data = Subset(dataset, selected_indices)
    loader = _loader(evaluation_data, args.batch_size, args.num_workers, device)
    manifest = cache_manifest(root, index)
    cap = int(model.config.max_points)
    fixed512 = None
    if args.mmwaveflow_512:
        if cap < 512:
            raise ValueError('Fixed-512 generation requires checkpoint count support of at least 512')
        from .mmwaveflow_evaluation import Fixed512Comparison
        fixed512 = Fixed512Comparison(device, seed=args.seed,
                                      require_emd=args.mmwaveflow_require_emd,
                                      emd_repo=args.mmwaveflow_emd_repo)

    model.eval()
    count_loss_sum = capped_count_loss_sum = 0.0
    diffusion_loss_sum = epsilon_mse_sum = centroid_loss_sum = 0.0
    centroid_loss_available = False
    local_totals = {}
    local_generation_rows = []
    motion_regions = defaultdict(lambda: dict(regions=0, reference_occupied=0,
        generated_occupied=0, reference_points=0., generated_points=0.))
    nonempty_scored = 0
    scored = overflow = seen = batches = 0
    overflow_examples: list[dict[str, Any]] = []
    reference_counts: Counter = Counter()
    generated_counts: Counter = Counter()
    absolute_error_sum = exact_count = empty_count = sampled_examples = 0
    chamfer_sum = 0.0
    chamfer_examples = chamfer_skipped_empty = 0
    metric_rows: list[dict[str, Any]] = []
    centroid_diversity_by_condition: list[float] = []
    generated_centroids_by_condition: dict[str, list[np.ndarray]] = defaultdict(list)
    reference_world_by_condition: dict[str, np.ndarray] = {}
    generated_world_by_condition: dict[str, list[np.ndarray]] = defaultdict(list)
    strata_by_condition: dict[str, tuple[str, str, str]] = {}
    double_empty_pairs = one_empty_pairs = 0
    diffusion_generator = make_generator(device, args.seed + 7001)
    model_config = checkpoint.get("model_config", checkpoint.get("config", {}))
    if not isinstance(model_config, dict):
        model_config = {}
    architecture = model_config.get("architecture") or "legacy_epsilon_diffusion"
    prediction_type = model_config.get("prediction_type")
    if prediction_type is None:
        prediction_type = "epsilon" if architecture == "legacy_epsilon_diffusion" else "unknown"

    with torch.no_grad(), _fixed_torch_rng(args.seed + 7001):
        for batch_index, raw in enumerate(loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            batch = _to_device(raw, device)
            features, counts = batch["features"], batch["counts"]
            geometry_kwargs = model_geometry_kwargs(batch)
            batch_size = int(len(counts))
            seen += batch_size
            logits = model.count_logits(features, **geometry_kwargs)
            capped_count_loss = torch.nn.functional.cross_entropy(logits, counts.clamp_max(cap))
            capped_count_loss_sum += float(capped_count_loss.detach().float().item()) * batch_size
            valid = (counts <= cap) & (counts < logits.shape[-1])
            invalid_indices = (~valid).nonzero(as_tuple=False).flatten().tolist()
            overflow += len(invalid_indices)
            for i in invalid_indices:
                if len(overflow_examples) < 25:
                    overflow_examples.append({
                        "sequence": batch["sequence"][i],
                        "frame_index": int(batch["frame_index"][i].item()),
                        "true_count": int(counts[i].item()),
                        "model_cap": cap,
                    })

            if bool(valid.any()):
                indices = valid.nonzero(as_tuple=False).flatten()
                size = int(len(indices))
                points = batch["points"].index_select(0, indices)[:, :cap]
                mask = batch["mask"].index_select(0, indices)[:, :cap]
                selected_geometry = {key: value.index_select(0, indices)
                                     for key, value in geometry_kwargs.items()}
                loss_result = model.loss(
                    features.index_select(0, indices), points, mask,
                    counts.index_select(0, indices), generator=diffusion_generator,
                    **selected_geometry,
                )
                for key in ("count_loss", "diffusion_loss", "loss"):
                    if key not in loss_result:
                        raise ValueError(f"model.loss did not return required {key!r}")
                count_loss_sum += float(loss_result["count_loss"].detach().float().item()) * size
                nonempty = int((counts.index_select(0, indices) > 0).sum().item())
                diffusion_loss_sum += float(loss_result["diffusion_loss"].detach().float().item()) * nonempty
                if "epsilon_mse" in loss_result:
                    epsilon_mse_sum += float(loss_result["epsilon_mse"].detach().float().item()) * nonempty
                elif prediction_type == "epsilon":
                    # Legacy checkpoints returned epsilon MSE under diffusion_loss.
                    epsilon_mse_sum += float(loss_result["diffusion_loss"].detach().float().item()) * nonempty
                if "centroid_loss" in loss_result:
                    centroid_loss_sum += float(loss_result["centroid_loss"].detach().float().item()) * nonempty
                    centroid_loss_available = True
                if architecture in ('radar_density_v3', 'radar_visibility_v4'):
                    from radar_diffusion.model_v3 import LOCAL_LOSS_WEIGHTS, LOCAL_METRIC_KEYS
                    for key in (*LOCAL_LOSS_WEIGHTS, *LOCAL_METRIC_KEYS):
                        weight = nonempty if key == 'density_loss' else size
                        local_totals[key] = local_totals.get(key, 0.) + float(loss_result[key]) * weight
                nonempty_scored += nonempty
                scored += size

            if args.sample_steps:
                for i in range(len(counts)):
                    for sample_id in range(args.samples_per_condition):
                        generated_norm, reference_norm, generated_world, row = sample_condition(
                            model,batch,i,args.sample_steps,args.seed,sample_id,checkpoint_norm,
                            radar_position,radar_direction)
                        truth, prediction = row['reference_point_count'], row['generated_point_count']
                        if fixed512 is not None:
                            fixed512.add(model, batch, i, generated_world=generated_world,
                                         reference_world=to_world(reference_norm, batch['center'][i], xyz_scale),
                                         scale=xyz_scale, steps=args.sample_steps, sample_id=sample_id)
                        if architecture in ('radar_density_v3', 'radar_visibility_v4'):
                            from radar_diffusion.density import hard_local_counts
                            anchors = batch['surface_features'][i:i+1, :, :3]
                            radius = model.config.local_radius_m / xyz_scale
                            def region_counts(cloud):
                                valid = torch.ones(1, len(cloud), dtype=torch.bool, device=cloud.device)
                                return hard_local_counts(cloud[None], valid, anchors, radius)[0]
                            g, ref = region_counts(generated_norm), region_counts(reference_norm)
                            gp, rp = g > 0, ref > 0
                            tp = (gp & rp).sum().item()
                            denominator = gp.sum().item() + rp.sum().item()
                            local_generation_rows.append(dict(
                                count_mae_all_regions=float((g-ref).abs().mean()),
                                occupancy_f1=2*tp/denominator if denominator else 1.,
                                unmatched_count_absolute_error=float((g[-1]-ref[-1]).abs())))
                            speed = batch['surface_features'][i, :, 21].abs()
                            for label, selected in [('near_zero_abs_vr_lt_0.05', speed < .05),
                                                    ('effective_abs_vr_ge_0.1', speed >= .1)]:
                                group = motion_regions[label]
                                group['regions'] += int(selected.sum())
                                group['reference_occupied'] += int(rp[:-1][selected].sum())
                                group['generated_occupied'] += int(gp[:-1][selected].sum())
                                group['reference_points'] += float(ref[:-1][selected].sum())
                                group['generated_points'] += float(g[:-1][selected].sum())
                        reference_counts[truth] += 1
                        generated_counts[prediction] += 1
                        absolute_error_sum += abs(prediction-truth)
                        exact_count += int(prediction==truth)
                        empty_count += int(prediction==0)
                        sampled_examples += 1
                        legacy_chamfer = chamfer_distance(generated_norm,reference_norm)
                        if legacy_chamfer is None:
                            chamfer_skipped_empty += 1
                        else:
                            chamfer_sum += legacy_chamfer
                            chamfer_examples += 1
                        center = batch['center'][i].detach().cpu().numpy().astype(np.float64)
                        quadrant, range_bin, center_radar_range = _spatial_strata(center,radar_position)
                        row.update(action=_action_for_sequence(row['sequence']),quadrant=quadrant,
                                   range_bin=range_bin,condition_smpl_th_radar_range_m=center_radar_range)
                        metric_rows.append(row)
                        condition_key = row['condition_id']
                        if condition_key not in reference_world_by_condition:
                            truth_world = to_world(batch['points'][i][batch['mask'][i]],
                                                   batch['center'][i], xyz_scale)
                            reference_world_by_condition[condition_key] = truth_world
                            strata_by_condition[condition_key] = condition_stratum(
                                row['sequence'], truth_world, radar_position)
                        generated_world_by_condition[condition_key].append(generated_world)
                        if row['empty_match']==1. and row['chamfer_m'] is None:
                            double_empty_pairs += 1
                        elif row['empty_match']==0.:
                            one_empty_pairs += 1
                        if len(generated_world):
                            generated_centroids_by_condition[row['condition_id']].append(generated_world.mean(axis=0))
            batches += 1

    for centroids in generated_centroids_by_condition.values():
        if len(centroids) > 1:
            values = np.asarray(centroids, dtype=np.float64)
            pairwise = np.linalg.norm(values[:, None, :] - values[None, :, :], axis=-1)
            upper = pairwise[np.triu_indices(len(values), k=1)]
            centroid_diversity_by_condition.extend(upper.tolist())

    count_nll_in_support = count_loss_sum / scored if scored else None
    diffusion_loss_in_support = (diffusion_loss_sum / nonempty_scored if nonempty_scored else 0.0) if scored else None
    epsilon_mse_in_support = (epsilon_mse_sum / nonempty_scored if nonempty_scored else 0.0) if scored else None
    centroid_loss_in_support = (
        (centroid_loss_sum / nonempty_scored if nonempty_scored else 0.0)
        if scored and centroid_loss_available else None
    )
    centroid_weight = float(model_config.get("centroid_weight", 0.0))
    combined_loss_in_support = (
        count_nll_in_support + diffusion_loss_in_support
        + centroid_weight * (centroid_loss_in_support or 0.0)
    ) if scored else None
    noise_loss_compat = epsilon_mse_in_support if prediction_type == "epsilon" else None
    local_report = None
    if architecture in ('radar_density_v3', 'radar_visibility_v4'):
        from radar_diffusion.model_v3 import LOCAL_LOSS_WEIGHTS, LOCAL_METRIC_KEYS
        local_report = {}
        for key in (*LOCAL_LOSS_WEIGHTS, *LOCAL_METRIC_KEYS):
            denominator = nonempty_scored if key == 'density_loss' else scored
            local_report[key] = local_totals.get(key, 0.) / denominator if denominator else None
            if key in LOCAL_LOSS_WEIGHTS and combined_loss_in_support is not None:
                combined_loss_in_support += getattr(model.config, LOCAL_LOSS_WEIGHTS[key]) * (local_report[key] or 0.)
        local_report['scope'] = 'in-support teacher-forced denoising/local heads; not autonomous generation density'
        local_report['region_protocol'] = 'nearest surface within radius plus unmatched; soft partition for x0 loss'
        local_report['local_radius_m'] = model.config.local_radius_m
        local_report['density_bandwidth_m'] = model.config.density_bandwidth_m
    spatial_report = _metric_report(
        metric_rows, len({row["condition_id"] for row in metric_rows}),
        double_empty_pairs, one_empty_pairs,
    )
    spatial_report["samples_per_condition"] = args.samples_per_condition if args.sample_steps else 0
    diversity = np.asarray(centroid_diversity_by_condition, dtype=np.float64)

    generated_protocol = generation_summary(metric_rows,args.sample_steps,args.seed,args.cohort_seed,args.split,
        radar=radar_position,direction=radar_direction) if args.sample_steps else None
    if generated_protocol is not None:
        generated_protocol['set_level'] = set_level_summary(
            metric_rows, reference_world_by_condition, generated_world_by_condition,
            strata_by_condition, radar_position, radar_direction, seed=args.seed)
        if args.one_nna_cd:
            generated_protocol['one_nna_cd'] = one_nna_cd_summary(
                reference_world_by_condition, generated_world_by_condition,
                args.samples_per_condition)
    local_generation_report = None
    if local_generation_rows:
        strata = {}
        for name, group in motion_regions.items():
            regions = group['regions']
            strata[name] = dict(group)
            for side in ('reference', 'generated'):
                occupied = group[side + '_occupied']
                strata[name][side + '_detection_rate'] = occupied / regions if regions else None
                strata[name][side + '_positive_count_mean'] = group[side + '_points'] / occupied if occupied else None
        local_generation_report = dict(
            samples=len(local_generation_rows),
            means={key: float(np.mean([r[key] for r in local_generation_rows])) for key in local_generation_rows[0]},
            motion_strata=strata, local_radius_m=model.config.local_radius_m,
            scope='autonomous generation with sampled N; unique surface regions plus unmatched; repeated GT per draw',
            caveat='geometric region proxies, not scatterer identity; pooled descriptive statistics, no independent-anchor significance claim')
    report: dict[str, Any] = {
        "reference_distribution_standard": reference_distribution_standard(),
        "local_density_generation": local_generation_report,
        "local_density_diagnostics": local_report,
        "generation_validation": generated_protocol,
        "generation_selection_score": generated_protocol['selection_score'] if generated_protocol else None,
        "generation_selection_metric": generated_protocol['selection_metric'] if generated_protocol else None,
        "generation_protocol_fingerprint": generated_protocol['protocol_fingerprint'] if generated_protocol else None,
        "evaluation_warning": "Loss proxies, condition averages and sequence macro scores have distinct meanings. Compare only identical generation protocol fingerprints.",
        "cohort_seed": args.cohort_seed,
        "split": args.split,
        "examples_seen": seen,
        "selected_examples": len(selected_indices),
        "selection_strategy": ("fixed cohort seed; proportional sampling within each sequence"
                                if 0 < args.max_examples < len(dataset)
                                else "full split in cache order"),
        "max_examples": args.max_examples,
        "scored_examples": scored,
        "overflow_examples": overflow,
        "overflow_details_first_25": overflow_examples,
        "countNLL": (count_nll_in_support if overflow == 0 else None),
        "countNLL_in_support": count_nll_in_support,
        "countNLL_capped": capped_count_loss_sum / seen if seen else None,
        "countNLL_capped_scope": "all examples; out-of-support targets use the maximum count class",
        "countNLL_scope": "all_examples" if overflow == 0 else "outside_support",
        "diffusionLoss": diffusion_loss_in_support,
        "diffusionLoss_target": prediction_type,
        "diffusionLoss_units": "mean_squared_error_per_xyz_coordinate_in_model_target_space",
        "epsilonMSE": epsilon_mse_in_support,
        "epsilonMSE_units": "mean_squared_error_per_xyz_coordinate_in_epsilon_space",
        "centroidLoss": centroid_loss_in_support,
        "centroidLoss_weight": centroid_weight if centroid_loss_available else None,
        "centroidLoss_units": "mean_squared_error_per_coordinate_in_normalized_model_coordinates",
        "noiseLoss": noise_loss_compat,
        "noiseLoss_scope": "in_support" if noise_loss_compat is not None else None,
        "noiseLoss_compatibility_note": (
            "legacy field; for epsilon-prediction v1 it aliases epsilonMSE in normalized model coordinates"
            if noise_loss_compat is not None else
            "not reported because diffusionLoss predicts a non-epsilon target"
        ),
        "nonempty_scored_examples": nonempty_scored,
        "loss": combined_loss_in_support if overflow == 0 else None,
        "loss_in_support": combined_loss_in_support,
        "loss_scope": "all_examples" if overflow == 0 else "outside_support",
        "batches": batches,
        "max_batches": args.max_batches,
        "sample_steps": args.sample_steps,
        "samples_per_condition": args.samples_per_condition if args.sample_steps else 0,
        "generated_conditions": len({row["condition_id"] for row in metric_rows}),
        "generated_count_examples": sampled_examples,
        "countMAE": absolute_error_sum / sampled_examples if sampled_examples else None,
        "countExactRate": exact_count / sampled_examples if sampled_examples else None,
        "generatedEmptyRate": empty_count / sampled_examples if sampled_examples else None,
        "countW1": empirical_count_w1(reference_counts, generated_counts) if sampled_examples else None,
        "count_diagnostic_scope": "all selected examples across all independent samples" if args.sample_steps else None,
        "chamferMean": chamfer_sum / chamfer_examples if chamfer_examples else None,
        "chamferMean_normalized": chamfer_sum / chamfer_examples if chamfer_examples else None,
        "chamferExamples": chamfer_examples,
        "chamferSkippedEmpty": chamfer_skipped_empty,
        "chamferScope": ("legacy paired-frame symmetric Euclidean Chamfer in normalized SMPL-relative XYZ; "
                         "nonempty generated/reference pairs only") if args.sample_steps else None,
        "spatial_metrics": spatial_report if args.sample_steps else None,
        "centroidDiversityMean_m": float(diversity.mean()) if len(diversity) else None,
        "centroidDiversityStd_m": float(diversity.std(ddof=0)) if len(diversity) else None,
        "centroidDiversityPairs": int(len(diversity)),
        "centroidDiversityScope": "pairwise distances among generated cloud centroids for repeated seeds of the same condition",
        "true_count_histogram": {str(k): reference_counts[k] for k in sorted(reference_counts)},
        "generated_count_histogram": {str(k): generated_counts[k] for k in sorted(generated_counts)},
        "model_cap": cap,
        "model_architecture": architecture,
        "model_prediction_type": prediction_type,
        "cache_partial": bool(index.get("partial", False)),
        "checkpoint_partial": bool(checkpoint.get("partial", False)),
        "alignment_status": index.get("alignment_status", "unknown"),
        "checkpoint_alignment_status": checkpoint.get("alignment_status", "unknown"),
        "cache_fingerprint_match": (checkpoint.get("cache_manifest", {}).get("fingerprint")
                                    == manifest.get("fingerprint")),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "seed": args.seed,
        "radar_position_m": radar_position.astype(float).tolist(),
        "radar_direction": radar_direction.astype(float).tolist(),
        "xyz_scale_m": xyz_scale,
    }
    if fixed512 is not None:
        report['mmwaveflow_fixed512'] = fixed512.report(
            index, split=args.split, steps=args.sample_steps,
            selected_conditions=len(selected_indices), cohort_seed=args.cohort_seed)
    console = {k: v for k, v in report.items()
               if k not in {"true_count_histogram", "generated_count_histogram",
                            "overflow_details_first_25", "spatial_metrics", "generation_validation",
                            "mmwaveflow_fixed512"}}
    if fixed512 is not None:
        console['mmwaveflow_fixed512'] = {k: v for k, v in report['mmwaveflow_fixed512'].items()
                                         if k not in ('condition_samples', 'protocol')}
    if args.one_nna_cd:
        payload = generated_protocol['one_nna_cd']
        console['one_nna_cd'] = {
            name: dict(payload[name], draws=[
                {k: v for k, v in draw.items() if k != 'condition_ids'}
                for draw in payload[name]['draws']])
            for name in ('paired', 'unmatched')}
    if args.output:
        console["report_file"] = str(args.output)
    print(json.dumps(console, indent=2, sort_keys=True, allow_nan=False))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
