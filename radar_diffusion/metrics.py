"""World-coordinate metrics for paired radar-conditioned point clouds.

All spatial comparisons are made in the supplied world frame.  This module
never recenters or aligns either cloud.  Pairwise distances are calculated in
chunks of at most 512 points to keep temporary memory bounded.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Mapping

import numpy as np
import torch


DISTANCE_CHUNK_SIZE = 512
VOXEL_SIZE_M = 0.1
F1_THRESHOLDS_M = (0.05, 0.10, 0.20)
QUANTILE_LOW = 0.05
QUANTILE_HIGH = 0.95
KNN_K = 8
KNN_MAX_POINTS = 512

SPATIAL_METRIC_KEYS = (
    "centroid_dx_m", "centroid_dy_m", "centroid_dz_m", "centroid_l2_m",
    "bbox_q05_dx_m", "bbox_q05_dy_m", "bbox_q05_dz_m", "bbox_q05_l2_m",
    "bbox_q95_dx_m", "bbox_q95_dy_m", "bbox_q95_dz_m", "bbox_q95_l2_m",
    "bbox_extent_dx_m", "bbox_extent_dy_m", "bbox_extent_dz_m", "bbox_extent_l2_m",
    "chamfer_m",
    "precision_5cm", "recall_5cm", "f1_5cm",
    "precision_10cm", "recall_10cm", "f1_10cm",
    "precision_20cm", "recall_20cm", "f1_20cm",
    "voxel_iou_10cm",
    "radar_range_w1_m", "radar_offaxis_w1_rad", "radar_azimuth_w1_rad",
    "radar_height_w1_m", "knn8_mean_distance_w1_m",
    "empty_match",
)


def _cloud_tensor(points: Any, name: str) -> torch.Tensor:
    if isinstance(points, torch.Tensor):
        result = points.detach().to(device="cpu", dtype=torch.float32)
    else:
        result = torch.as_tensor(np.asarray(points), dtype=torch.float32, device="cpu")
    if result.ndim != 2 or result.shape[-1] != 3:
        raise ValueError(f"{name} must have shape [N, 3]")
    if result.numel() and not bool(torch.isfinite(result).all()):
        raise ValueError(f"{name} must contain only finite coordinates")
    return result.contiguous()


def _nearest_distances(left: torch.Tensor, right: torch.Tensor,
                       chunk_size: int = DISTANCE_CHUNK_SIZE) -> torch.Tensor:
    """Distances from each left point to its nearest right point."""
    if len(left) == 0 or len(right) == 0:
        return left.new_empty((0,))
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    pieces = []
    for start in range(0, len(left), min(chunk_size, DISTANCE_CHUNK_SIZE)):
        distances = torch.cdist(left[start:start + min(chunk_size, DISTANCE_CHUNK_SIZE)], right)
        pieces.append(distances.amin(dim=1))
    return torch.cat(pieces)


def chamfer_distance(generated: Any, reference: Any) -> float | None:
    """Symmetric mean Euclidean nearest-neighbour distance; empty pairs are undefined."""
    generated = _cloud_tensor(generated, "generated")
    reference = _cloud_tensor(reference, "reference")
    if len(generated) == 0 or len(reference) == 0:
        return None
    forward = _nearest_distances(generated, reference).mean()
    backward = _nearest_distances(reference, generated).mean()
    return float((0.5 * (forward + backward)).item())


def _wasserstein_1d(left: np.ndarray, right: np.ndarray) -> float | None:
    """Exact empirical 1D Wasserstein-1 distance for scalar samples."""
    a = np.sort(np.asarray(left, dtype=np.float64).reshape(-1))
    b = np.sort(np.asarray(right, dtype=np.float64).reshape(-1))
    if len(a) == 0 or len(b) == 0:
        return None
    support = np.unique(np.concatenate((a, b)))
    if len(support) < 2:
        return 0.0
    cost = 0.0
    for i in range(len(support) - 1):
        x = support[i]
        cdf_a = np.searchsorted(a, x, side="right") / len(a)
        cdf_b = np.searchsorted(b, x, side="right") / len(b)
        cost += abs(cdf_a - cdf_b) * (support[i + 1] - x)
    return float(cost)


def _circular_wasserstein_1d(left: np.ndarray, right: np.ndarray) -> float | None:
    """Empirical Wasserstein distance on the azimuth circle (geodesic cost)."""
    a = np.mod(np.asarray(left, dtype=np.float64).reshape(-1), 2 * np.pi)
    b = np.mod(np.asarray(right, dtype=np.float64).reshape(-1), 2 * np.pi)
    if len(a) == 0 or len(b) == 0:
        return None
    support = np.unique(np.concatenate((a, b)))
    if len(support) == 1:
        return 0.0

    delta_mass = np.zeros(len(support), dtype=np.float64)
    for values, sign in ((a, 1.0), (b, -1.0)):
        indices, counts = np.unique(values, return_counts=True)
        positions = np.searchsorted(support, indices)
        delta_mass[positions] += sign * counts / len(values)
    # Across each arc, cumulative mass imbalance is constant.  On a circle,
    # the optimal circulation subtracts its length-weighted median.
    arc_lengths = np.diff(np.concatenate((support, [support[0] + 2 * np.pi])))
    cumulative = np.cumsum(delta_mass)
    order = np.argsort(cumulative)
    cumulative_sorted = cumulative[order]
    weights_sorted = arc_lengths[order]
    median_index = int(np.searchsorted(np.cumsum(weights_sorted), np.pi, side="left"))
    circulation = cumulative_sorted[min(median_index, len(cumulative_sorted) - 1)]
    return float(np.dot(arc_lengths, np.abs(cumulative - circulation)))


def _voxel_keys(points: torch.Tensor, voxel_size_m: float) -> set[tuple[int, int, int]]:
    # The world origin is fixed; floor keeps negative coordinates in the
    # correct half-open voxel interval as well.
    indices = torch.floor(points / voxel_size_m).to(torch.int64).cpu().numpy()
    return {tuple(int(value) for value in row) for row in indices}


def _deterministic_sample(points: torch.Tensor, limit: int) -> tuple[torch.Tensor, np.ndarray]:
    """Lexicographically order then evenly subsample a point cloud."""
    array = points.numpy()
    if len(array) == 0:
        return points, np.empty((0,), dtype=np.int64)
    order = np.lexsort((array[:, 2], array[:, 1], array[:, 0]))
    if len(order) > limit:
        selected_positions = np.linspace(0, len(order) - 1, num=limit, dtype=np.int64)
        order = order[selected_positions]
    return points[torch.as_tensor(order, dtype=torch.long)], order


def _knn_mean_distances(points: torch.Tensor, k: int, limit: int = KNN_MAX_POINTS) -> np.ndarray:
    """Per-point mean kNN distances for a deterministic <=512-point sample."""
    if len(points) < 2 or k < 1:
        return np.empty((0,), dtype=np.float64)
    sampled, original_indices = _deterministic_sample(points, limit)
    neighbors = min(k, len(points) - 1)
    means = []
    for start in range(0, len(sampled), DISTANCE_CHUNK_SIZE):
        stop = min(start + DISTANCE_CHUNK_SIZE, len(sampled))
        query = sampled[start:stop]
        distances = torch.cdist(query, points)
        row_indices = torch.arange(stop - start)
        self_columns = torch.as_tensor(original_indices[start:stop], dtype=torch.long)
        distances[row_indices, self_columns] = float("inf")
        nearest = torch.topk(distances, k=neighbors, dim=1, largest=False).values
        means.append(nearest.mean(dim=1).numpy())
    return np.concatenate(means).astype(np.float64, copy=False)


def _signed_vector_metrics(prefix: str, generated: np.ndarray,
                           reference: np.ndarray) -> dict[str, float]:
    delta = generated - reference
    return {
        **{f"{prefix}_{axis}_m": float(value)
           for axis, value in zip(("dx", "dy", "dz"), delta)},
        f"{prefix}_l2_m": float(np.linalg.norm(delta)),
    }


def _empty_metric_result(generated_count: int, reference_count: int) -> dict[str, float | None]:
    both_empty = generated_count == 0 and reference_count == 0
    exactly_one_empty = (generated_count == 0) != (reference_count == 0)
    result: dict[str, float | None] = {key: None for key in SPATIAL_METRIC_KEYS}
    result["knn8_k_used"] = 0.0
    result["knn8_generated_sample_points"] = 0.0
    result["knn8_reference_sample_points"] = 0.0
    result["empty_match"] = 1.0 if both_empty or not exactly_one_empty else 0.0
    # Treat a missing side as having no threshold hits.  With both sides empty,
    # geometry is undefined and is represented only by empty_match=1.
    if exactly_one_empty:
        for threshold in ("5cm", "10cm", "20cm"):
            result[f"precision_{threshold}"] = 0.0
            result[f"recall_{threshold}"] = 0.0
            result[f"f1_{threshold}"] = 0.0
        result["voxel_iou_10cm"] = 0.0
    return result


def evaluate_cloud_pair(
    generated_world: Any,
    reference_world: Any,
    radar_position: Any,
    direction: Any = (0.0, 0.0, -1.0),
) -> dict[str, float | None]:
    """Compare a generated and real cloud in world meters without alignment.

    For one-empty pairs, threshold precision/recall/F1 and voxel IoU are zero;
    other geometry metrics are undefined.  For double-empty pairs all geometry
    metrics are ``None`` and ``empty_match`` is one.  This lets callers include
    empty frames in totals without inventing geometric distances.
    """
    generated = _cloud_tensor(generated_world, "generated_world")
    reference = _cloud_tensor(reference_world, "reference_world")
    position = np.asarray(radar_position, dtype=np.float64).reshape(-1)
    axis = np.asarray(direction, dtype=np.float64).reshape(-1)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("radar_position must be a finite three-vector")
    if axis.shape != (3,) or not np.isfinite(axis).all() or np.linalg.norm(axis) <= 0:
        raise ValueError("direction must be a finite nonzero three-vector")
    axis = axis / np.linalg.norm(axis)

    result = _empty_metric_result(len(generated), len(reference))
    if len(generated) == 0 or len(reference) == 0:
        return result

    gen_np, ref_np = generated.numpy().astype(np.float64), reference.numpy().astype(np.float64)
    result.update(_signed_vector_metrics("centroid", gen_np.mean(axis=0), ref_np.mean(axis=0)))
    gen_low, ref_low = np.quantile(gen_np, QUANTILE_LOW, axis=0), np.quantile(ref_np, QUANTILE_LOW, axis=0)
    gen_high, ref_high = np.quantile(gen_np, QUANTILE_HIGH, axis=0), np.quantile(ref_np, QUANTILE_HIGH, axis=0)
    result.update(_signed_vector_metrics("bbox_q05", gen_low, ref_low))
    result.update(_signed_vector_metrics("bbox_q95", gen_high, ref_high))
    result.update(_signed_vector_metrics("bbox_extent", gen_high - gen_low, ref_high - ref_low))

    gen_nearest = _nearest_distances(generated, reference)
    ref_nearest = _nearest_distances(reference, generated)
    result["chamfer_m"] = float((0.5 * (gen_nearest.mean() + ref_nearest.mean())).item())
    for threshold, label in zip(F1_THRESHOLDS_M, ("5cm", "10cm", "20cm")):
        precision = float((gen_nearest <= threshold).float().mean().item())
        recall = float((ref_nearest <= threshold).float().mean().item())
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        result[f"precision_{label}"] = precision
        result[f"recall_{label}"] = recall
        result[f"f1_{label}"] = f1

    gen_voxels, ref_voxels = _voxel_keys(generated, VOXEL_SIZE_M), _voxel_keys(reference, VOXEL_SIZE_M)
    union = len(gen_voxels | ref_voxels)
    result["voxel_iou_10cm"] = len(gen_voxels & ref_voxels) / union if union else None

    gen_offset = gen_np - position
    ref_offset = ref_np - position
    gen_range, ref_range = np.linalg.norm(gen_offset, axis=1), np.linalg.norm(ref_offset, axis=1)
    gen_norm = gen_offset / np.maximum(gen_range[:, None], 1e-12)
    ref_norm = ref_offset / np.maximum(ref_range[:, None], 1e-12)
    gen_offaxis = np.arccos(np.clip(gen_norm @ axis, -1.0, 1.0))
    ref_offaxis = np.arccos(np.clip(ref_norm @ axis, -1.0, 1.0))
    # Azimuth follows the world XY plane, measured from +X toward +Y.
    gen_azimuth = np.arctan2(gen_offset[:, 1], gen_offset[:, 0])
    ref_azimuth = np.arctan2(ref_offset[:, 1], ref_offset[:, 0])
    result["radar_range_w1_m"] = _wasserstein_1d(gen_range, ref_range)
    result["radar_offaxis_w1_rad"] = _wasserstein_1d(gen_offaxis, ref_offaxis)
    result["radar_azimuth_w1_rad"] = _circular_wasserstein_1d(gen_azimuth, ref_azimuth)
    result["radar_height_w1_m"] = _wasserstein_1d(gen_np[:, 2], ref_np[:, 2])

    shared_k = min(KNN_K, len(generated) - 1, len(reference) - 1)
    if shared_k > 0:
        result["knn8_k_used"] = float(shared_k)
        result["knn8_generated_sample_points"] = float(min(len(generated), KNN_MAX_POINTS))
        result["knn8_reference_sample_points"] = float(min(len(reference), KNN_MAX_POINTS))
        gen_knn = _knn_mean_distances(generated, shared_k)
        ref_knn = _knn_mean_distances(reference, shared_k)
        result["knn8_mean_distance_w1_m"] = _wasserstein_1d(gen_knn, ref_knn)
    return result


def summarize_metric_rows(
    rows: Iterable[Mapping[str, Any]],
    metric_keys: Iterable[str] | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Summarize repeated samples with condition-macro mean and population std.

    ``condition_id`` groups repeated seeds for one real frame.  The primary
    mean/std first averages seeds within each condition, then weights each
    condition equally.  ``sample_mean`` and ``sample_std`` expose the pooled
    sample view as well.  Missing metric values are counted, never silently
    dropped from the report.
    """
    materialized = list(rows)
    keys = tuple(metric_keys) if metric_keys is not None else SPATIAL_METRIC_KEYS
    output: dict[str, dict[str, float | int | None]] = {}
    for key in keys:
        by_condition: dict[Any, list[float]] = defaultdict(list)
        pooled: list[float] = []
        skipped = 0
        for row_index, row in enumerate(materialized):
            value = row.get(key)
            if value is None or not isinstance(value, (int, float, np.number)) or not np.isfinite(value):
                skipped += 1
                continue
            numeric = float(value)
            pooled.append(numeric)
            by_condition[row.get("condition_id", row_index)].append(numeric)
        condition_means = np.asarray([np.mean(values) for values in by_condition.values()], dtype=np.float64)
        sample_values = np.asarray(pooled, dtype=np.float64)
        output[key] = {
            "mean": float(condition_means.mean()) if len(condition_means) else None,
            "std": float(condition_means.std(ddof=0)) if len(condition_means) else None,
            "conditions": int(len(condition_means)),
            "samples": int(len(sample_values)),
            "skipped_samples": int(skipped),
            "sample_mean": float(sample_values.mean()) if len(sample_values) else None,
            "sample_std": float(sample_values.std(ddof=0)) if len(sample_values) else None,
        }
    return output
