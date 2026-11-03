from __future__ import annotations

import numpy as np
import pytest

from radar_diffusion.metrics import evaluate_cloud_pair


RADAR_POSITION = (0.0, 0.0, 2.1)
VOXEL_MASS_KEYS = (
    "voxel_mass_tv_5cm",
    "voxel_mass_tv_10cm",
    "voxel_mass_tv_20cm",
)
NEIGHBOR_FRACTION_KEYS = (
    "neighbor_fraction_w1_5cm",
    "neighbor_fraction_w1_10cm",
    "neighbor_fraction_w1_20cm",
)


def _clustered_cloud() -> np.ndarray:
    """Three compact, clearly non-uniform clusters with deterministic offsets."""
    signs = np.asarray(
        [
            [-1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    offsets = signs * np.float32(0.006)
    centers = np.asarray(
        [
            [-0.54, -0.34, 0.46],
            [0.46, -0.34, 0.46],
            [0.46, 0.66, 0.86],
        ],
        dtype=np.float32,
    )
    return np.concatenate([center + offsets for center in centers], axis=0)


def _uniform_cloud_with_same_count() -> np.ndarray:
    """A fixed 4 x 3 x 2 grid, with the same 24 points as the clustered cloud."""
    x = (-0.53, -0.13, 0.27, 0.67)
    y = (-0.32, 0.08, 0.48)
    z = (0.48, 0.88)
    return np.asarray(
        [[xv, yv, zv] for xv in x for yv in y for zv in z],
        dtype=np.float32,
    )


def _evaluate(generated: np.ndarray, reference: np.ndarray) -> dict[str, float | None]:
    return evaluate_cloud_pair(generated, reference, RADAR_POSITION)


def test_matching_realistic_clusters_have_zero_density_error() -> None:
    clustered = _clustered_cloud()

    result = _evaluate(clustered, clustered.copy())

    assert result["chamfer_m"] == pytest.approx(0.0)
    for key in (*VOXEL_MASS_KEYS, *NEIGHBOR_FRACTION_KEYS):
        assert result[key] == pytest.approx(0.0)


def test_uniformizing_same_point_count_is_worse_than_matching_clusters() -> None:
    clustered = _clustered_cloud()
    uniform = _uniform_cloud_with_same_count()
    assert len(uniform) == len(clustered)

    matched = _evaluate(clustered, clustered)
    spread = _evaluate(uniform, clustered)

    for key in (*VOXEL_MASS_KEYS, *NEIGHBOR_FRACTION_KEYS):
        assert matched[key] == pytest.approx(0.0)
        assert spread[key] is not None and spread[key] > matched[key]


def test_moving_a_cluster_to_the_wrong_world_location_increases_mass_error() -> None:
    clustered = _clustered_cloud()
    moved = clustered + np.asarray([2.0, 0.0, 0.0], dtype=np.float32)

    matched = _evaluate(clustered, clustered)
    misplaced = _evaluate(moved, clustered)

    assert misplaced["chamfer_m"] > matched["chamfer_m"]
    for key in VOXEL_MASS_KEYS:
        assert misplaced[key] == pytest.approx(1.0)
        assert misplaced[key] > matched[key]


def test_voxel_mass_tv_uses_normalized_mass_when_every_point_is_duplicated() -> None:
    clustered = _clustered_cloud()
    duplicated = np.repeat(clustered, repeats=2, axis=0)
    assert len(duplicated) == 2 * len(clustered)

    result = _evaluate(duplicated, clustered)

    for key in VOXEL_MASS_KEYS:
        assert result[key] == pytest.approx(0.0)


def test_density_metrics_are_invariant_to_point_order_above_query_sample_limit() -> None:
    # Repeated exact coordinates keep this deterministic while exercising the
    # metric's deterministic <=512-query sample on a cloud larger than 512.
    cloud = np.tile(_clustered_cloud(), (22, 1))
    assert len(cloud) > 512

    ordered = _evaluate(cloud, cloud)
    reordered = _evaluate(cloud[::-1].copy(), cloud)

    for key in (*VOXEL_MASS_KEYS, *NEIGHBOR_FRACTION_KEYS):
        assert reordered[key] == pytest.approx(ordered[key])


def test_empty_and_singleton_cloud_boundaries() -> None:
    empty = np.empty((0, 3), dtype=np.float32)
    singleton = np.asarray([[0.26, 0.48, 0.88]], dtype=np.float32)
    moved_singleton = singleton + np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    two_points = np.concatenate(
        [singleton, singleton + np.asarray([[0.01, 0.0, 0.0]], dtype=np.float32)],
        axis=0,
    )

    both_empty = _evaluate(empty, empty)
    one_empty = _evaluate(empty, singleton)
    same_singleton = _evaluate(singleton, singleton)
    moved_singleton_pair = _evaluate(moved_singleton, singleton)
    one_side_singleton = _evaluate(singleton, two_points)

    for key in VOXEL_MASS_KEYS:
        assert both_empty[key] is None
        assert one_empty[key] == pytest.approx(1.0)
        assert same_singleton[key] == pytest.approx(0.0)
        assert moved_singleton_pair[key] == pytest.approx(1.0)
    for key in NEIGHBOR_FRACTION_KEYS:
        assert both_empty[key] is None
        assert one_empty[key] is None
        assert same_singleton[key] is None
        assert moved_singleton_pair[key] is None
        assert one_side_singleton[key] is None


def test_isolated_reference_point_is_kept_in_mass_and_neighbor_distributions() -> None:
    clustered = _clustered_cloud()
    isolated = np.asarray([[3.26, -1.34, 2.46]], dtype=np.float32)
    reference_with_isolate = np.concatenate([clustered, isolated], axis=0)

    exact = _evaluate(reference_with_isolate, reference_with_isolate)
    without_isolate = _evaluate(clustered, reference_with_isolate)

    for key in (*VOXEL_MASS_KEYS, *NEIGHBOR_FRACTION_KEYS):
        assert exact[key] == pytest.approx(0.0)
    for key in VOXEL_MASS_KEYS:
        assert without_isolate[key] is not None and without_isolate[key] > 0.0
    for key in NEIGHBOR_FRACTION_KEYS:
        assert without_isolate[key] is not None and without_isolate[key] > 0.0
