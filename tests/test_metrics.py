from __future__ import annotations

import numpy as np
import pytest
import torch

from radar_diffusion.evaluate import chamfer_distance
from radar_diffusion.metrics import CHAMFER_TAIL_KEYS, evaluate_cloud_pair, summarize_metric_rows


def test_point_reordering_does_not_change_pair_metrics() -> None:
    points = np.asarray([[0.0, 0.0, 0.0], [0.2, 0.1, -0.1], [-0.3, 0.2, 0.4]])
    result = evaluate_cloud_pair(points[::-1].copy(), points, (0.0, 0.0, 2.1))

    assert result["chamfer_m"] == pytest.approx(0.0)
    assert [result[key] for key in CHAMFER_TAIL_KEYS] == pytest.approx([0.0, 0.0, 0.0])
    assert result["centroid_l2_m"] == pytest.approx(0.0)
    assert result["f1_5cm"] == pytest.approx(1.0)
    assert result["voxel_iou_10cm"] == pytest.approx(1.0)


@pytest.mark.parametrize(("count", "expected"), [
    (20, [1.5, 1.475, 0.8]),
    (21, [1.475, 1.45, 0.775]),
    (100, [1.4, 1.325, 0.6625]),
])
def test_tail_chamfer_averages_each_direction_with_its_own_count(count: int, expected: list[float]) -> None:
    reference = np.zeros((10, 3))
    reference[-1, 0] = 3.0
    generated = np.zeros((count, 3))
    generated[:5, 0] = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = evaluate_cloud_pair(generated, reference, (0.0, 0.0, 2.1))

    assert [result[key] for key in CHAMFER_TAIL_KEYS] == pytest.approx(expected)


def test_world_metrics_keep_absolute_translation() -> None:
    reference = torch.tensor([[0.0, 0.0, 1.0], [0.2, 0.0, 1.0]])
    generated = reference + torch.tensor([0.3, 0.0, 0.0])
    result = evaluate_cloud_pair(generated, reference, (0.0, 0.0, 2.1))

    assert result["centroid_dx_m"] == pytest.approx(0.3, abs=1e-6)
    assert result["centroid_l2_m"] == pytest.approx(0.3, abs=1e-6)
    assert result["bbox_q05_dx_m"] == pytest.approx(0.3, abs=1e-6)
    assert result["chamfer_m"] > 0.0


def test_threshold_precision_recall_and_f1_use_point_to_cloud_hits() -> None:
    generated = np.asarray([[0.0, 0.0, 0.0], [0.31, 0.0, 0.0]])
    reference = np.asarray([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    result = evaluate_cloud_pair(generated, reference, (0.0, 0.0, 2.1))

    assert result["precision_5cm"] == pytest.approx(0.5)
    assert result["recall_5cm"] == pytest.approx(0.5)
    assert result["f1_5cm"] == pytest.approx(0.5)
    assert result["precision_10cm"] == pytest.approx(1.0)
    assert result["recall_10cm"] == pytest.approx(1.0)
    assert result["f1_10cm"] == pytest.approx(1.0)


def test_empty_clouds_are_counted_without_inventing_geometry() -> None:
    empty = np.empty((0, 3), dtype=np.float32)
    point = np.asarray([[0.0, 0.0, 0.0]])

    both_empty = evaluate_cloud_pair(empty, empty, (0.0, 0.0, 2.1))
    assert both_empty["empty_match"] == 1.0
    assert both_empty["chamfer_m"] is None
    assert all(both_empty[key] is None for key in CHAMFER_TAIL_KEYS)
    assert both_empty["centroid_l2_m"] is None
    assert both_empty["f1_10cm"] is None
    assert both_empty["voxel_iou_10cm"] is None

    one_empty = evaluate_cloud_pair(empty, point, (0.0, 0.0, 2.1))
    assert one_empty["empty_match"] == 0.0
    assert one_empty["f1_10cm"] == 0.0
    assert one_empty["voxel_iou_10cm"] == 0.0
    assert one_empty["chamfer_m"] is None
    assert all(one_empty[key] is None for key in CHAMFER_TAIL_KEYS)


def test_radar_view_metrics_use_downward_axis_and_world_height() -> None:
    radar = (0.0, 0.0, 2.1)
    directly_below = np.asarray([[0.0, 0.0, 1.1]])
    one_meter_off_axis = np.asarray([[1.0, 0.0, 2.1]])
    result = evaluate_cloud_pair(one_meter_off_axis, directly_below, radar,
                                 direction=(0.0, 0.0, -1.0))

    assert result["radar_range_w1_m"] == pytest.approx(0.0, abs=1e-6)
    assert result["radar_offaxis_w1_rad"] == pytest.approx(np.pi / 2)
    assert result["radar_azimuth_w1_rad"] == pytest.approx(0.0)
    assert result["radar_height_w1_m"] == pytest.approx(1.0)


def test_azimuth_wasserstein_wraps_at_the_circle_seam() -> None:
    radar = (0.0, 0.0, 0.0)
    reference = np.asarray([[-1.0, 0.01, 0.0]])
    generated = np.asarray([[-1.0, -0.01, 0.0]])
    result = evaluate_cloud_pair(generated, reference, radar)

    assert result["radar_azimuth_w1_rad"] < 0.03


def test_metric_summary_averages_seeds_within_each_condition_first() -> None:
    summary = summarize_metric_rows([
        {"condition_id": "a", "chamfer_m": 1.0},
        {"condition_id": "a", "chamfer_m": 3.0},
        {"condition_id": "b", "chamfer_m": 10.0},
        {"condition_id": "b", "chamfer_m": None},
    ], metric_keys=("chamfer_m",))

    assert summary["chamfer_m"]["mean"] == pytest.approx(6.0)
    assert summary["chamfer_m"]["std"] == pytest.approx(4.0)
    assert summary["chamfer_m"]["sample_mean"] == pytest.approx(14.0 / 3.0)
    assert summary["chamfer_m"]["conditions"] == 2
    assert summary["chamfer_m"]["samples"] == 3
    assert summary["chamfer_m"]["skipped_samples"] == 1


def test_legacy_chamfer_api_is_kept() -> None:
    generated = torch.tensor([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    reference = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    assert chamfer_distance(generated, reference) == pytest.approx(0.5)
    assert chamfer_distance(generated[:0], reference) is None
