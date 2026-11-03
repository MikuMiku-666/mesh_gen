from __future__ import annotations

import pytest
import torch

from radar_diffusion.density import hard_local_counts, soft_local_counts


def test_hard_counts_assign_nearest_in_radius_and_conserve_valid_points():
    points = torch.tensor(
        [
            [[0.1, 0.0, 0.0], [0.9, 0.0, 0.0], [2.5, 0.0, 0.0], [float("nan"), 0.0, 0.0]],
            [[float("nan"), 1.0, 0.0], [float("nan"), 0.0, 0.0], [float("nan"), 0.0, 0.0], [float("nan"), 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[True, True, True, False], [False, False, False, False]])
    anchors = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])

    counts = hard_local_counts(points, mask, anchors, radius=0.4)

    torch.testing.assert_close(counts[0], torch.tensor([1.0, 1.0, 1.0]))
    torch.testing.assert_close(counts[1], torch.zeros(3))
    torch.testing.assert_close(counts.sum(dim=1), mask.sum(dim=1).float())


def test_hard_counts_are_permutation_equivariant_for_anchors_and_invariant_for_points():
    points = torch.tensor([[[0.05, 0.0, 0.0], [0.95, 0.0, 0.0], [2.0, 0.0, 0.0]]])
    mask = torch.ones((1, 3), dtype=torch.bool)
    anchors = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])

    expected = hard_local_counts(points, mask, anchors, radius=0.2)
    point_order = torch.tensor([2, 0, 1])
    anchor_order = torch.tensor([1, 0])
    reordered = hard_local_counts(
        points[:, point_order], mask[:, point_order], anchors[:, anchor_order], radius=0.2
    )

    torch.testing.assert_close(reordered, expected[:, [1, 0, 2]])


def test_soft_counts_conserve_mass_and_are_permutation_equivariant():
    points = torch.tensor([[[0.1, 0.0, 0.0], [0.8, 0.1, 0.0], [1.7, 0.0, 0.0], [9.0, 9.0, 9.0]]])
    mask = torch.tensor([[True, True, True, False]])
    anchors = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])

    counts = soft_local_counts(points, mask, anchors, radius=0.5, bandwidth=0.3, chunk_size=2)
    point_order = torch.tensor([2, 0, 1, 3])
    anchor_order = torch.tensor([1, 0])
    reordered = soft_local_counts(
        points[:, point_order], mask[:, point_order], anchors[:, anchor_order],
        radius=0.5, bandwidth=0.3, chunk_size=1,
    )

    torch.testing.assert_close(counts.sum(dim=1), mask.sum(dim=1).float(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(reordered, counts[:, [1, 0, 2]], atol=1e-6, rtol=1e-6)


def test_soft_counts_ignore_padded_values_including_nan():
    anchors = torch.tensor([[[0.0, 0.0, 0.0]]])
    mask = torch.tensor([[True, False, False]])
    first = torch.tensor([[[0.2, 0.1, 0.0], [float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]]])
    second = torch.tensor([[[0.2, 0.1, 0.0], [1000.0, -500.0, 12.0], [float("nan"), 2.0, 3.0]]])

    first_counts = soft_local_counts(first, mask, anchors, radius=0.5, bandwidth=0.2)
    second_counts = soft_local_counts(second, mask, anchors, radius=0.5, bandwidth=0.2)

    torch.testing.assert_close(first_counts, second_counts)


def test_soft_counts_have_nonzero_coordinate_gradient():
    points = torch.tensor([[[0.3, 0.0, 0.0]]], requires_grad=True)
    mask = torch.ones((1, 1), dtype=torch.bool)
    anchors = torch.zeros((1, 1, 3))

    counts = soft_local_counts(points, mask, anchors, radius=0.4, bandwidth=0.5)
    counts[0, 0].backward()

    assert points.grad is not None
    assert torch.isfinite(points.grad).all()
    assert points.grad.abs().sum() > 0


def test_soft_counts_empty_and_all_padding_batches_keep_zero_gradient_graph():
    points = torch.tensor(
        [[[float("nan"), 0.0, 0.0], [3.0, 2.0, 1.0]], [[float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0]]],
        requires_grad=True,
    )
    mask = torch.zeros((2, 2), dtype=torch.bool)
    anchors = torch.zeros((2, 2, 3))

    counts = soft_local_counts(points, mask, anchors, radius=0.5, bandwidth=0.2)
    assert counts.requires_grad
    torch.testing.assert_close(counts, torch.zeros_like(counts))
    counts.sum().backward()
    assert points.grad is not None
    torch.testing.assert_close(points.grad, torch.zeros_like(points))

    empty_points = torch.empty((2, 0, 3), requires_grad=True)
    empty_counts = soft_local_counts(
        empty_points, torch.empty((2, 0), dtype=torch.bool), anchors, radius=0.5, bandwidth=0.2
    )
    empty_counts.sum().backward()
    assert empty_points.grad is not None
    torch.testing.assert_close(empty_points.grad, torch.zeros_like(empty_points))


def test_soft_counts_with_no_anchors_put_all_mass_in_background():
    points = torch.tensor([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]])
    mask = torch.tensor([[True, False]])
    anchors = torch.empty((1, 0, 3))

    counts = soft_local_counts(points, mask, anchors, radius=0.5, bandwidth=0.2)

    torch.testing.assert_close(counts, torch.tensor([[1.0]]))


@pytest.mark.parametrize(
    ("radius", "bandwidth", "chunk_size", "exception"),
    [
        (0.0, 0.2, 2, ValueError),
        (0.5, float("inf"), 2, ValueError),
        (0.5, 0.2, 0, ValueError),
        ("small", 0.2, 2, TypeError),
        (0.5, 0.2, 1.5, TypeError),
    ],
)
def test_soft_counts_validate_scalar_arguments(radius, bandwidth, chunk_size, exception):
    points = torch.zeros((1, 1, 3))
    mask = torch.ones((1, 1), dtype=torch.bool)
    anchors = torch.zeros((1, 1, 3))
    with pytest.raises(exception):
        soft_local_counts(points, mask, anchors, radius, bandwidth, chunk_size)


def test_density_helpers_validate_shapes_masks_and_valid_coordinates():
    points = torch.zeros((1, 2, 3))
    anchors = torch.zeros((1, 1, 3))
    with pytest.raises(ValueError, match="mask must have shape"):
        hard_local_counts(points, torch.ones((1, 1), dtype=torch.bool), anchors, radius=0.2)
    with pytest.raises(TypeError, match="boolean dtype"):
        soft_local_counts(points, torch.ones((1, 2)), anchors, radius=0.2, bandwidth=0.1)

    points[0, 0, 0] = float("nan")
    mask = torch.tensor([[True, False]])
    with pytest.raises(ValueError, match="valid point coordinates"):
        hard_local_counts(points, mask, anchors, radius=0.2)

    points[0, 0, 0] = 0.0
    anchors[0, 0, 1] = float("inf")
    with pytest.raises(ValueError, match="anchor coordinates"):
        soft_local_counts(points, mask, anchors, radius=0.2, bandwidth=0.1)
