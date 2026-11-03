"""Local point-density targets and differentiable density estimates."""

from __future__ import annotations

import math
from numbers import Integral, Real

import torch


def _positive_finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _validate_inputs(
    points: torch.Tensor,
    mask: torch.Tensor,
    anchors: torch.Tensor,
) -> tuple[int, int, int, torch.dtype]:
    if not isinstance(points, torch.Tensor) or not isinstance(anchors, torch.Tensor):
        raise TypeError("points and anchors must be torch tensors")
    if not isinstance(mask, torch.Tensor):
        raise TypeError("mask must be a torch tensor")
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("points must have shape [B, N, 3]")
    if anchors.ndim != 3 or anchors.shape[-1] != 3:
        raise ValueError("anchors must have shape [B, A, 3]")
    if mask.shape != points.shape[:2]:
        raise ValueError("mask must have shape [B, N]")
    if mask.dtype != torch.bool:
        raise TypeError("mask must have boolean dtype")
    if points.shape[0] != anchors.shape[0]:
        raise ValueError("points and anchors must have the same batch size")
    if points.device != anchors.device or points.device != mask.device:
        raise ValueError("points, mask, and anchors must be on the same device")
    supported = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if points.dtype not in supported or anchors.dtype not in supported:
        raise TypeError("points and anchors must use a floating-point dtype")

    # Padding is allowed to contain arbitrary values (including NaN); only
    # coordinates selected by the mask participate in validation or counting.
    if not bool(torch.isfinite(points[mask]).all().item()):
        raise ValueError("valid point coordinates must be finite")
    if not bool(torch.isfinite(anchors).all().item()):
        raise ValueError("anchor coordinates must be finite")

    dtype = torch.promote_types(points.dtype, anchors.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    batch_size, point_count, _ = points.shape
    anchor_count = anchors.shape[1]
    return batch_size, point_count, anchor_count, dtype


def _sanitized_points(points: torch.Tensor, mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    converted = points.to(dtype=dtype)
    return torch.where(mask.unsqueeze(-1), converted, torch.zeros((), device=points.device, dtype=dtype))


def hard_local_counts(
    points: torch.Tensor,
    mask: torch.Tensor,
    anchors: torch.Tensor,
    radius: float,
) -> torch.Tensor:
    """Count valid points by nearest anchor within ``radius``.

    Points farther than ``radius`` from every anchor go into the final
    background channel. Each point contributes to exactly one channel, and
    padded points are ignored. Coordinates are expected to share a normalized
    coordinate system; no point-to-point correspondences are used.
    """
    radius = _positive_finite(radius, "radius")
    batch_size, point_count, anchor_count, dtype = _validate_inputs(points, mask, anchors)
    counts = torch.zeros((batch_size, anchor_count + 1), device=points.device, dtype=dtype)

    # Hard assignments are targets, so they intentionally carry no gradient.
    with torch.no_grad():
        point_values = _sanitized_points(points, mask, dtype)
        anchor_values = anchors.to(dtype=dtype)
        radius_squared = radius * radius
        for start in range(0, point_count, 256):
            stop = min(start + 256, point_count)
            point_chunk = point_values[:, start:stop]
            mask_chunk = mask[:, start:stop]
            if anchor_count:
                delta = point_chunk.unsqueeze(2) - anchor_values.unsqueeze(1)
                distances_squared = delta.square().sum(dim=-1)
                nearest_distance, nearest_anchor = distances_squared.min(dim=-1)
                assignments = torch.where(
                    nearest_distance <= radius_squared,
                    nearest_anchor,
                    torch.full_like(nearest_anchor, anchor_count),
                )
            else:
                assignments = torch.zeros_like(mask_chunk, dtype=torch.long)
            counts.scatter_add_(1, assignments, mask_chunk.to(dtype=dtype))
    return counts


def soft_local_counts(
    points: torch.Tensor,
    mask: torch.Tensor,
    anchors: torch.Tensor,
    radius: float,
    bandwidth: float,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Return differentiable, normalized soft counts for local anchors.

    Each valid point distributes one unit of mass over all anchors and a
    background channel. The logits are ``-distance**2 / (2 * bandwidth**2)``
    for anchors and ``-radius**2 / (2 * bandwidth**2)`` for background. Point
    chunks bound temporary pairwise-distance memory. Use the same partition
    for ground-truth and predicted points when forming density supervision.
    """
    radius = _positive_finite(radius, "radius")
    bandwidth = _positive_finite(bandwidth, "bandwidth")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral):
        raise TypeError("chunk_size must be a positive integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    batch_size, point_count, anchor_count, dtype = _validate_inputs(points, mask, anchors)
    point_values = _sanitized_points(points, mask, dtype)
    anchor_values = anchors.to(dtype=dtype)
    counts = torch.zeros((batch_size, anchor_count + 1), device=points.device, dtype=dtype)
    denominator = 2.0 * bandwidth * bandwidth
    background_logit = -(radius * radius) / denominator

    for start in range(0, point_count, int(chunk_size)):
        stop = min(start + int(chunk_size), point_count)
        point_chunk = point_values[:, start:stop]
        mask_chunk = mask[:, start:stop]
        if anchor_count:
            delta = point_chunk.unsqueeze(2) - anchor_values.unsqueeze(1)
            distances_squared = delta.square().sum(dim=-1)
            foreground_logits = -distances_squared / denominator
            background_logits = torch.full(
                (*foreground_logits.shape[:2], 1),
                background_logit,
                device=points.device,
                dtype=dtype,
            )
            memberships = torch.softmax(
                torch.cat((foreground_logits, background_logits), dim=-1), dim=-1
            )
        else:
            memberships = torch.ones(
                (*point_chunk.shape[:2], 1), device=points.device, dtype=dtype
            )
        memberships = memberships * mask_chunk.unsqueeze(-1).to(dtype=dtype)
        counts = counts + memberships.sum(dim=1)

    # Retain a graph edge to points for empty/all-padding batches so backward
    # produces zero gradients instead of failing on a constant result.
    zero_link = point_values.sum(dim=(1, 2)).unsqueeze(-1) * 0.0
    return counts + zero_link


__all__ = ["hard_local_counts", "soft_local_counts"]
