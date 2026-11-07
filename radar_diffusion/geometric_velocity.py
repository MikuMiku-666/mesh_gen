"""Deterministic nearest-body velocity extrapolation, without learned weights."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def nearest_radial_velocity(points, anchors, anchor_velocity, radar_position, *,
                            max_distance_m=None, positive_direction='away', csv_units_per_mps=1.):
    """World XYZ/velocity in meters and m/s; None radius allows arbitrary distance.

    Invalid sight lines or unavailable anchors yield NaN, never measured zero.
    XYZ is not moved. Tied anchors follow cKDTree's nearest-neighbor convention.
    """
    points, anchors, anchor_velocity, radar = (
        np.asarray(x, dtype=np.float64) for x in (points, anchors, anchor_velocity, radar_position))
    if (points.ndim != 2 or points.shape[1] != 3 or anchors.ndim != 2 or anchors.shape[1] != 3
            or anchor_velocity.shape != anchors.shape or radar.shape != (3,)):
        raise ValueError('Expected points[N,3], anchors[A,3], velocities[A,3], radar[3]')
    if not all(np.isfinite(x).all() for x in (points, anchors, anchor_velocity, radar)):
        raise ValueError('Nonfinite geometry or velocity')
    if (positive_direction not in ('away', 'toward') or not np.isfinite(csv_units_per_mps)
            or csv_units_per_mps <= 0 or (max_distance_m is not None
            and (not np.isfinite(max_distance_m) or max_distance_m <= 0))):
        raise ValueError('Invalid velocity convention or distance limit')
    n = len(points)
    velocity = np.full(n, np.nan)
    distance = np.full(n, np.inf)
    nearest = np.full(n, -1, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    if n and len(anchors):
        distance, nearest = cKDTree(anchors).query(points)
        sight = points - radar  # positive away
        length = np.linalg.norm(sight, axis=-1)
        valid = length > 1e-8
        if max_distance_m is not None:
            valid &= distance <= max_distance_m
        velocity[valid] = (anchor_velocity[nearest[valid]] * sight[valid]).sum(-1) / length[valid]
        velocity *= csv_units_per_mps * (1 if positive_direction == 'away' else -1)
    return dict(velocity=velocity, valid=valid, nearest_distance_m=distance, nearest_anchor=nearest)


def surface_radial_velocity(points, surface, xyz_scale, **kwargs):
    """Adapter for normalized Th-relative XYZ and the existing 22D SMPL cache.

    Only columns 0:3 were normalized; 15:18 retain anchor-minus-radar meters,
    and 18:21 retain world velocity m/s. Translation cancels in a common frame.
    """
    surface = np.asarray(surface)
    if surface.ndim != 2 or surface.shape[1] != 22 or not len(surface):
        raise ValueError('Requires nonempty 22D surface-velocity geometry')
    if not np.isfinite(xyz_scale) or xyz_scale <= 0:
        raise ValueError('xyz_scale must be finite and positive')
    anchors = surface[:, :3].astype(np.float64) * xyz_scale
    radar = anchors[0] - surface[0, 15:18]
    if not np.allclose(anchors - surface[:, 15:18], radar, atol=1e-5, rtol=0):
        raise ValueError('Surface anchors do not share a consistent radar position')
    return nearest_radial_velocity(np.asarray(points) * xyz_scale, anchors, surface[:, 18:21],
                                   radar, **kwargs)
