"""Geometric visibility of a complete posed mesh on the radar search-angle grid.

This is a condition/diagnostic model, not an RF or detection simulation.  The
confirmed pipeline searches the discrete ``b/e`` angles and returns the nearest
lattice point; here the complete mesh is rasterized into the same ``b/e`` grid
with an exact ray-triangle test per sub-beam.  The nearest front face owns each
sub-beam, and visible area, solid angle, incidence and range are aggregated to
fixed surface regions.  No measured point cloud is read.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

VISIBILITY_VERSION = 'human_visibility_v2'

REGION_FEATURE_NAMES = (
    'visible_area_fraction', 'visible_area_m2', 'total_area_m2',
    'front_area_fraction', 'backface_area_fraction', 'occluded_area_fraction',
    'visible_solid_angle_sr', 'visible_incidence_cos_mean',
    'visible_incidence_cos_min', 'visible_range_mean_m',
    'visible_range_min_m', 'anchor_center_visible', 'anchor_front_facing',
)
GLOBAL_FEATURE_NAMES = (
    'visible_area_fraction', 'visible_area_m2', 'total_area_m2',
    'visible_solid_angle_sr', 'visible_incidence_cos_mean',
    'visible_range_mean_m', 'anchor_visible_fraction', 'front_area_fraction',
)


def assign_faces_to_regions(template_vertices, faces, anchor_faces):
    """Partition all faces by nearest neutral-template anchor centroid.

    The partition is fixed across frames so region tokens keep the same
    identity.  Each anchor face is nearest to itself and therefore seeds its
    own region.  Returns the face->region map and per-region counts/areas.
    """
    vertices = np.asarray(template_vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    anchors = np.asarray(anchor_faces, dtype=np.int64).reshape(-1)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2
            or faces.shape[1] != 3 or not len(faces)):
        raise ValueError('Expected template vertices[V,3] and faces[F,3]')
    if not anchors.size or anchors.min() < 0 or anchors.max() >= len(faces):
        raise ValueError('anchor_faces must index existing faces')
    if len(np.unique(anchors)) != len(anchors):
        raise ValueError('anchor_faces must be unique')
    centroids = vertices[faces].mean(axis=1)
    anchor_centers = centroids[anchors]
    face_region = np.argmin(
        ((centroids[:, None, :] - anchor_centers[None, :, :]) ** 2).sum(axis=-1), axis=1)
    if not np.array_equal(face_region[anchors], np.arange(len(anchors))):
        raise ValueError('Anchor faces must remain in their own regions')
    area = 0.5 * np.linalg.norm(
        np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                 vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    return dict(
        face_region=face_region.astype(np.int32),
        region_face_counts=np.bincount(face_region, minlength=len(anchors)).astype(np.int64),
        region_neutral_face_area_m2=np.bincount(
            face_region, weights=area, minlength=len(anchors)).astype(np.float64),
    )


@lru_cache(maxsize=16)
def _cached_angular_pixels(angle_limit_deg, angle_step_deg, supersample):
    steps = angle_limit_deg / angle_step_deg
    if abs(steps - round(steps)) > 1e-9:
        raise ValueError('Angle limit must be an integer number of steps')
    n = 2 * int(round(steps)) * supersample
    sub_step = angle_step_deg / supersample
    centers = -angle_limit_deg + (np.arange(n) + .5) * sub_step
    b, e = np.meshgrid(centers, centers, indexing='ij')
    u, v = np.sin(np.deg2rad(b)), np.sin(np.deg2rad(e))
    remaining = 1. - u * u - v * v
    feasible = remaining > 0.
    z = -np.sqrt(np.maximum(remaining, 0.))
    directions = np.stack((-u, -v, z), axis=-1).reshape(-1, 3)
    # dOmega = cos(b) cos(e) / |z| db de for the confirmed CSV parameterization.
    cell = np.deg2rad(sub_step) ** 2
    solid_angle = np.where(
        feasible,
        cell * np.cos(np.deg2rad(b)) * np.cos(np.deg2rad(e))
        / np.maximum(-z, 1e-12), 0.).reshape(-1)
    arrays = (directions, solid_angle, feasible.reshape(-1))
    for array in arrays:
        array.setflags(write=False)
    return dict(n=n, sub_step_deg=sub_step, directions=directions,
                solid_angle=solid_angle, feasible=feasible.reshape(-1))


def _angular_pixels(config, supersample):
    if int(supersample) != supersample or supersample < 1:
        raise ValueError('supersample must be a positive integer')
    return dict(_cached_angular_pixels(
        float(config.angle_limit_deg), float(config.angle_step_deg), int(supersample)))


def _ray_triangle(origin, directions, v0, e1, e2, near=1e-6, tolerance=1e-7):
    """Möller–Trumbore for many unit rays and one triangle; t is range."""
    h = np.cross(directions, e2)
    det = np.einsum('ij,j->i', h, e1)
    valid = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    np.divide(1., det, out=inv, where=valid)
    s = origin - v0
    u = inv * np.einsum('ij,j->i', h, s)
    q = np.cross(s, e1)
    v = inv * np.einsum('ij,j->i', directions, q)
    t = inv * np.dot(q, e2)
    hit = (valid & (u >= -tolerance) & (v >= -tolerance)
           & (u + v <= 1. + tolerance) & (t > near))
    return hit, t


def _face_occluded(origin, direction, v0, e1, e2, max_range):
    """True if any triangle is hit strictly closer than max_range."""
    h = np.cross(direction[None, :], e2)
    det = np.einsum('ij,ij->i', h, e1)
    valid = np.abs(det) > 1e-12
    inv = np.zeros_like(det)
    np.divide(1., det, out=inv, where=valid)
    s = origin - v0
    u = inv * np.einsum('ij,ij->i', h, s)
    q = np.cross(s, e1)
    v = inv * np.einsum('ij,ij->i', direction[None, :], q)
    t = inv * np.einsum('ij,ij->i', q, e2)
    return bool((valid & (u >= -1e-7) & (v >= -1e-7)
                 & (u + v <= 1. + 1e-7) & (t > 1e-6) & (t < max_range)).any())


def _edge_angle_bounds(triangle, radar):
    """Exact extrema of direction cosines along all three projected edges."""
    relative = triangle - radar
    candidates = [relative]
    for a, b in ((0, 1), (1, 2), (2, 0)):
        start = relative[a]
        delta = relative[b] - start
        aa, ad, dd = start @ start, start @ delta, delta @ delta
        for axis in (0, 1):
            # d/dt [(a_i + t*d_i) / |a + t*d|] has a linear numerator.
            numerator = delta[axis] * aa - start[axis] * ad
            slope = delta[axis] * ad - start[axis] * dd
            if slope != 0.:
                t = -numerator / slope
                if 0. < t < 1.:
                    candidates.append((start + t * delta)[None, :])
    points = np.vstack(candidates)
    angles = np.rad2deg(np.arcsin(np.clip(
        -points[:, :2] / np.linalg.norm(points, axis=1)[:, None], -1., 1.)))
    return angles.min(axis=0), angles.max(axis=0)


def angular_first_hits(tri, front, in_front, radar, pixels, limit, *,
                       raster_backend='numpy', native_cache_dir=None, active=None):
    """Nearest range and triangle ID for each active pixel of a regular angular grid."""
    projectable = in_front.any(axis=1)
    n = pixels['n']
    step, directions = pixels['sub_step_deg'], pixels['directions']
    feasible = pixels['feasible'] if active is None else pixels['feasible'] & active
    if raster_backend == 'numpy':
        depth = np.full(n * n, np.inf)
        pixel_face = np.full(n * n, -1, np.int32)
        for face in np.flatnonzero(front & projectable):
            if in_front[face].all():
                # Fixed edge samples can miss arbitrarily narrow angular extrema.
                lower, upper = _edge_angle_bounds(tri[face], radar)
                lo_b = max(int(np.floor((lower[0] + limit) / step)) - 1, 0)
                hi_b = min(int(np.floor((upper[0] + limit) / step)) + 1, n - 1)
                lo_e = max(int(np.floor((lower[1] + limit) / step)) - 1, 0)
                hi_e = min(int(np.floor((upper[1] + limit) / step)) + 1, n - 1)
            else:
                # A face crossing the sensor plane can still have forward hits.
                lo_b = lo_e = 0
                hi_b = hi_e = n - 1
            if lo_b > hi_b or lo_e > hi_e:
                continue
            gb, ge = np.meshgrid(np.arange(lo_b, hi_b + 1), np.arange(lo_e, hi_e + 1),
                                 indexing='ij')
            ids = (gb * n + ge).reshape(-1)
            ids = ids[feasible[ids]]
            if not len(ids):
                continue
            hit, distance = _ray_triangle(
                radar, directions[ids], tri[face, 0],
                tri[face, 1] - tri[face, 0], tri[face, 2] - tri[face, 0])
            accepted = hit & (distance < depth[ids])
            depth[ids[accepted]] = distance[accepted]
            pixel_face[ids[accepted]] = face
    else:
        # Importing the helper is lazy so the default NumPy path has no compiler
        # or native-library dependency.
        from .physics_visibility_native import rasterize
        depth, pixel_face = rasterize(
            tri, front, in_front, radar, directions, feasible, n,
            limit, step, cache_dir=native_cache_dir)
    return depth, pixel_face


def visibility_evidence(vertices, faces, radar_position, grid, *, supersample=8,
                        face_region=None, anchor_faces=None,
                        occlusion_tolerance_m=1e-3, raster_backend='numpy',
                        native_cache_dir=None):
    """Rasterize one mesh frame and aggregate visibility to fixed regions."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    radar = np.asarray(radar_position, dtype=np.float64)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2
            or faces.shape[1] != 3 or radar.shape != (3,)):
        raise ValueError('Expected vertices[V,3], faces[F,3] and radar[3]')
    if not len(vertices) or not len(faces):
        raise ValueError('Mesh must contain vertices and faces')
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('faces must index existing vertices')
    if not (np.isfinite(vertices).all() and np.isfinite(radar).all()):
        raise ValueError('Mesh and radar must be finite')
    if not np.isfinite(occlusion_tolerance_m) or occlusion_tolerance_m <= 0:
        raise ValueError('occlusion_tolerance_m must be finite and positive')
    if raster_backend not in ('numpy', 'native'):
        raise ValueError("raster_backend must be 'numpy' or 'native'")
    pixels = _angular_pixels(grid.config, supersample)
    n, limit = pixels['n'], grid.config.angle_limit_deg
    directions = pixels['directions']
    solid_angle = pixels['solid_angle']

    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid_face = double_area > 1e-14
    normals = np.zeros_like(cross)
    np.divide(cross, double_area[:, None], out=normals, where=valid_face[:, None])
    areas = .5 * double_area
    centers = tri.mean(axis=1)
    front = valid_face & (np.einsum('ij,ij->i', normals, radar - centers) > 0.)

    rel = vertices - radar
    in_front = (rel[:, 2] < -1e-6)[faces]
    depth, pixel_face = angular_first_hits(
        tri, front, in_front, radar, pixels, limit,
        raster_backend=raster_backend, native_cache_dir=native_cache_dir)

    hit_pixel = pixel_face >= 0
    face_id = pixel_face[hit_pixel]
    hit_range = depth[hit_pixel].astype(np.float64)
    hit_direction = directions[hit_pixel]
    cos_incidence = np.einsum('ij,ij->i', normals[face_id], -hit_direction)
    cos_incidence = np.maximum(cos_incidence, 1e-9)
    visible_area = hit_range ** 2 * solid_angle[hit_pixel] / cos_incidence

    if face_region is None:
        face_region = np.zeros(len(faces), dtype=np.int64)
    face_region = np.asarray(face_region, dtype=np.int64).reshape(-1)
    if len(face_region) != len(faces) or face_region.min() < 0:
        raise ValueError('face_region must have one nonnegative entry per face')
    regions = int(face_region.max()) + 1
    if anchor_faces is not None:
        anchors = np.asarray(anchor_faces, dtype=np.int64).reshape(-1)
        if len(anchors) != regions:
            raise ValueError('anchor_faces must have one face per region')
    else:
        anchors = None

    total_area = np.bincount(face_region, weights=areas, minlength=regions)
    front_area = np.bincount(face_region, weights=np.where(front, areas, 0.),
                             minlength=regions)
    visible = np.bincount(face_region[face_id], weights=visible_area,
                          minlength=regions)
    visible_solid = np.bincount(face_region[face_id], weights=solid_angle[hit_pixel],
                                minlength=regions)
    weighted_cos = np.bincount(face_region[face_id],
                               weights=visible_area * cos_incidence, minlength=regions)
    weighted_range = np.bincount(face_region[face_id],
                                 weights=visible_area * hit_range, minlength=regions)
    range_min = np.full(regions, np.inf)
    np.minimum.at(range_min, face_region[face_id], hit_range)
    cos_min = np.full(regions, np.inf)
    np.minimum.at(cos_min, face_region[face_id], cos_incidence)

    visible_fraction = np.divide(visible, total_area, out=np.zeros(regions),
                                 where=total_area > 0)
    front_fraction = np.divide(front_area, total_area, out=np.zeros(regions),
                               where=total_area > 0)
    visible_fraction = np.clip(visible_fraction, 0., 1.)
    visible_fraction = np.minimum(visible_fraction, front_fraction)
    mean_cos = np.divide(weighted_cos, visible, out=np.zeros(regions),
                         where=visible > 0)
    mean_range = np.divide(weighted_range, visible, out=np.zeros(regions),
                           where=visible > 0)

    anchor_face_visible = np.zeros(regions, dtype=bool)
    anchor_front = np.zeros(regions, dtype=bool)
    if anchors is not None:
        anchor_centers = centers[anchors]
        anchor_normals = normals[anchors]
        anchor_front = np.einsum('ij,ij->i', anchor_normals, radar - anchor_centers) > 0.
        anchor_ranges = np.linalg.norm(anchor_centers - radar, axis=1)
        rel_anchor = anchor_centers - radar
        au = np.zeros(regions)
        av = np.zeros(regions)
        np.divide(-rel_anchor[:, 0], anchor_ranges, out=au, where=anchor_ranges > 1e-12)
        np.divide(-rel_anchor[:, 1], anchor_ranges, out=av, where=anchor_ranges > 1e-12)
        anchor_b = np.rad2deg(np.arcsin(np.clip(au, -1., 1.)))
        anchor_e = np.rad2deg(np.arcsin(np.clip(av, -1., 1.)))
        in_grid = ((np.abs(anchor_b) <= limit) & (np.abs(anchor_e) <= limit)
                   & (1. - np.sin(np.deg2rad(anchor_b)) ** 2
                      - np.sin(np.deg2rad(anchor_e)) ** 2 > 0.)
                   & (anchor_ranges > 1e-6) & (rel_anchor[:, 2] < -1e-6))
        e1 = tri[:, 1] - tri[:, 0]
        e2 = tri[:, 2] - tri[:, 0]
        for region in np.flatnonzero(anchor_front & in_grid):
            direction = rel_anchor[region] / anchor_ranges[region]
            anchor_face_visible[region] = not _face_occluded(
                radar, direction, tri[:, 0], e1, e2,
                anchor_ranges[region] - occlusion_tolerance_m)
        anchor_face_visible &= anchor_front & in_grid

    features = np.zeros((regions, len(REGION_FEATURE_NAMES)), dtype=np.float32)
    features[:, 0] = visible_fraction
    features[:, 1] = visible
    features[:, 2] = total_area
    features[:, 3] = front_fraction
    features[:, 4] = 1. - front_fraction
    features[:, 5] = np.clip(front_fraction - visible_fraction, 0., None)
    features[:, 6] = visible_solid
    features[:, 7] = mean_cos
    features[:, 8] = np.where(np.isfinite(cos_min), cos_min, 0.)
    features[:, 9] = mean_range
    features[:, 10] = np.where(np.isfinite(range_min), range_min, 0.)
    features[:, 11] = anchor_face_visible.astype(np.float32)
    features[:, 12] = anchor_front.astype(np.float32)

    total = float(total_area.sum())
    visible_total = float(visible.sum())
    global_features = np.zeros(len(GLOBAL_FEATURE_NAMES), dtype=np.float32)
    global_features[0] = min(visible_total / total, 1.) if total > 0 else 0.
    global_features[1] = visible_total
    global_features[2] = total
    global_features[3] = float(visible_solid.sum())
    global_features[4] = float(mean_cos @ visible / visible_total) if visible_total > 0 else 0.
    global_features[5] = float(mean_range @ visible / visible_total) if visible_total > 0 else 0.
    global_features[6] = float(anchor_face_visible.mean()) if anchors is not None else 0.
    global_features[7] = float(front_area.sum() / total) if total > 0 else 0.

    return dict(
        valid=bool(total > 0),
        region_features=features, global_features=global_features,
        pixel_face=pixel_face.reshape(n, n), pixel_range=depth.reshape(n, n),
        # The angle table is shared internally and read-only; return a fresh
        # writable array to preserve the historical result contract.
        pixel_solid_angle=solid_angle.reshape(n, n).copy(),
    )
