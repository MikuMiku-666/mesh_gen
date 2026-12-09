"""Full-mesh SMPL first-hit RD priors, measured XYZV RD backprojection, and clip dataset."""

from __future__ import annotations

from collections import OrderedDict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

from .data_v5 import collate_clips
from .fmcw import RANGE_STEP, SLOW, VELOCITY_STEP
from .physics_visibility import _cached_angular_pixels, angular_first_hits


RD_CACHE_VERSION = 'smpl_first_hit_rd_v1'
RD_RANGE_BINS = 128
RD_DOPPLER_BINS = SLOW
RD_ZERO_DOPPLER = SLOW // 2
RD_TOTAL_CELLS = RD_RANGE_BINS * RD_DOPPLER_BINS

RD_FEATURE_NAMES = (
    'direct_occupancy',
    'direct_log_rays',
    'direct_log_area_cm2',
    'direct_cos_max',
    'direct_cos_mean',
    'direct_rcs_log',
    'direct_vr_spread_mps',
    'ground_bounce_log_area_cm2',
)
RD_EXTRA_VELOCITY_FEATURE_NAMES = (
    'direct_log_area_vback_cm2',
    'direct_log_area_vfwd_cm2',
)
RD_FEATURE_NAMES_VSPLIT = RD_FEATURE_NAMES + RD_EXTRA_VELOCITY_FEATURE_NAMES
SUPPORTED_RD_FEATURE_SETS = (RD_FEATURE_NAMES, RD_FEATURE_NAMES_VSPLIT)
CELL_ANCHOR_NAMES = (
    'rel_x_m',
    'rel_y_m',
    'rel_z_m',
    'xyz_rms_spread_m',
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_raster_backend(backend: str = 'auto') -> str:
    if backend == 'auto':
        return 'native' if sys.platform.startswith('linux') else 'numpy'
    if backend not in ('numpy', 'native'):
        raise ValueError("raster_backend must be 'auto', 'numpy' or 'native'")
    return backend


def load_radar1_origins(path: Path, sequences: list[str] | tuple[str, ...] | None = None) -> dict[str, tuple[float, float, float]]:
    """Load verified per-sequence Radar 1 CSV coordinate origins from CSV or JSON."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Radar origin table does not exist: {path}')

    origins: dict[str, tuple[float, float, float]] = {}
    if path.suffix.lower() == '.json':
        raw = json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(raw, dict):
            raise ValueError(f'Expected a sequence->origin JSON mapping in {path}')
        for seq, item in raw.items():
            values = item.get('origin') if isinstance(item, dict) else item
            if (not isinstance(values, (list, tuple)) or len(values) != 3
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values)):
                raise ValueError(f'Invalid radar origin for {seq} in {path}')
            origins[str(seq)] = (float(values[0]), float(values[1]), float(values[2]))
    else:
        with path.open('r', encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            required = {'sequence', 'status', 'radar1_x_m', 'radar1_y_m', 'radar1_z_m'}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(f'{path} must contain columns {sorted(required)}')
            for row in reader:
                seq = (row.get('sequence') or '').strip()
                if not seq:
                    continue
                if row.get('status') != 'verified_csv_origin':
                    continue
                coords = tuple(float(row[k]) for k in ('radar1_x_m', 'radar1_y_m', 'radar1_z_m'))
                if not all(math.isfinite(x) for x in coords):
                    raise ValueError(f'Nonfinite radar origin for {seq} in {path}')
                origins[seq] = coords

    if sequences is not None:
        missing = [seq for seq in sequences if seq not in origins]
        if missing:
            preview = ', '.join(missing[:5])
            raise ValueError(
                f'Missing verified Radar 1 origin for {len(missing)} sequence(s) in {path}: {preview}'
            )
    return origins


def backproject_gt_rd(
    attributes: np.ndarray,
    origin: tuple[float, float, float] | np.ndarray,
    *,
    range_step: float = RANGE_STEP,
    velocity_step: float = VELOCITY_STEP,
) -> dict:
    """Backproject raw unresampled measured XYZV rows to exact 128x128 RD cells."""
    rows = np.asarray(attributes, dtype=np.float64)
    radar = np.asarray(origin, dtype=np.float64).reshape(3)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError('Expected raw radar attributes shaped [N, 4]')
    if not (np.isfinite(rows).all() and np.isfinite(radar).all()):
        raise ValueError('Radar attributes and origin must be finite')
    if not (math.isfinite(range_step) and range_step > 0 and math.isfinite(velocity_step) and velocity_step > 0):
        raise ValueError('range_step and velocity_step must be finite and positive')

    if len(rows) == 0:
        return dict(
            cells=np.empty(0, dtype=np.uint16),
            counts=np.empty(0, dtype=np.uint16),
            raw_valid_points=0,
            placeholder_zero_rows=0,
            in_bounds_points=0,
            out_of_bounds_points=0,
            max_range_bin_residual=0.0,
            max_doppler_bin_residual=0.0,
        )

    nonzero = (rows != 0.0).any(axis=1)
    placeholder_rows = int((~nonzero).sum())
    valid_rows = rows[nonzero]
    if len(valid_rows) == 0:
        return dict(
            cells=np.empty(0, dtype=np.uint16),
            counts=np.empty(0, dtype=np.uint16),
            raw_valid_points=0,
            placeholder_zero_rows=placeholder_rows,
            in_bounds_points=0,
            out_of_bounds_points=0,
            max_range_bin_residual=0.0,
            max_doppler_bin_residual=0.0,
        )

    delta = valid_rows[:, :3] - radar[None, :]
    slant_range = np.linalg.norm(delta, axis=1)
    r_exact = slant_range / range_step
    v_exact = valid_rows[:, 3] / velocity_step + RD_ZERO_DOPPLER
    r_bin = np.rint(r_exact).astype(np.int64)
    v_bin = np.rint(v_exact).astype(np.int64)

    in_bounds = (
        (r_bin >= 0) & (r_bin < RD_RANGE_BINS)
        & (v_bin >= 0) & (v_bin < RD_DOPPLER_BINS)
    )
    in_count = int(in_bounds.sum())
    out_count = int(len(valid_rows) - in_count)
    if in_count == 0:
        r_residual = 0.0
        v_residual = 0.0
        cells = np.empty(0, dtype=np.uint16)
        counts = np.empty(0, dtype=np.uint16)
    else:
        r_residual = float(np.abs(r_exact[in_bounds] - r_bin[in_bounds]).max())
        v_residual = float(np.abs(v_exact[in_bounds] - v_bin[in_bounds]).max())
        linear = (r_bin[in_bounds] * RD_DOPPLER_BINS + v_bin[in_bounds]).astype(np.uint16)
        cells, raw_counts = np.unique(linear, return_counts=True)
        counts = np.minimum(raw_counts, np.iinfo(np.uint16).max).astype(np.uint16)

    return dict(
        cells=cells,
        counts=counts,
        raw_valid_points=int(len(valid_rows)),
        placeholder_zero_rows=placeholder_rows,
        in_bounds_points=in_count,
        out_of_bounds_points=out_count,
        max_range_bin_residual=r_residual,
        max_doppler_bin_residual=v_residual,
    )


def _barycentric_weights(triangles: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Stable barycentric weights of 3D points on their hit triangles."""
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]
    offset = points - triangles[:, 0]
    uu = np.einsum('ij,ij->i', edge1, edge1)
    uv = np.einsum('ij,ij->i', edge1, edge2)
    vv = np.einsum('ij,ij->i', edge2, edge2)
    u = np.einsum('ij,ij->i', edge1, offset)
    v = np.einsum('ij,ij->i', edge2, offset)
    det = uu * vv - uv * uv
    safe = det > 1e-18
    inv_det = np.zeros_like(det)
    np.divide(1.0, det, out=inv_det, where=safe)
    w1 = np.where(safe, (vv * u - uv * v) * inv_det, 1.0 / 3.0)
    w2 = np.where(safe, (uu * v - uv * u) * inv_det, 1.0 / 3.0)
    w1 = np.clip(w1, 0.0, 1.0)
    w2 = np.clip(w2, 0.0, 1.0 - w1)
    w0 = np.maximum(0.0, 1.0 - w1 - w2)
    return np.column_stack((w0, w1, w2))


def find_temporal_neighbor(
    frame_idx: int,
    direction: int,
    *,
    posed_vertices: dict[int, np.ndarray],
    timestamps: np.ndarray,
    frame_indices: np.ndarray,
    identities: np.ndarray,
    total_frames: int,
    max_gap: float,
    min_dt: float = 0.0,
    max_steps: int = 4,
) -> tuple[float, np.ndarray] | None:
    """Find a contiguous same-identity temporal neighbor reaching at least min_dt when possible."""
    if direction not in (-1, 1):
        raise ValueError('direction must be -1 or +1')
    best: tuple[float, np.ndarray] | None = None
    cur = int(frame_idx)
    t0 = float(timestamps[cur])
    if not math.isfinite(t0):
        return None
    for _ in range(max(1, int(max_steps))):
        nxt = cur + direction
        if nxt < 0 or nxt >= total_frames:
            break
        if nxt not in posed_vertices or not math.isfinite(float(timestamps[nxt])):
            break
        if identities[nxt] != identities[frame_idx] or frame_indices[nxt] != frame_indices[cur] + direction:
            break
        step_dt = abs(float(timestamps[nxt]) - float(timestamps[cur]))
        if not (math.isfinite(step_dt) and 0.0 < step_dt <= max_gap):
            break
        total_dt = abs(float(timestamps[nxt]) - t0)
        if not (math.isfinite(total_dt) and 0.0 < total_dt <= max_gap):
            break
        best = (total_dt, posed_vertices[nxt])
        if total_dt >= min_dt:
            break
        cur = nxt
    return best


def compute_vertex_velocity(
    current_vertices: np.ndarray,
    prev_neighbor: tuple[float, np.ndarray] | None,
    next_neighbor: tuple[float, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Central or one-sided vertex velocity and intra-frame velocity spread (m/s)."""
    curr = np.asarray(current_vertices, dtype=np.float64)
    if prev_neighbor is None and next_neighbor is None:
        raise ValueError('At least one valid temporal neighbor is required for SMPL velocity')

    v_back = None
    v_fwd = None
    if prev_neighbor is not None:
        dt_prev, prev_v = prev_neighbor
        if not (math.isfinite(dt_prev) and dt_prev > 0):
            raise ValueError('dt_prev must be positive')
        v_back = (curr - np.asarray(prev_v, dtype=np.float64)) / dt_prev
    if next_neighbor is not None:
        dt_next, next_v = next_neighbor
        if not (math.isfinite(dt_next) and dt_next > 0):
            raise ValueError('dt_next must be positive')
        v_fwd = (np.asarray(next_v, dtype=np.float64) - curr) / dt_next

    if v_back is not None and v_fwd is not None:
        dt_total = prev_neighbor[0] + next_neighbor[0]
        velocity = (np.asarray(next_neighbor[1], dtype=np.float64)
                    - np.asarray(prev_neighbor[1], dtype=np.float64)) / dt_total
        spread = np.abs(v_fwd - v_back)
    elif v_fwd is not None:
        velocity = v_fwd
        spread = np.zeros_like(curr)
    else:
        velocity = v_back
        spread = np.zeros_like(curr)
    return velocity, spread


def _doppler_bins_and_mask(
    r_bin: np.ndarray,
    vr: np.ndarray,
    *,
    velocity_step: float,
    doppler_wrap_max_mps: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize radial velocities to RD Doppler bins, optionally wrapping aliased velocities."""
    v_bin = np.rint(vr / velocity_step).astype(np.int64) + RD_ZERO_DOPPLER
    in_r = (r_bin >= 0) & (r_bin < RD_RANGE_BINS)
    if doppler_wrap_max_mps is not None and doppler_wrap_max_mps > 0.0:
        in_rd = in_r & (np.abs(vr) <= doppler_wrap_max_mps)
        return r_bin[in_rd], v_bin[in_rd] % RD_DOPPLER_BINS, in_rd
    in_rd = in_r & (v_bin >= 0) & (v_bin < RD_DOPPLER_BINS)
    return r_bin[in_rd], v_bin[in_rd], in_rd


def compute_frame_rd_init(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_velocity: np.ndarray,
    vertex_velocity_spread: np.ndarray,
    th: np.ndarray,
    origin: tuple[float, float, float] | np.ndarray,
    *,
    angle_limit_deg: float = 80.0,
    angle_step_deg: float = 1.0,
    supersample: int = 4,
    ground_bounce: bool = True,
    ground_supersample: int = 1,
    floor_z: float = 0.0,
    ground_plane_normal: np.ndarray | None = None,
    range_min_m: float = 0.2,
    range_max_m: float = 8.0,
    range_step: float = RANGE_STEP,
    velocity_step: float = VELOCITY_STEP,
    antenna_cosine_exponent: float = 2.0,
    specular_power: float = 16.0,
    specular_weight: float = 0.5,
    raster_backend: str = 'auto',
    native_cache_dir: Path | None = None,
    vertex_velocity_back: np.ndarray | None = None,
    vertex_velocity_fwd: np.ndarray | None = None,
    split_velocity_channels: bool = False,
    doppler_wrap_max_mps: float | None = None,
) -> dict[str, np.ndarray]:
    """Project a full posed SMPL mesh into sparse 128x128 RD features and 3D anchors.

    Velocity uses the verified CSV sign convention: positive away from the radar
    (dr/dt > 0 -> doppler_bin > 64) and negative toward the radar.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    vertex_velocity = np.asarray(vertex_velocity, dtype=np.float64)
    vertex_velocity_spread = np.asarray(vertex_velocity_spread, dtype=np.float64)
    th = np.asarray(th, dtype=np.float64).reshape(3)
    radar = np.asarray(origin, dtype=np.float64).reshape(3)
    backend = resolve_raster_backend(raster_backend)
    use_vsplit = bool(
        split_velocity_channels or vertex_velocity_back is not None or vertex_velocity_fwd is not None
    )
    num_features = len(RD_FEATURE_NAMES_VSPLIT if use_vsplit else RD_FEATURE_NAMES)
    if doppler_wrap_max_mps is not None:
        doppler_wrap_max_mps = float(doppler_wrap_max_mps)
        if not (math.isfinite(doppler_wrap_max_mps) and doppler_wrap_max_mps >= 0.0):
            raise ValueError('doppler_wrap_max_mps must be finite and nonnegative')
        if doppler_wrap_max_mps == 0.0:
            doppler_wrap_max_mps = None

    if (vertices.ndim != 2 or vertices.shape[1] != 3
            or vertex_velocity.shape != vertices.shape
            or vertex_velocity_spread.shape != vertices.shape):
        raise ValueError('Inconsistent SMPL vertex or velocity array shapes')
    v_back_arr = None
    if vertex_velocity_back is not None:
        v_back_arr = np.asarray(vertex_velocity_back, dtype=np.float64)
        if v_back_arr.shape != vertices.shape or not np.isfinite(v_back_arr).all():
            raise ValueError('Inconsistent or nonfinite vertex_velocity_back')
    v_fwd_arr = None
    if vertex_velocity_fwd is not None:
        v_fwd_arr = np.asarray(vertex_velocity_fwd, dtype=np.float64)
        if v_fwd_arr.shape != vertices.shape or not np.isfinite(v_fwd_arr).all():
            raise ValueError('Inconsistent or nonfinite vertex_velocity_fwd')
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError('Expected non-empty triangle faces[F, 3]')
    if not all(np.isfinite(arr).all() for arr in (vertices, vertex_velocity, vertex_velocity_spread, th, radar)):
        raise ValueError('SMPL mesh, velocities, Th, and radar origin must be finite')

    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    valid_face = double_area > 1e-14
    normals = np.zeros_like(cross)
    np.divide(cross, double_area[:, None], out=normals, where=valid_face[:, None])
    centers = tri.mean(axis=1)

    # 1. Direct first-hit angular pass from verified radar origin (boresight -Z).
    pixels = _cached_angular_pixels(float(angle_limit_deg), float(angle_step_deg), int(supersample))
    front = valid_face & (np.einsum('ij,ij->i', normals, radar - centers) > 0.0)
    in_front = ((vertices - radar)[:, 2] < -1e-6)[faces]
    depth, pixel_face = angular_first_hits(
        tri, front, in_front, radar, pixels, float(angle_limit_deg),
        raster_backend=backend, native_cache_dir=native_cache_dir,
    )

    hit = (
        (pixel_face >= 0) & np.isfinite(depth)
        & (depth >= range_min_m) & (depth <= range_max_m)
    )
    direct_cells = np.empty(0, dtype=np.uint16)
    vback_cells = np.empty(0, dtype=np.uint16)
    vback_area = np.empty(0, dtype=np.float64)
    vfwd_cells = np.empty(0, dtype=np.uint16)
    vfwd_area = np.empty(0, dtype=np.float64)
    if hit.any():
        f_id = pixel_face[hit]
        r = depth[hit].astype(np.float64)
        d = pixels['directions'][hit]
        omega = pixels['solid_angle'][hit]
        cos_inc = np.einsum('ij,ij->i', normals[f_id], -d)
        keep = cos_inc >= 0.025
        if keep.any():
            f_id, r, d, omega, cos_inc = f_id[keep], r[keep], d[keep], omega[keep], cos_inc[keep]
            pos = radar[None, :] + r[:, None] * d
            area = (r * r) * omega / cos_inc
            weights = _barycentric_weights(tri[f_id], pos)
            f_verts = faces[f_id]
            vel = np.einsum('hk,hkd->hd', weights, vertex_velocity[f_verts])
            vel_sp = np.einsum('hk,hkd->hd', weights, vertex_velocity_spread[f_verts])
            vr = np.einsum('hd,hd->h', vel, d)
            vr_sp = np.abs(np.einsum('hd,hd->h', vel_sp, d))

            r_bin_all = np.rint(r / range_step).astype(np.int64)
            r_bin, v_bin, in_rd = _doppler_bins_and_mask(
                r_bin_all, vr, velocity_step=velocity_step, doppler_wrap_max_mps=doppler_wrap_max_mps,
            )
            if in_rd.any():
                r_c, d_c, area_c, cos_c, vr_sp_c, pos_c = (
                    arr[in_rd] for arr in (r, d, area, cos_inc, vr_sp, pos)
                )
                cos_bore = np.clip(-d_c[:, 2], 0.0, 1.0)
                ant_power = cos_bore ** (2.0 * antenna_cosine_exponent)
                rcs = (
                    area_c * (cos_c + specular_weight * (cos_c ** specular_power))
                    * ant_power / np.maximum(r_c, 0.2) ** 4
                )
                direct_cells = (r_bin * RD_DOPPLER_BINS + v_bin).astype(np.uint16)
                direct_area = area_c
                direct_cos = cos_c
                direct_rcs = rcs
                direct_vr_sp = vr_sp_c
                direct_rel_pos = pos_c - th[None, :]

            if v_back_arr is not None:
                vel_b = np.einsum('hk,hkd->hd', weights, v_back_arr[f_verts])
                vr_b = np.einsum('hd,hd->h', vel_b, d)
                rb_b, vb_b, in_b = _doppler_bins_and_mask(
                    r_bin_all, vr_b, velocity_step=velocity_step, doppler_wrap_max_mps=doppler_wrap_max_mps,
                )
                if in_b.any():
                    vback_cells = (rb_b * RD_DOPPLER_BINS + vb_b).astype(np.uint16)
                    vback_area = area[in_b]

            if v_fwd_arr is not None:
                vel_f = np.einsum('hk,hkd->hd', weights, v_fwd_arr[f_verts])
                vr_f = np.einsum('hd,hd->h', vel_f, d)
                rb_f, vb_f, in_f = _doppler_bins_and_mask(
                    r_bin_all, vr_f, velocity_step=velocity_step, doppler_wrap_max_mps=doppler_wrap_max_mps,
                )
                if in_f.any():
                    vfwd_cells = (rb_f * RD_DOPPLER_BINS + vb_f).astype(np.uint16)
                    vfwd_area = area[in_f]

    # 2. Optional 1-bounce reflection. The mounted radar's local axes need not be level.
    ground_cells = np.empty(0, dtype=np.uint16)
    ground_normal = None
    if ground_plane_normal is not None:
        ground_normal = np.asarray(ground_plane_normal, dtype=np.float64).reshape(3)
        norm = np.linalg.norm(ground_normal)
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError('Ground plane normal must be finite and nonzero')
        ground_normal = ground_normal / norm
    height = radar[2] - floor_z if ground_normal is None else radar @ ground_normal - floor_z
    if ground_bounce and height > 0.05:
        if ground_normal is None:
            image = np.array([radar[0], radar[1], 2.0 * floor_z - radar[2]], dtype=np.float64)
            verts_m = vertices.copy()
            verts_m[:, 2] = 2.0 * floor_z - vertices[:, 2]
        else:
            image = radar - 2. * height * ground_normal
            verts_m = vertices - 2. * (vertices @ ground_normal - floor_z)[:, None] * ground_normal
        front_g = valid_face & (np.einsum('ij,ij->i', normals, image - centers) > 0.0)
        image_m = np.array([radar[0], radar[1], radar[2]], dtype=np.float64)
        in_front_g = ((verts_m - image_m)[:, 2] < -1e-6)[faces]
        g_pixels = _cached_angular_pixels(
            float(angle_limit_deg), float(angle_step_deg), int(ground_supersample)
        )
        g_depth, g_face = angular_first_hits(
            verts_m[faces], front_g, in_front_g, image_m, g_pixels, float(angle_limit_deg),
            raster_backend=backend, native_cache_dir=native_cache_dir,
        )
        g_hit = (g_face >= 0) & np.isfinite(g_depth) & (g_depth >= range_min_m) & (g_depth <= 2.0 * range_max_m)
        if g_hit.any():
            gf_id = g_face[g_hit]
            r_img = g_depth[g_hit].astype(np.float64)
            directions = g_pixels['directions'][g_hit]
            if ground_normal is None:
                d_img = directions * np.array([1.0, 1.0, -1.0])
            else:
                d_img = directions - 2. * (directions @ ground_normal)[:, None] * ground_normal
            g_omega = g_pixels['solid_angle'][g_hit]
            pos_g = image[None, :] + r_img[:, None] * d_img
            cos_inc_g = np.einsum('ij,ij->i', normals[gf_id], -d_img)
            pos_height = pos_g[:, 2] if ground_normal is None else pos_g @ ground_normal
            keep_g = (pos_height > floor_z + 1e-3) & (cos_inc_g >= 0.025)
            if keep_g.any():
                gf_id, r_img, d_img, g_omega, pos_g, cos_inc_g = (
                    arr[keep_g] for arr in (gf_id, r_img, d_img, g_omega, pos_g, cos_inc_g)
                )
                vec_dir = pos_g - radar[None, :]
                r_dir = np.linalg.norm(vec_dir, axis=1)
                d_dir = vec_dir / np.maximum(r_dir[:, None], 1e-9)
                r_eff = 0.5 * (r_dir + r_img)
                in_range_g = (r_eff >= range_min_m) & (r_eff <= range_max_m)
                if in_range_g.any():
                    gf_id, r_img, d_img, d_dir, g_omega, pos_g, cos_inc_g, r_eff = (
                        arr[in_range_g]
                        for arr in (gf_id, r_img, d_img, d_dir, g_omega, pos_g, cos_inc_g, r_eff)
                    )
                    weights_g = _barycentric_weights(tri[gf_id], pos_g)
                    vel_g = np.einsum('hk,hkd->hd', weights_g, vertex_velocity[faces[gf_id]])
                    vr_eff = 0.5 * np.einsum('hd,hd->h', d_dir + d_img, vel_g)
                    r_bin_g_all = np.rint(r_eff / range_step).astype(np.int64)
                    r_bin_g, v_bin_g, in_rd_g = _doppler_bins_and_mask(
                        r_bin_g_all, vr_eff, velocity_step=velocity_step,
                        doppler_wrap_max_mps=doppler_wrap_max_mps,
                    )
                    if in_rd_g.any():
                        ground_cells = (r_bin_g * RD_DOPPLER_BINS + v_bin_g).astype(np.uint16)
                        ground_area = (r_img[in_rd_g] ** 2) * g_omega[in_rd_g] / cos_inc_g[in_rd_g]

    cell_parts = [c for c in (direct_cells, ground_cells, vback_cells, vfwd_cells) if len(c)]
    if not cell_parts:
        return dict(
            cells=np.empty(0, dtype=np.uint16),
            features=np.empty((0, num_features), dtype=np.float16),
            anchors=np.empty((0, len(CELL_ANCHOR_NAMES)), dtype=np.float16),
            direct_ray_counts=np.empty(0, dtype=np.uint32),
        )

    all_cells = np.unique(np.concatenate(cell_parts))
    m = len(all_cells)
    features = np.zeros((m, num_features), dtype=np.float64)
    anchors = np.zeros((m, len(CELL_ANCHOR_NAMES)), dtype=np.float64)
    ray_counts = np.zeros(m, dtype=np.uint32)

    if len(direct_cells):
        idx = np.searchsorted(all_cells, direct_cells)
        ray_counts = np.bincount(idx, minlength=m).astype(np.uint32)
        area_sum = np.bincount(idx, weights=direct_area, minlength=m)
        cos_weighted = np.bincount(idx, weights=direct_area * direct_cos, minlength=m)
        rcs_sum = np.bincount(idx, weights=direct_rcs, minlength=m)
        sp_weighted = np.bincount(idx, weights=direct_area * direct_vr_sp, minlength=m)
        cos_max = np.zeros(m, dtype=np.float64)
        np.maximum.at(cos_max, idx, direct_cos)

        has_direct = ray_counts > 0
        features[has_direct, 0] = 1.0
        features[:, 1] = np.log1p(ray_counts)
        features[:, 2] = np.log1p(area_sum * 1e4)
        features[:, 3] = np.clip(cos_max, 0.0, 1.0)
        features[:, 4] = np.clip(
            np.divide(cos_weighted, area_sum, out=np.zeros(m), where=area_sum > 0),
            0.0, 1.0,
        )
        features[:, 5] = np.log1p(rcs_sum * 1e6)
        features[:, 6] = np.clip(
            np.divide(sp_weighted, area_sum, out=np.zeros(m), where=area_sum > 0),
            0.0, 10.0,
        )

        pos_sum = np.column_stack([
            np.bincount(idx, weights=direct_area * direct_rel_pos[:, axis], minlength=m)
            for axis in range(3)
        ])
        pos_sq_sum = np.bincount(
            idx,
            weights=direct_area * np.einsum('hd,hd->h', direct_rel_pos, direct_rel_pos),
            minlength=m,
        )
        mean_pos = np.divide(pos_sum, area_sum[:, None], out=np.zeros_like(pos_sum), where=area_sum[:, None] > 0)
        mean_sq = np.divide(pos_sq_sum, area_sum, out=np.zeros(m), where=area_sum > 0)
        variance = np.maximum(mean_sq - np.einsum('md,md->m', mean_pos, mean_pos), 0.0)
        anchors[:, :3] = np.clip(mean_pos, -20.0, 20.0)
        anchors[:, 3] = np.clip(np.sqrt(variance), 0.0, 10.0)

    if len(ground_cells):
        g_idx = np.searchsorted(all_cells, ground_cells)
        g_area_sum = np.bincount(g_idx, weights=ground_area, minlength=m)
        features[:, 7] = np.log1p(g_area_sum * 1e4)

    if use_vsplit:
        if len(vback_cells):
            b_idx = np.searchsorted(all_cells, vback_cells)
            b_area_sum = np.bincount(b_idx, weights=vback_area, minlength=m)
            features[:, 8] = np.log1p(b_area_sum * 1e4)
        if len(vfwd_cells):
            f_idx = np.searchsorted(all_cells, vfwd_cells)
            f_area_sum = np.bincount(f_idx, weights=vfwd_area, minlength=m)
            features[:, 9] = np.log1p(f_area_sum * 1e4)

    features_f16 = np.clip(features, -32000.0, 32000.0).astype(np.float16)
    anchors_f16 = np.clip(anchors, -32000.0, 32000.0).astype(np.float16)
    return dict(cells=all_cells, features=features_f16, anchors=anchors_f16, direct_ray_counts=ray_counts)


def scatter_rd_init(
    cells: np.ndarray,
    features: np.ndarray,
    *,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Scatter sparse [M] uint16 cells and [M, C] features into [C, 128, 128] float32."""
    feat_arr = np.asarray(features, dtype=np.float32)
    if out is None:
        channels = int(feat_arr.shape[1]) if (feat_arr.ndim == 2 and feat_arr.shape[1] > 0) else len(RD_FEATURE_NAMES)
        grid = np.zeros((channels, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
    else:
        grid = out
        channels = int(grid.shape[0])
        grid.fill(0.0)
    if len(cells):
        if feat_arr.ndim != 2 or feat_arr.shape[1] != channels:
            raise ValueError(f'Expected features shaped [M, {channels}], got {feat_arr.shape}')
        flat = grid.reshape(channels, RD_TOTAL_CELLS)
        flat[:, np.asarray(cells, dtype=np.int64)] = feat_arr.T
    return grid


def scatter_gt_rd(
    cells: np.ndarray,
    counts: np.ndarray | None = None,
    *,
    binary: bool = True,
) -> np.ndarray:
    """Scatter sparse [M] uint16 GT RD cells into [128, 128] float32 mask or counts."""
    grid = np.zeros((RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
    if len(cells):
        flat = grid.reshape(RD_TOTAL_CELLS)
        idx = np.asarray(cells, dtype=np.int64)
        if binary or counts is None:
            flat[idx] = 1.0
        else:
            flat[idx] = np.asarray(counts, dtype=np.float32)
    return grid


def verify_rd_grid(index: dict) -> None:
    """Reject an RD cache whose recorded grid differs from the grid this process uses."""
    grid = index.get('grid')
    if grid is None:
        return
    expected = dict(range_bins=RD_RANGE_BINS, doppler_bins=RD_DOPPLER_BINS,
                    zero_doppler_bin=RD_ZERO_DOPPLER, range_step_m=RANGE_STEP,
                    velocity_step_mps=VELOCITY_STEP)
    mismatched = {name: (grid.get(name), value) for name, value in expected.items()
                  if not math.isclose(float(grid.get(name, math.nan)), float(value), rel_tol=1e-9)}
    if mismatched:
        raise ValueError(f'RD cache grid differs from the active RD grid: {mismatched}. '
                         'Rebuild the RD cache or unset MESH_GEN_VELOCITY_STEP')


class PairedRDClips(Dataset):
    """Join RadarClipDataset clips with a verified sparse SMPL/GT RD cache."""

    def __init__(
        self,
        clips,
        rd_root: Path,
        *,
        preload: bool = True,
        memory_sequences: int = 16,
        allow_partial: bool = False,
        include_anchors: bool = False,
        include_velocity_reference: bool = False,
        include_rd_gt: bool = True,
    ):
        self.clips = clips
        self.rd_root = Path(rd_root)
        self.include_anchors = bool(include_anchors)
        self.include_velocity_reference = include_velocity_reference
        self.include_rd_gt = bool(include_rd_gt)
        self.memory_sequences = max(1, int(memory_sequences))
        self._fully_preloaded = False
        self.loaded: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()

        index_path = self.rd_root / 'index.json'
        if not index_path.is_file():
            raise FileNotFoundError(f'Missing RD cache index: {index_path}')
        self.rd_index = json.loads(index_path.read_text(encoding='utf-8'))
        if self.rd_index.get('version') != RD_CACHE_VERSION:
            raise ValueError(f'Unsupported RD cache version: {self.rd_index.get("version")!r}')
        feature_names = tuple(self.rd_index.get('rd_feature_names', ()))
        if feature_names not in SUPPORTED_RD_FEATURE_SETS:
            raise ValueError(f'Unsupported RD cache feature channel names: {feature_names!r}')
        self.rd_feature_names = feature_names
        self.in_rd_channels = len(feature_names)
        verify_rd_grid(self.rd_index)
        if self.rd_index.get('partial') and not allow_partial:
            raise ValueError('Complete RD cache required unless allow_partial=True')

        self.identities: dict[str, str] = {}
        eligible = np.zeros(len(clips), dtype=bool)

        for seq_id, name in enumerate(clips.base.names):
            record = self.rd_index['sequences'].get(name)
            if record is None:
                if allow_partial:
                    continue
                raise ValueError(f'Sequence {name} missing from RD cache {self.rd_root}')
            npz_path = self.rd_root / record['file']
            if not npz_path.is_file():
                raise FileNotFoundError(f'Missing RD sequence file: {npz_path}')
            digest = file_sha256(npz_path)
            if digest != record.get('sha256'):
                raise ValueError(f'RD cache file changed after preparation: {npz_path}')
            self.identities[name] = digest

            with np.load(npz_path, allow_pickle=False) as rd_z:
                rd_frames = rd_z['frame_indices']
                rd_times = rd_z['timestamps']
                init_valid = rd_z['init_valid']
                gt_valid = rd_z['gt_valid']

            meta = clips.index['sequences'][name]
            with np.load(clips.root / meta['file'], allow_pickle=False) as base_z:
                base_frames = base_z['frame_indices']
                base_times = base_z['timestamps']
                centers = base_z['centers']

            if (not np.array_equal(rd_frames, base_frames)
                    or not np.array_equal(rd_times, base_times, equal_nan=True)):
                raise ValueError(f'RD cache frame/timestamp alignment mismatch for {name}')

            covered = (init_valid & gt_valid)[centers]
            lo = clips.cumulative[seq_id - 1] if seq_id else 0
            hi = clips.cumulative[seq_id]
            base_offset = clips.base.cumulative[seq_id - 1] if seq_id else 0
            starts = np.asarray(clips.starts[lo:hi], dtype=np.int64) - base_offset
            prefix = np.r_[0, np.cumsum(covered)]
            eligible[lo:hi] = (prefix[starts + clips.frames] - prefix[starts]) == clips.frames

        if not allow_partial and not eligible.all():
            bad = int(np.flatnonzero(~eligible)[0])
            raise ValueError(f'Missing valid RD_init/GT_RD frames for clip in {clips.sequence_names[bad]}')
        self.indices = np.flatnonzero(eligible)
        self.sequence_names = [clips.sequence_names[int(i)] for i in self.indices]
        if len(self.indices) == 0:
            raise ValueError('No paired RD clips available for this split')

        self.preloaded_bytes = int(getattr(clips, 'preloaded_bytes', 0))
        if preload:
            self.memory_sequences = max(1, len(self.identities))
            for name in self.identities:
                seq_data = self._load_rd(name)
                self.preloaded_bytes += sum(arr.nbytes for arr in seq_data.values())
            self._fully_preloaded = True

    def _load_rd(self, name: str) -> dict[str, np.ndarray]:
        if name not in self.loaded:
            npz_path = self.rd_root / self.rd_index['sequences'][name]['file']
            with np.load(npz_path, allow_pickle=False) as z:
                keys = (
                    'frame_indices', 'centers', 'init_valid', 'gt_valid', 'radar_origin_m',
                    'init_offsets', 'init_cells', 'init_features',
                    'gt_offsets', 'gt_cells', 'gt_counts', 'raw_valid_points',
                )
                if self.include_anchors:
                    keys = (*keys, 'init_anchors')
                self.loaded[name] = {k: z[k] for k in keys}
            while len(self.loaded) > self.memory_sequences:
                self.loaded.popitem(last=False)
        if not self._fully_preloaded:
            self.loaded.move_to_end(name)
        return self.loaded[name]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict:
        import bisect

        clip_idx = int(self.indices[index])
        clip = self.clips[clip_idx]
        seq = clip['sequence']
        rd = self._load_rd(seq)

        start = self.clips.starts[clip_idx]
        seq_id = bisect.bisect_right(self.clips.base.cumulative, start)
        local = start - (self.clips.base.cumulative[seq_id - 1] if seq_id else 0)
        positions = rd['centers'][local:local + self.clips.frames]
        frame_ids = clip['frame_index'].numpy()
        if len(positions) != len(frame_ids) or not np.array_equal(rd['frame_indices'][positions], frame_ids):
            raise ValueError(f'Could not align clip frame_index to RD sequence {seq}')

        f_count = len(positions)
        rd_init = np.zeros((f_count, self.in_rd_channels, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)

        init_offsets = rd['init_offsets']
        init_cells = rd['init_cells']
        init_features = rd['init_features']

        for k, pos in enumerate(positions):
            i0, i1 = int(init_offsets[pos]), int(init_offsets[pos + 1])
            scatter_rd_init(init_cells[i0:i1], init_features[i0:i1], out=rd_init[k])

        clip['rd_init'] = torch.from_numpy(rd_init)
        if self.include_rd_gt:
            rd_gt = np.zeros((f_count, RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
            gt_cell_counts = np.zeros(f_count, dtype=np.int64)
            raw_point_counts = np.zeros(f_count, dtype=np.int64)
            gt_offsets = rd['gt_offsets']
            gt_cells = rd['gt_cells']
            for k, pos in enumerate(positions):
                g0, g1 = int(gt_offsets[pos]), int(gt_offsets[pos + 1])
                cells_k = gt_cells[g0:g1]
                if len(cells_k):
                    rd_gt[k].reshape(RD_TOTAL_CELLS)[cells_k.astype(np.int64)] = 1.0
                gt_cell_counts[k] = len(cells_k)
                raw_point_counts[k] = int(rd['raw_valid_points'][pos])
            clip['rd_gt'] = torch.from_numpy(rd_gt)
            clip['rd_gt_cell_count'] = torch.from_numpy(gt_cell_counts)
            clip['rd_raw_point_count'] = torch.from_numpy(raw_point_counts)
        clip['radar_origin'] = torch.from_numpy(rd['radar_origin_m'].astype(np.float32).copy())

        if self.include_velocity_reference:
            base = self.clips.base._load(seq)
            frames = base['centers'][local:local + f_count]
            attributes, offsets = base['attributes'], base['offsets']
            if attributes.shape[1] != 4:
                raise ValueError(f'RD velocity evaluation requires raw XYZV for {seq}')
            clip['raw_velocity'] = [torch.from_numpy(attributes[offsets[i]:offsets[i + 1], 3].copy())
                                    for i in frames]
            surface_valid = base.get('surface_velocity_valid')
            clip['surface_velocity_valid'] = (torch.from_numpy(surface_valid[frames].astype(bool))
                                              if surface_valid is not None else torch.zeros(f_count, dtype=torch.bool))

        if self.include_anchors:
            anchors_list = []
            cells_list = []
            for pos in positions:
                i0, i1 = int(init_offsets[pos]), int(init_offsets[pos + 1])
                cells_list.append(torch.from_numpy(init_cells[i0:i1].astype(np.int64).copy()))
                anchors_list.append(torch.from_numpy(rd['init_anchors'][i0:i1].astype(np.float32).copy()))
            clip['rd_init_cells'] = cells_list
            clip['rd_init_anchors'] = anchors_list
        return clip


def collate_rd_clips(items: list[dict]) -> dict:
    """Collate PairedRDClips items while preserving optional variable-length cell anchors."""
    if not items:
        raise ValueError('empty RD clip batch')
    list_keys = ('rd_init_cells', 'rd_init_anchors')
    saved_lists = {k: [item[k] for item in items] for k in list_keys if k in items[0]}
    stripped = [{k: v for k, v in item.items() if k not in saved_lists} for item in items]
    batch = collate_clips(stripped)
    batch.update(saved_lists)
    return batch
