"""RD-plane attribution of fast off-body radar returns against same-frame near-body echoes.

Distinguishes off-body high-speed returns that share an RD neighborhood / connected component
with same-frame near-body fast echoes (consistent with angular sidelobes or angle-estimation
spread, split into same-side vs opposite-side lateral halves) from broadband same-range
Doppler leakage and genuinely RD-isolated off-body echoes (consistent with misposed SMPL arms
or unmodeled props).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .fmcw import RANGE_STEP, VELOCITY_STEP
from .offbody_speed import LINK_M, MIN_CLUSTER_POINTS, _cluster_members
from .rd_angle_parts import PART_NAMES
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, backproject_gt_rd
from .rd_region_speed import (histogram_edges, histogram_index, part_labels, point_rd_bins,
                              quantile_from_counts, radial_unit)
from .rd_speed_metrics import ratio
from .repair_jumpjack import ARMS, segment_distances


OFFBODY_RD_PROTOCOL = 'rd_offbody_rd_attribution_v1'
DEFAULT_FAST_MPS = 2.0
DEFAULT_OFFBODY_M = 0.30
DEFAULT_NEAR_M = 0.15
DEFAULT_LOOSE_NEAR_M = 0.25
DEFAULT_NEAR_ARM_M = 0.15
DEFAULT_LATERAL_MIN_M = 0.10
DEFAULT_BROADBAND_MIN_VBINS = 10
DEFAULT_CLOSER_MARGIN_M = 0.12

RD_TOLERANCES = (
    ('r0_v0', 0, 0),
    ('r1_v1', 1, 1),
    ('r1_v2', 1, 2),
    ('r2_v2', 2, 2),
    ('r1_v5', 1, 5),
    ('r1_vany', 1, None),
)
OPP_SIGN_TOLERANCES = tuple(item for item in RD_TOLERANCES if item[0] != 'r0_v0')
REFERENCE_NAMES = (
    'near15_fast_same_sign',
    'near25_fast_same_sign',
    'near_arm_fast_same_sign',
)
SUBSET_NAMES = ('all_far', 'clustered_far', 'isolated_far')
TAXONOMY_CATEGORIES = (
    'rd_coincident_same_side',
    'rd_coincident_opposite_side',
    'rd_connected_broader',
    'same_range_broadband_or_slow_anchor',
    'rd_isolated_offbody',
)

DIST_HIST_STEP_M = 0.01
DIST_HIST_MAX_M = 1.50
RANGE_HIST_STEP_M = 0.05
RANGE_HIST_MAX_M = 6.00
DR_HIST_STEP_M = 0.01
DR_HIST_MAX_M = 1.50
RATIO_HIST_STEP = 0.02
RATIO_HIST_MAX = 1.00
ANGLE_HIST_STEP_DEG = 1.0
ANGLE_HIST_MAX_DEG = 90.0
VBINS_HIST_MAX = RD_DOPPLER_BINS

_MATCH_BLOCK = 256
_LEFT_SHOULDER = 16
_RIGHT_SHOULDER = 17
_SLOW_ANCHOR_MPS = 1.0

CAVEATS = (
    'Taxonomy categories are geometric and RD-plane signatures, not hard physical proof: '
    'same-side RD coincidence is consistent with DBF angular sidelobes or local angle spread, '
    'while RD-isolated off-body echoes are consistent with misposed SMPL arms or unmodeled props.',
    'Opposite-side RD coincidence flags symmetric-limb aliasing (e.g. one fitted arm matching the '
    'other misposed arm at the same slant range and radial speed) using the SMPL shoulder axis.',
    'Measured radar CSV rows are typically one point per detected RD cell, so exact r0_v0 '
    'coincidence between far and near points is expected to be near zero; r1_v1 / r1_v2 / r2_v2 '
    'and 8-connected RD components capture adjacent-bin sidelobes and spread.',
    'Histogram quantiles are interpolated inside fixed bins; values beyond the last edge are '
    'reported at that edge.',
)


def _arm_range_intervals(joints, origin):
    """Exact [r_min, r_max] slant-range interval for each of the six SMPL arm segments."""
    joints = np.asarray(joints, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64).reshape(3)
    arm_joints = joints[np.asarray(ARMS)]  # [2, 4, 3]
    starts = arm_joints[:, :-1, :].reshape(-1, 3)  # [6, 3]
    ends = arm_joints[:, 1:, :].reshape(-1, 3)     # [6, 3]
    # Segment distance from origin gives the exact minimum slant range along each bone.
    r_min = segment_distances(origin[None, :], starts[None, :, :], ends[None, :, :]).reshape(-1)
    r_start = np.linalg.norm(starts - origin[None, :], axis=1)
    r_end = np.linalg.norm(ends - origin[None, :], axis=1)
    r_max = np.maximum(r_start, r_end)
    return r_min, r_max


def _distance_to_intervals(values, lows, highs):
    """Minimum distance from each scalar value to the union of closed intervals [low, high]."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return np.empty(0, dtype=np.float64)
    below = np.maximum(lows[None, :] - values[:, None], 0.0)
    above = np.maximum(values[:, None] - highs[None, :], 0.0)
    return np.maximum(below, above).min(axis=1)


def _rd_connected_components(r_bin, v_bin, sign, is_fast, is_near15, is_near25, is_far):
    """8-connected RD components separately for positive and negative fast returns."""
    n = len(r_bin)
    has_near15 = np.zeros(n, dtype=bool)
    has_near25 = np.zeros(n, dtype=bool)
    near15_share = np.zeros(n, dtype=np.float64)
    v_span = np.zeros(n, dtype=np.int64)
    for target_sign in (-1, 1):
        idx = np.flatnonzero(is_fast & (sign == target_sign))
        if not len(idx):
            continue
        if len(idx) == 1:
            labels = np.zeros(1, dtype=np.int64)
            n_comp = 1
        else:
            coords = np.column_stack((r_bin[idx], v_bin[idx])).astype(np.float64)
            pairs = cKDTree(coords).query_pairs(1.0, p=np.inf, output_type='ndarray')
            if len(pairs):
                graph = coo_matrix(
                    (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                    shape=(len(idx), len(idx)),
                )
                n_comp, labels = connected_components(graph, directed=False)
            else:
                labels = np.arange(len(idx), dtype=np.int64)
                n_comp = len(idx)
        comp_size = np.bincount(labels, minlength=n_comp)
        comp_n15 = np.bincount(labels, weights=is_near15[idx].astype(np.int64), minlength=n_comp)
        comp_n25 = np.bincount(labels, weights=is_near25[idx].astype(np.int64), minlength=n_comp)
        comp_vmin = np.full(n_comp, RD_DOPPLER_BINS, dtype=np.int64)
        comp_vmax = np.full(n_comp, -1, dtype=np.int64)
        np.minimum.at(comp_vmin, labels, v_bin[idx])
        np.maximum.at(comp_vmax, labels, v_bin[idx])
        span = comp_vmax - comp_vmin + 1
        has_near15[idx] = comp_n15[labels] > 0
        has_near25[idx] = comp_n25[labels] > 0
        near15_share[idx] = comp_n15[labels] / np.maximum(comp_size[labels], 1)
        v_span[idx] = span[labels]
    return (has_near15[is_far], has_near25[is_far], near15_share[is_far], v_span[is_far])


def _match_rd_reference(far_r, far_v, far_sign, far_xyz, ref_r, ref_v, ref_sign, ref_xyz,
                        tolerances, *, sign_mode='same', pick_best_tol=None):
    """Evaluate RD tolerance hits against a reference point set and optionally pick best match.

    sign_mode: 'same', 'opposite', or 'any'.
    pick_best_tol: optional (dr_max, dv_max) tuple; when provided, also returns best index in ref
        (or -1) minimizing (max(dr, dv), dr + dv, d3d_m).
    """
    m = len(far_r)
    hits = {name: np.zeros(m, dtype=bool) for name, _, _ in tolerances}
    best_idx = np.full(m, -1, dtype=np.int64) if pick_best_tol is not None else None
    best_d3d = np.full(m, np.nan, dtype=np.float64) if pick_best_tol is not None else None
    if m == 0 or len(ref_r) == 0:
        return (hits, best_idx, best_d3d) if pick_best_tol is not None else hits

    for start in range(0, m, _MATCH_BLOCK):
        end = min(m, start + _MATCH_BLOCK)
        dr = np.abs(far_r[start:end, None] - ref_r[None, :])
        dv = np.abs(far_v[start:end, None] - ref_v[None, :])
        if sign_mode == 'same':
            sign_ok = far_sign[start:end, None] == ref_sign[None, :]
        elif sign_mode == 'opposite':
            sign_ok = (far_sign[start:end, None] * ref_sign[None, :]) < 0
        elif sign_mode == 'any':
            sign_ok = np.ones_like(dr, dtype=bool)
        else:
            raise ValueError(f'Unsupported sign_mode: {sign_mode!r}')

        for name, dr_max, dv_max in tolerances:
            ok = sign_ok & (dr <= dr_max)
            if dv_max is not None:
                ok = ok & (dv <= dv_max)
            hits[name][start:end] = ok.any(axis=1)

        if pick_best_tol is not None:
            b_dr, b_dv = pick_best_tol
            ok = sign_ok & (dr <= b_dr) & (dv <= b_dv)
            if ok.any():
                diff = far_xyz[start:end, None, :] - ref_xyz[None, :, :]
                d3d = np.linalg.norm(diff, axis=-1)
                cheb = np.maximum(dr, dv).astype(np.float64)
                l1 = (dr + dv).astype(np.float64)
                score = np.where(ok, cheb * 1e6 + l1 * 1e3 + np.minimum(d3d, 999.0), np.inf)
                chosen = np.argmin(score, axis=1)
                valid = ok[np.arange(end - start), chosen]
                idx_slice = best_idx[start:end]
                d3d_slice = best_d3d[start:end]
                idx_slice[valid] = chosen[valid]
                d3d_slice[valid] = d3d[np.arange(end - start)[valid], chosen[valid]]

    return (hits, best_idx, best_d3d) if pick_best_tol is not None else hits


def analyze_frame_offbody_rd(
    rows,
    vertices,
    joints,
    origin,
    *,
    fast_mps: float = DEFAULT_FAST_MPS,
    offbody_m: float = DEFAULT_OFFBODY_M,
    near_m: float = DEFAULT_NEAR_M,
    loose_near_m: float = DEFAULT_LOOSE_NEAR_M,
    near_arm_m: float = DEFAULT_NEAR_ARM_M,
    cluster_link_m: float = LINK_M,
    cluster_min_points: int = MIN_CLUSTER_POINTS,
    lateral_min_m: float = DEFAULT_LATERAL_MIN_M,
    broadband_min_vbins: int = DEFAULT_BROADBAND_MIN_VBINS,
    closer_margin_m: float = DEFAULT_CLOSER_MARGIN_M,
) -> dict:
    """Compute per-point RD-plane attribution features for all fast off-body points in one frame."""
    rows = np.asarray(rows, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    joints = np.asarray(joints, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64).reshape(3)

    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ValueError('Expected measured rows shaped [N, 4]')
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
        raise ValueError('Expected non-empty SMPL vertices shaped [V, 3]')
    if joints.ndim != 2 or joints.shape[1] != 3 or len(joints) < 24:
        raise ValueError('Expected SMPL joints shaped [>=24, 3]')

    gt = backproject_gt_rd(rows, origin)
    nonzero = (rows != 0.0).any(axis=1)
    valid_rows = rows[nonzero]
    r_bin_all, v_bin_all, in_grid = point_rd_bins(valid_rows[:, :3], valid_rows[:, 3], origin)
    in_rows = valid_rows[in_grid]
    r_bin = r_bin_all[in_grid]
    v_bin = v_bin_all[in_grid]
    gt_counts = gt['counts'].astype(np.int64)
    max_cell_mult = int(gt_counts.max()) if len(gt_counts) else 0
    multi_cell_count = int((gt_counts > 1).sum())
    occupied_cells = int(len(gt_counts))

    base_summary = dict(
        raw_valid_points=gt['raw_valid_points'],
        placeholder_rows=gt['placeholder_zero_rows'],
        out_of_bounds_points=gt['out_of_bounds_points'],
        in_grid_points=int(len(in_rows)),
        occupied_rd_cells=occupied_cells,
        multi_point_rd_cells=multi_cell_count,
        max_points_per_rd_cell=max_cell_mult,
        fast_points=0,
        near15_fast_points=0,
        mid_fast_points=0,
        far_fast_points=0,
        clustered_far_points=0,
        isolated_far_points=0,
        far=None,
    )
    if not len(in_rows):
        return base_summary

    xyz = in_rows[:, :3]
    vel = in_rows[:, 3]
    is_fast = np.abs(vel) >= fast_mps
    fast_count = int(is_fast.sum())
    base_summary['fast_points'] = fast_count
    if fast_count == 0:
        return base_summary

    tree = cKDTree(vertices)
    d_mesh, v_idx = tree.query(xyz)
    is_near15 = d_mesh <= near_m
    is_near25 = d_mesh <= loose_near_m
    is_far = is_fast & (d_mesh > offbody_m)

    base_summary['near15_fast_points'] = int((is_fast & is_near15).sum())
    base_summary['mid_fast_points'] = int((is_fast & (d_mesh > near_m) & (d_mesh <= offbody_m)).sum())
    far_count = int(is_far.sum())
    base_summary['far_fast_points'] = far_count
    if far_count == 0:
        return base_summary

    # Spatial clustering of fast off-body points (matching offbody_speed_v1 definition).
    if cluster_link_m == LINK_M and cluster_min_points == MIN_CLUSTER_POINTS:
        cluster_mask_all, _ = _cluster_members(xyz, is_far)
    else:
        far_indices = np.flatnonzero(is_far)
        cluster_mask_all = np.zeros(len(xyz), dtype=bool)
        if len(far_indices) >= cluster_min_points:
            pairs = cKDTree(xyz[far_indices]).query_pairs(cluster_link_m, output_type='ndarray')
            if len(pairs):
                graph = coo_matrix(
                    (np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                    shape=(len(far_indices), len(far_indices)),
                )
                _, labels = connected_components(graph, directed=False)
                sizes = np.bincount(labels)
                cluster_mask_all[far_indices] = sizes[labels] >= cluster_min_points
    is_clustered_far = cluster_mask_all[is_far]
    base_summary['clustered_far_points'] = int(is_clustered_far.sum())
    base_summary['isolated_far_points'] = int(far_count - base_summary['clustered_far_points'])

    # Near-arm fast reference (d_mesh <= near_m and arm bone segment distance <= near_arm_m).
    near15_fast_mask = is_fast & is_near15
    near25_fast_mask = is_fast & is_near25
    near_arm_fast_mask = np.zeros(len(xyz), dtype=bool)
    if near15_fast_mask.any():
        arm_joints = joints[np.asarray(ARMS)]
        arm_dist = segment_distances(xyz[near15_fast_mask], arm_joints[:, :-1], arm_joints[:, 1:])
        near_arm_fast_mask[near15_fast_mask] = arm_dist.min(axis=(1, 2)) <= near_arm_m

    directions, slant = radial_unit(xyz, origin)
    sign = np.where(vel > 0.0, 1, np.where(vel < 0.0, -1, 0)).astype(np.int8)

    far_r = r_bin[is_far]
    far_v = v_bin[is_far]
    far_sign = sign[is_far]
    far_xyz = xyz[is_far]
    far_dir = directions[is_far]
    far_slant = slant[is_far]
    far_d_mesh = d_mesh[is_far]
    far_v_idx = v_idx[is_far]

    # 1. RD neighborhood coincidence against near-body reference populations.
    n15_idx = np.flatnonzero(near15_fast_mask)
    n25_idx = np.flatnonzero(near25_fast_mask)
    narm_idx = np.flatnonzero(near_arm_fast_mask)

    hits_n15, best_n15_local, best_n15_d3d = _match_rd_reference(
        far_r, far_v, far_sign, far_xyz,
        r_bin[n15_idx], v_bin[n15_idx], sign[n15_idx], xyz[n15_idx],
        RD_TOLERANCES, sign_mode='same', pick_best_tol=(2, 2),
    )
    hits_n25 = _match_rd_reference(
        far_r, far_v, far_sign, far_xyz,
        r_bin[n25_idx], v_bin[n25_idx], sign[n25_idx], xyz[n25_idx],
        RD_TOLERANCES, sign_mode='same',
    )
    hits_narm = _match_rd_reference(
        far_r, far_v, far_sign, far_xyz,
        r_bin[narm_idx], v_bin[narm_idx], sign[narm_idx], xyz[narm_idx],
        RD_TOLERANCES, sign_mode='same',
    )
    hits_opp = _match_rd_reference(
        far_r, far_v, far_sign, far_xyz,
        r_bin[n15_idx], v_bin[n15_idx], sign[n15_idx], xyz[n15_idx],
        OPP_SIGN_TOLERANCES, sign_mode='opposite',
    )

    matched_r2_v2 = best_n15_local >= 0
    opposite_side = np.zeros(far_count, dtype=bool)
    match_angle_deg = np.full(far_count, np.nan, dtype=np.float64)
    match_near_part = np.full(far_count, -1, dtype=np.int64)
    if matched_r2_v2.any():
        matched_global = n15_idx[best_n15_local[matched_r2_v2]]
        cos_ang = np.einsum('ij,ij->i', far_dir[matched_r2_v2], directions[matched_global])
        match_angle_deg[matched_r2_v2] = np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))

        # Part labels for the matched near-body fast points only.
        uniq_near, inv_near = np.unique(matched_global, return_inverse=True)
        uniq_parts = part_labels(xyz[uniq_near], joints)
        match_near_part[matched_r2_v2] = uniq_parts[inv_near]

        # Lateral same-side vs opposite-side check along the SMPL shoulder axis.
        shoulder_vec = joints[_RIGHT_SHOULDER] - joints[_LEFT_SHOULDER]
        shoulder_len = float(np.linalg.norm(shoulder_vec))
        if shoulder_len > 1e-6:
            shoulder_axis = shoulder_vec / shoulder_len
            shoulder_mid = 0.5 * (joints[_LEFT_SHOULDER] + joints[_RIGHT_SHOULDER])
            lat_far = (far_xyz[matched_r2_v2] - shoulder_mid[None, :]) @ shoulder_axis
            lat_ref = (xyz[matched_global] - shoulder_mid[None, :]) @ shoulder_axis
            opposite_side[matched_r2_v2] = (
                (np.abs(lat_far) > lateral_min_m)
                & (np.abs(lat_ref) > lateral_min_m)
                & ((lat_far * lat_ref) < 0.0)
            )

    # 2. 2D 8-connected RD components for same-sign fast points.
    comp_has_n15, comp_has_n25, comp_n15_share, comp_v_span = _rd_connected_components(
        r_bin, v_bin, sign, is_fast, is_near15, is_near25, is_far
    )

    # 3. Spherical range vs tangential decomposition relative to SMPL surface and arms.
    vert_slant = np.linalg.norm(vertices - origin[None, :], axis=1)
    r_body_min = float(vert_slant.min())
    abs_dr_mesh_m = np.abs(far_slant - vert_slant[far_v_idx])
    tangential_mesh_m = np.sqrt(np.maximum(far_d_mesh * far_d_mesh - abs_dr_mesh_m * abs_dr_mesh_m, 0.0))
    tangential_ratio_mesh = np.clip(tangential_mesh_m / np.maximum(far_d_mesh, 1e-9), 0.0, 1.0)

    arm_r_lows, arm_r_highs = _arm_range_intervals(joints, origin)
    r_arm_min = float(arm_r_lows.min())
    abs_dr_arm_range_m = _distance_to_intervals(far_slant, arm_r_lows, arm_r_highs)
    closer_than_arm_min = far_slant < (r_arm_min - closer_margin_m)
    closer_than_body_min = far_slant < (r_body_min - closer_margin_m)

    # 4. Same-range (r_bin +/- 1) broadband Doppler spread and slow-anchor support.
    near15_any_row = np.zeros(RD_RANGE_BINS, dtype=bool)
    near15_slow_row = np.zeros(RD_RANGE_BINS, dtype=bool)
    if is_near15.any():
        near15_any_row[r_bin[is_near15]] = True
        slow_near = is_near15 & (np.abs(vel) < _SLOW_ANCHOR_MPS)
        if slow_near.any():
            near15_slow_row[r_bin[slow_near]] = True

    pos_fast_grid = np.zeros((RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)
    neg_fast_grid = np.zeros((RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)
    pos_fast = is_fast & (sign > 0)
    neg_fast = is_fast & (sign < 0)
    if pos_fast.any():
        pos_fast_grid[r_bin[pos_fast], v_bin[pos_fast]] = True
    if neg_fast.any():
        neg_fast_grid[r_bin[neg_fast], v_bin[neg_fast]] = True

    row_near15_any_lookup = np.zeros(RD_RANGE_BINS, dtype=bool)
    row_near15_slow_lookup = np.zeros(RD_RANGE_BINS, dtype=bool)
    row_unique_fast_vbins_lookup = np.zeros(RD_RANGE_BINS, dtype=np.int64)
    row_bipolar_lookup = np.zeros(RD_RANGE_BINS, dtype=bool)
    for r0 in np.unique(far_r):
        lo, hi = max(0, int(r0) - 1), min(RD_RANGE_BINS, int(r0) + 2)
        row_near15_any_lookup[r0] = near15_any_row[lo:hi].any()
        row_near15_slow_lookup[r0] = near15_slow_row[lo:hi].any()
        p_cols = pos_fast_grid[lo:hi].any(axis=0)
        n_cols = neg_fast_grid[lo:hi].any(axis=0)
        row_unique_fast_vbins_lookup[r0] = int((p_cols | n_cols).sum())
        row_bipolar_lookup[r0] = bool(p_cols.any() and n_cols.any())

    row_has_near15_any = row_near15_any_lookup[far_r]
    row_has_near15_slow = row_near15_slow_lookup[far_r]
    row_unique_fast_vbins = row_unique_fast_vbins_lookup[far_r]
    row_bipolar_fast = row_bipolar_lookup[far_r]

    # 5. Mutually exclusive diagnostic taxonomy.
    taxonomy = np.full(far_count, TAXONOMY_CATEGORIES.index('rd_isolated_offbody'), dtype=np.int64)
    cat_same = TAXONOMY_CATEGORIES.index('rd_coincident_same_side')
    cat_opp = TAXONOMY_CATEGORIES.index('rd_coincident_opposite_side')
    cat_conn = TAXONOMY_CATEGORIES.index('rd_connected_broader')
    cat_broad = TAXONOMY_CATEGORIES.index('same_range_broadband_or_slow_anchor')

    broadband_mask = (
        row_has_near15_any
        & ((row_unique_fast_vbins >= broadband_min_vbins) | row_bipolar_fast)
    )
    connected_mask = comp_has_n15 | hits_n15['r1_v5']
    taxonomy[broadband_mask] = cat_broad
    taxonomy[connected_mask] = cat_conn
    taxonomy[matched_r2_v2 & opposite_side] = cat_opp
    taxonomy[matched_r2_v2 & ~opposite_side] = cat_same

    base_summary['far'] = dict(
        is_clustered=is_clustered_far,
        taxonomy=taxonomy,
        hits_near15=hits_n15,
        hits_near25=hits_n25,
        hits_near_arm=hits_narm,
        hits_opp_sign=hits_opp,
        matched_r2_v2=matched_r2_v2,
        opposite_side=opposite_side,
        match_d3d_m=best_n15_d3d,
        match_angle_deg=match_angle_deg,
        match_near_part=match_near_part,
        comp_has_near15=comp_has_n15,
        comp_has_near25=comp_has_n25,
        comp_near15_share=comp_n15_share,
        comp_v_span=comp_v_span,
        d_mesh_m=far_d_mesh,
        slant_range_m=far_slant,
        abs_dr_mesh_m=abs_dr_mesh_m,
        tangential_ratio_mesh=tangential_ratio_mesh,
        abs_dr_arm_range_m=abs_dr_arm_range_m,
        closer_than_arm_min=closer_than_arm_min,
        closer_than_body_min=closer_than_body_min,
        row_has_near15_any=row_has_near15_any,
        row_has_near15_slow=row_has_near15_slow,
        row_unique_fast_vbins=row_unique_fast_vbins,
        row_bipolar_fast=row_bipolar_fast,
    )
    return base_summary


class _SubsetStats:
    """Streaming pooled counters and histograms for one off-body subset."""

    def __init__(self):
        self.points = 0
        self.taxonomy = np.zeros(len(TAXONOMY_CATEGORIES), dtype=np.int64)
        self.rd_hits = {
            ref: np.zeros(len(RD_TOLERANCES), dtype=np.int64) for ref in REFERENCE_NAMES
        }
        self.opp_hits = np.zeros(len(OPP_SIGN_TOLERANCES), dtype=np.int64)
        self.near15_any_r1 = 0

        self.matched_r2_v2 = 0
        self.matched_same_side = 0
        self.matched_opposite_side = 0
        self.matched_part = np.zeros(len(PART_NAMES), dtype=np.int64)

        self.comp_has_near15 = 0
        self.comp_has_near25 = 0

        self.closer_than_arm_min = 0
        self.closer_than_body_min = 0
        self.dr_mesh_within_1bin = 0
        self.dr_mesh_within_2bins = 0
        self.dr_arm_within_1bin = 0
        self.dr_arm_within_2bins = 0
        self.tangential_over_09 = 0
        self.slant_under_1m = 0

        self.row_has_near15_any = 0
        self.row_has_near15_slow = 0
        self.row_bipolar_fast = 0
        self.row_vbins_ge_10 = 0
        self.row_vbins_ge_20 = 0

        self.dist_edges = histogram_edges(DIST_HIST_STEP_M, DIST_HIST_MAX_M)
        self.range_edges = histogram_edges(RANGE_HIST_STEP_M, RANGE_HIST_MAX_M)
        self.dr_edges = histogram_edges(DR_HIST_STEP_M, DR_HIST_MAX_M)
        self.ratio_edges = histogram_edges(RATIO_HIST_STEP, RATIO_HIST_MAX)
        self.angle_edges = histogram_edges(ANGLE_HIST_STEP_DEG, ANGLE_HIST_MAX_DEG)
        self.vbins_edges = np.arange(1, VBINS_HIST_MAX + 1, dtype=np.float64)

        self.d_mesh_hist = np.zeros(len(self.dist_edges) + 1, dtype=np.int64)
        self.match_d3d_hist = np.zeros(len(self.dist_edges) + 1, dtype=np.int64)
        self.match_angle_hist = np.zeros(len(self.angle_edges) + 1, dtype=np.int64)
        self.comp_share_hist = np.zeros(len(self.ratio_edges) + 1, dtype=np.int64)
        self.comp_vspan_hist = np.zeros(len(self.vbins_edges) + 1, dtype=np.int64)
        self.slant_hist = np.zeros(len(self.range_edges) + 1, dtype=np.int64)
        self.dr_mesh_hist = np.zeros(len(self.dr_edges) + 1, dtype=np.int64)
        self.dr_arm_hist = np.zeros(len(self.dr_edges) + 1, dtype=np.int64)
        self.tangential_ratio_hist = np.zeros(len(self.ratio_edges) + 1, dtype=np.int64)
        self.row_vbins_hist = np.zeros(len(self.vbins_edges) + 1, dtype=np.int64)

    @staticmethod
    def _hist_add(dest, values, edges):
        if len(values):
            dest += np.bincount(histogram_index(values, edges), minlength=len(edges) + 1)

    def update(self, far, mask):
        count = int(mask.sum())
        if count == 0:
            return
        self.points += count
        self.taxonomy += np.bincount(far['taxonomy'][mask], minlength=len(TAXONOMY_CATEGORIES))

        for ref, key in (
            ('near15_fast_same_sign', 'hits_near15'),
            ('near25_fast_same_sign', 'hits_near25'),
            ('near_arm_fast_same_sign', 'hits_near_arm'),
        ):
            for i, (tname, _, _) in enumerate(RD_TOLERANCES):
                self.rd_hits[ref][i] += int(far[key][tname][mask].sum())
        for i, (tname, _, _) in enumerate(OPP_SIGN_TOLERANCES):
            self.opp_hits[i] += int(far['hits_opp_sign'][tname][mask].sum())
        self.near15_any_r1 += int(far['row_has_near15_any'][mask].sum())

        matched = mask & far['matched_r2_v2']
        m_count = int(matched.sum())
        if m_count:
            self.matched_r2_v2 += m_count
            opp = int(far['opposite_side'][matched].sum())
            self.matched_opposite_side += opp
            self.matched_same_side += m_count - opp
            self._hist_add(self.match_d3d_hist, far['match_d3d_m'][matched], self.dist_edges)
            self._hist_add(self.match_angle_hist, far['match_angle_deg'][matched], self.angle_edges)
            parts = far['match_near_part'][matched]
            valid_parts = parts[parts >= 0]
            if len(valid_parts):
                self.matched_part += np.bincount(valid_parts, minlength=len(PART_NAMES))

        self.comp_has_near15 += int(far['comp_has_near15'][mask].sum())
        self.comp_has_near25 += int(far['comp_has_near25'][mask].sum())
        self._hist_add(self.comp_share_hist, far['comp_near15_share'][mask], self.ratio_edges)
        self._hist_add(self.comp_vspan_hist, far['comp_v_span'][mask], self.vbins_edges)

        dr_mesh = far['abs_dr_mesh_m'][mask]
        dr_arm = far['abs_dr_arm_range_m'][mask]
        tang = far['tangential_ratio_mesh'][mask]
        slant = far['slant_range_m'][mask]
        self.closer_than_arm_min += int(far['closer_than_arm_min'][mask].sum())
        self.closer_than_body_min += int(far['closer_than_body_min'][mask].sum())
        self.dr_mesh_within_1bin += int((dr_mesh <= RANGE_STEP + 1e-9).sum())
        self.dr_mesh_within_2bins += int((dr_mesh <= 2.0 * RANGE_STEP + 1e-9).sum())
        self.dr_arm_within_1bin += int((dr_arm <= RANGE_STEP + 1e-9).sum())
        self.dr_arm_within_2bins += int((dr_arm <= 2.0 * RANGE_STEP + 1e-9).sum())
        self.tangential_over_09 += int((tang >= 0.9).sum())
        self.slant_under_1m += int((slant < 1.0).sum())

        self._hist_add(self.d_mesh_hist, far['d_mesh_m'][mask], self.dist_edges)
        self._hist_add(self.slant_hist, slant, self.range_edges)
        self._hist_add(self.dr_mesh_hist, dr_mesh, self.dr_edges)
        self._hist_add(self.dr_arm_hist, dr_arm, self.dr_edges)
        self._hist_add(self.tangential_ratio_hist, tang, self.ratio_edges)

        row_vbins = far['row_unique_fast_vbins'][mask]
        self.row_has_near15_any += int(far['row_has_near15_any'][mask].sum())
        self.row_has_near15_slow += int(far['row_has_near15_slow'][mask].sum())
        self.row_bipolar_fast += int(far['row_bipolar_fast'][mask].sum())
        self.row_vbins_ge_10 += int((row_vbins >= 10).sum())
        self.row_vbins_ge_20 += int((row_vbins >= 20).sum())
        self._hist_add(self.row_vbins_hist, row_vbins, self.vbins_edges)

    def merge(self, other: '_SubsetStats'):
        for field in (
            'points', 'near15_any_r1', 'matched_r2_v2', 'matched_same_side',
            'matched_opposite_side', 'comp_has_near15', 'comp_has_near25',
            'closer_than_arm_min', 'closer_than_body_min',
            'dr_mesh_within_1bin', 'dr_mesh_within_2bins',
            'dr_arm_within_1bin', 'dr_arm_within_2bins',
            'tangential_over_09', 'slant_under_1m',
            'row_has_near15_any', 'row_has_near15_slow', 'row_bipolar_fast',
            'row_vbins_ge_10', 'row_vbins_ge_20',
        ):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.taxonomy += other.taxonomy
        for ref in REFERENCE_NAMES:
            self.rd_hits[ref] += other.rd_hits[ref]
        self.opp_hits += other.opp_hits
        self.matched_part += other.matched_part
        for field in (
            'd_mesh_hist', 'match_d3d_hist', 'match_angle_hist',
            'comp_share_hist', 'comp_vspan_hist', 'slant_hist',
            'dr_mesh_hist', 'dr_arm_hist', 'tangential_ratio_hist', 'row_vbins_hist',
        ):
            getattr(self, field).__iadd__(getattr(other, field))
        return self

    @staticmethod
    def _q(counts, edges, probs=(0.5, 0.9)):
        return {f'p{int(round(p * 100))}': quantile_from_counts(counts, edges, p) for p in probs}

    def report(self, all_far_points: int, *, compact: bool = False) -> dict:
        n = self.points
        taxonomy = {
            name: dict(count=int(self.taxonomy[i]), fraction=ratio(int(self.taxonomy[i]), n))
            for i, name in enumerate(TAXONOMY_CATEGORIES)
        }
        rd_coincidence = {
            ref: {tname: ratio(int(self.rd_hits[ref][i]), n)
                  for i, (tname, _, _) in enumerate(RD_TOLERANCES)}
            for ref in REFERENCE_NAMES
        }
        rd_coincidence['near15_fast_opp_sign'] = {
            tname: ratio(int(self.opp_hits[i]), n)
            for i, (tname, _, _) in enumerate(OPP_SIGN_TOLERANCES)
        }
        rd_coincidence['near15_any'] = dict(r1_vany=ratio(self.near15_any_r1, n))

        rd_component = dict(
            has_near15_fraction=ratio(self.comp_has_near15, n),
            has_near25_fraction=ratio(self.comp_has_near25, n),
            near15_share_in_component=self._q(self.comp_share_hist, self.ratio_edges),
            component_v_span_bins=self._q(self.comp_vspan_hist, self.vbins_edges),
        )
        geometry = dict(
            nearest_vertex_distance_m=self._q(self.d_mesh_hist, self.dist_edges),
            slant_range_m=self._q(self.slant_hist, self.range_edges, (0.1, 0.5, 0.9)),
            under_1m_fraction=ratio(self.slant_under_1m, n),
            abs_dr_nearest_vertex_m=self._q(self.dr_mesh_hist, self.dr_edges),
            abs_dr_nearest_vertex_within_1bin=ratio(self.dr_mesh_within_1bin, n),
            abs_dr_nearest_vertex_within_2bins=ratio(self.dr_mesh_within_2bins, n),
            tangential_ratio_mesh=self._q(self.tangential_ratio_hist, self.ratio_edges, (0.25, 0.5, 0.75)),
            tangential_ratio_ge_0_9=ratio(self.tangential_over_09, n),
            abs_dr_arm_range_m=self._q(self.dr_arm_hist, self.dr_edges),
            abs_dr_arm_range_within_1bin=ratio(self.dr_arm_within_1bin, n),
            abs_dr_arm_range_within_2bins=ratio(self.dr_arm_within_2bins, n),
            closer_than_arm_min_fraction=ratio(self.closer_than_arm_min, n),
            closer_than_body_min_fraction=ratio(self.closer_than_body_min, n),
        )
        broadband_row = dict(
            row_has_near15_any_fraction=ratio(self.row_has_near15_any, n),
            row_has_near15_slow_fraction=ratio(self.row_has_near15_slow, n),
            row_bipolar_fast_fraction=ratio(self.row_bipolar_fast, n),
            row_unique_fast_vbins=self._q(self.row_vbins_hist, self.vbins_edges),
            row_unique_fast_vbins_ge_10=ratio(self.row_vbins_ge_10, n),
            row_unique_fast_vbins_ge_20=ratio(self.row_vbins_ge_20, n),
        )
        if compact:
            return dict(
                points=n,
                fraction_of_all_far=ratio(n, all_far_points),
                taxonomy={k: v['fraction'] for k, v in taxonomy.items()},
                rd_coincidence=dict(
                    near15_r1_v1=rd_coincidence['near15_fast_same_sign']['r1_v1'],
                    near15_r2_v2=rd_coincidence['near15_fast_same_sign']['r2_v2'],
                    near15_r1_v5=rd_coincidence['near15_fast_same_sign']['r1_v5'],
                    near25_r2_v2=rd_coincidence['near25_fast_same_sign']['r2_v2'],
                    near_arm_r2_v2=rd_coincidence['near_arm_fast_same_sign']['r2_v2'],
                ),
                rd_component=dict(
                    has_near15_fraction=rd_component['has_near15_fraction'],
                    has_near25_fraction=rd_component['has_near25_fraction'],
                ),
                geometry=dict(
                    nearest_vertex_distance_m=geometry['nearest_vertex_distance_m'],
                    tangential_ratio_p50=geometry['tangential_ratio_mesh']['p50'],
                    tangential_ratio_ge_0_9=geometry['tangential_ratio_ge_0_9'],
                    abs_dr_arm_range_within_2bins=geometry['abs_dr_arm_range_within_2bins'],
                    closer_than_arm_min_fraction=geometry['closer_than_arm_min_fraction'],
                ),
                broadband_row=dict(
                    row_bipolar_fast_fraction=broadband_row['row_bipolar_fast_fraction'],
                    row_unique_fast_vbins_ge_10=broadband_row['row_unique_fast_vbins_ge_10'],
                ),
            )

        rd_match_r2_v2 = dict(
            count=self.matched_r2_v2,
            fraction_of_subset=ratio(self.matched_r2_v2, n),
            same_side_fraction=ratio(self.matched_same_side, self.matched_r2_v2),
            opposite_side_fraction=ratio(self.matched_opposite_side, self.matched_r2_v2),
            d3d_m=self._q(self.match_d3d_hist, self.dist_edges),
            angle_deg=self._q(self.match_angle_hist, self.angle_edges),
            matched_near_part_fraction={
                name: ratio(int(self.matched_part[i]), self.matched_r2_v2)
                for i, name in enumerate(PART_NAMES)
            },
        )
        return dict(
            points=n,
            fraction_of_all_far=ratio(n, all_far_points),
            taxonomy=taxonomy,
            rd_coincidence=rd_coincidence,
            rd_match_r2_v2=rd_match_r2_v2,
            rd_component=rd_component,
            geometry=geometry,
            broadband_row=broadband_row,
        )


class OffbodyRDAccumulator:
    """Pooled RD-plane attribution statistics for fast off-body returns."""

    def __init__(
        self,
        *,
        fast_mps: float = DEFAULT_FAST_MPS,
        offbody_m: float = DEFAULT_OFFBODY_M,
        near_m: float = DEFAULT_NEAR_M,
        loose_near_m: float | None = None,
        near_arm_m: float = DEFAULT_NEAR_ARM_M,
        cluster_link_m: float = LINK_M,
        cluster_min_points: int = MIN_CLUSTER_POINTS,
        lateral_min_m: float = DEFAULT_LATERAL_MIN_M,
        broadband_min_vbins: int = DEFAULT_BROADBAND_MIN_VBINS,
        closer_margin_m: float = DEFAULT_CLOSER_MARGIN_M,
    ):
        self.fast_mps = float(fast_mps)
        self.offbody_m = float(offbody_m)
        self.near_m = float(near_m)
        resolved_loose = min(DEFAULT_LOOSE_NEAR_M, self.offbody_m) if loose_near_m is None else float(loose_near_m)
        self.loose_near_m = resolved_loose
        self.near_arm_m = float(near_arm_m)
        self.cluster_link_m = float(cluster_link_m)
        self.cluster_min_points = int(cluster_min_points)
        self.lateral_min_m = float(lateral_min_m)
        self.broadband_min_vbins = int(broadband_min_vbins)
        self.closer_margin_m = float(closer_margin_m)

        for label, value in (
            ('fast_mps', self.fast_mps), ('offbody_m', self.offbody_m),
            ('near_m', self.near_m), ('loose_near_m', self.loose_near_m),
            ('near_arm_m', self.near_arm_m), ('cluster_link_m', self.cluster_link_m),
            ('lateral_min_m', self.lateral_min_m), ('closer_margin_m', self.closer_margin_m),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{label} must be finite and positive')
        if not (self.near_m <= self.loose_near_m <= self.offbody_m):
            raise ValueError('Expected near_m <= loose_near_m <= offbody_m')
        if self.cluster_min_points < 2 or self.broadband_min_vbins < 1:
            raise ValueError('cluster_min_points must be >= 2 and broadband_min_vbins >= 1')

        self.frames = 0
        self.frames_without_mesh = 0
        self.arm_gate_frames = 0
        self.frames_with_fast = 0
        self.frames_with_far = 0
        self.frames_with_clustered_far = 0
        self.raw_valid_points = 0
        self.placeholder_rows = 0
        self.out_of_bounds_points = 0
        self.in_grid_points = 0
        self.occupied_rd_cells = 0
        self.multi_point_rd_cells = 0
        self.max_points_per_rd_cell = 0
        self.fast_points = 0
        self.near15_fast_points = 0
        self.mid_fast_points = 0
        self.far_fast_points = 0
        self.clustered_far_points = 0
        self.isolated_far_points = 0
        self.subsets = {name: _SubsetStats() for name in SUBSET_NAMES}

    def update(self, frame: dict) -> None:
        self.frames += 1
        self.raw_valid_points += int(frame['raw_valid_points'])
        self.placeholder_rows += int(frame['placeholder_rows'])
        self.out_of_bounds_points += int(frame['out_of_bounds_points'])
        self.in_grid_points += int(frame['in_grid_points'])
        self.occupied_rd_cells += int(frame['occupied_rd_cells'])
        self.multi_point_rd_cells += int(frame['multi_point_rd_cells'])
        self.max_points_per_rd_cell = max(self.max_points_per_rd_cell, int(frame['max_points_per_rd_cell']))
        self.fast_points += int(frame['fast_points'])
        self.near15_fast_points += int(frame['near15_fast_points'])
        self.mid_fast_points += int(frame['mid_fast_points'])
        self.far_fast_points += int(frame['far_fast_points'])
        self.clustered_far_points += int(frame['clustered_far_points'])
        self.isolated_far_points += int(frame['isolated_far_points'])
        if frame['fast_points'] > 0:
            self.frames_with_fast += 1
        if frame['far_fast_points'] > 0:
            self.frames_with_far += 1
        if frame['clustered_far_points'] > 0:
            self.frames_with_clustered_far += 1

        far = frame.get('far')
        if far is None:
            return
        clustered = np.asarray(far['is_clustered'], dtype=bool)
        all_mask = np.ones(len(clustered), dtype=bool)
        self.subsets['all_far'].update(far, all_mask)
        self.subsets['clustered_far'].update(far, clustered)
        self.subsets['isolated_far'].update(far, ~clustered)

    def merge(self, other: 'OffbodyRDAccumulator') -> 'OffbodyRDAccumulator':
        for field in (
            'frames', 'frames_without_mesh', 'arm_gate_frames',
            'frames_with_fast', 'frames_with_far', 'frames_with_clustered_far',
            'raw_valid_points', 'placeholder_rows', 'out_of_bounds_points',
            'in_grid_points', 'occupied_rd_cells', 'multi_point_rd_cells',
            'fast_points', 'near15_fast_points', 'mid_fast_points',
            'far_fast_points', 'clustered_far_points', 'isolated_far_points',
        ):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.max_points_per_rd_cell = max(self.max_points_per_rd_cell, other.max_points_per_rd_cell)
        for name in SUBSET_NAMES:
            self.subsets[name].merge(other.subsets[name])
        return self

    def report(self, *, compact: bool = False) -> dict:
        subset_keys = ('all_far', 'clustered_far') if compact else SUBSET_NAMES
        return dict(
            frames=self.frames,
            frames_without_mesh=self.frames_without_mesh,
            arm_gate_frames=self.arm_gate_frames,
            frames_with_fast=self.frames_with_fast,
            frames_with_far=self.frames_with_far,
            frames_with_clustered_far=self.frames_with_clustered_far,
            raw_valid_points=self.raw_valid_points,
            placeholder_rows=self.placeholder_rows,
            out_of_bounds_points=self.out_of_bounds_points,
            in_grid_points=self.in_grid_points,
            occupied_rd_cells=self.occupied_rd_cells,
            multi_point_rd_cell_fraction=ratio(self.multi_point_rd_cells, self.occupied_rd_cells),
            max_points_per_rd_cell=self.max_points_per_rd_cell,
            fast_points=self.fast_points,
            near15_fast_points=self.near15_fast_points,
            mid_fast_points=self.mid_fast_points,
            far_fast_points=self.far_fast_points,
            clustered_far_points=self.clustered_far_points,
            isolated_far_points=self.isolated_far_points,
            far_fraction_of_fast=ratio(self.far_fast_points, self.fast_points),
            clustered_fraction_of_far=ratio(self.clustered_far_points, self.far_fast_points),
            subsets={name: self.subsets[name].report(self.far_fast_points, compact=compact)
                     for name in subset_keys},
        )

    def metadata(self) -> dict:
        return dict(
            version=OFFBODY_RD_PROTOCOL,
            thresholds=dict(
                fast_mps=self.fast_mps,
                offbody_m=self.offbody_m,
                near_m=self.near_m,
                loose_near_m=self.loose_near_m,
                near_arm_m=self.near_arm_m,
                cluster_link_m=self.cluster_link_m,
                cluster_min_points=self.cluster_min_points,
                lateral_min_m=self.lateral_min_m,
                broadband_min_vbins=self.broadband_min_vbins,
                closer_margin_m=self.closer_margin_m,
                slow_anchor_mps=_SLOW_ANCHOR_MPS,
            ),
            range_step_m=RANGE_STEP,
            velocity_step_mps=VELOCITY_STEP,
            rd_tolerances={name: dict(dr_bins=dr, dv_bins=dv) for name, dr, dv in RD_TOLERANCES},
            taxonomy_categories=list(TAXONOMY_CATEGORIES),
            taxonomy_rules=dict(
                rd_coincident_same_side=(
                    'Matched same-frame near15_fast_same_sign within (|dr|<=2, |dv|<=2) bins and '
                    'not on the opposite side of the SMPL shoulder axis (>lateral_min_m)'
                ),
                rd_coincident_opposite_side=(
                    'Matched same-frame near15_fast_same_sign within (|dr|<=2, |dv|<=2) bins on '
                    'the opposite side of the SMPL shoulder axis (both |proj|>lateral_min_m)'
                ),
                rd_connected_broader=(
                    'Not matched in (|dr|<=2, |dv|<=2), but belongs to a same-sign fast 8-connected '
                    'RD component containing a near15 point OR matched near15_fast_same_sign within '
                    '(|dr|<=1, |dv|<=5)'
                ),
                same_range_broadband_or_slow_anchor=(
                    'No near15 fast RD support above, but has a near15 point within |dr|<=1 AND '
                    '(row unique fast Doppler bins >= broadband_min_vbins OR row has both positive '
                    'and negative fast points)'
                ),
                rd_isolated_offbody='Remaining fast off-body points with none of the above RD support',
            ),
            caveats=list(CAVEATS),
        )
