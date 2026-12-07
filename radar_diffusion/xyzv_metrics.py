"""Unpaired XYZV distribution discrepancies at a matched SMPL condition."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

from .fmcw import VELOCITY_STEP


VELOCITY_EDGES_MPS = np.array([-2., -1., -.5, -.2, .2, .5, 1., 2.])


def joint_velocity_hits(nearby, reference_velocity, generated_velocity):
    """GT points with a spatial neighbor of the same sign within one Doppler bin."""
    reference = np.asarray(reference_velocity)[:, None]
    generated = np.asarray(generated_velocity)[None, :]
    close_velocity = np.abs(reference - generated) <= VELOCITY_STEP + 1e-6
    same_sign = np.sign(reference) == np.sign(generated)
    return (nearby & close_velocity & same_sign).any(axis=1)


def mass_tv(a, b):
    """Normalize each cloud separately; preserve duplicates and nonuniformity."""
    if not len(a) or not len(b):
        return 1. if len(a) or len(b) else None
    _, inverse = np.unique(np.concatenate((a, b), axis=0), axis=0, return_inverse=True)
    bins = int(inverse.max()) + 1
    left = np.bincount(inverse[:len(a)], minlength=bins)/len(a)
    right = np.bincount(inverse[len(a):], minlength=bins)/len(b)
    return float(.5*np.abs(left-right).sum())


def velocity_metrics(generated, reference):
    g, r = np.asarray(generated), np.asarray(reference)
    result = dict(generated_valid_v_points=len(g), reference_valid_v_points=len(r),
                  velocity_w1_mps=None, abs_velocity_w1_mps=None, sign_mass_tv=None)
    for label, v in (('generated', g), ('reference', r)):
        for q in (50, 90, 95):
            result[f'{label}_abs_v_p{q}_mps'] = float(np.percentile(np.abs(v), q)) if len(v) else None
    if len(g) and len(r):
        result.update(velocity_w1_mps=float(wasserstein_distance(g, r)),
                      abs_velocity_w1_mps=float(wasserstein_distance(np.abs(g), np.abs(r))))
    # Three radial sign categories; +/-0.2 m/s are fixed diagnostic thresholds.
    for label, v in (('generated', g), ('reference', r)):
        for name, selected in (('negative', v < -.2), ('static', np.abs(v) <= .2), ('positive', v > .2)):
            result[f'{label}_{name}_fraction'] = float(selected.mean()) if len(v) else None
    sign_category = lambda v: np.where(v < -.2, 0, np.where(v <= .2, 1, 2))
    result['sign_mass_tv'] = mass_tv(sign_category(g)[:, None], sign_category(r)[:, None])
    return result


def cloud_description(points, velocity, anchors, radar):
    points, velocity = np.asarray(points, float), np.asarray(velocity, float)
    if points.shape != (len(velocity), 3) or not np.isfinite(points).all():
        raise ValueError('Expected finite XYZ paired with scalar V rows')
    if len(points):
        distance, region = cKDTree(anchors).query(points)
    else:
        distance, region = np.empty(0), np.empty(0, dtype=int)
    valid = np.isfinite(velocity)
    return dict(points=points[valid], velocity=velocity[valid], distance=distance[valid],
                region=np.where(distance[valid] <= .15, region[valid], len(anchors)),
                range=np.linalg.norm(points[valid]-radar, axis=-1),
                total=len(points), valid=int(valid.sum()))


def evaluate_xyzv_pair(generated_xyz, generated_v_mps, reference_xyz, reference_v_mps, anchors, radar, *,
                       include_groups=True):
    """No point correspondences, nearest-GT V labels, or alignment are used."""
    g = cloud_description(generated_xyz, generated_v_mps, anchors, radar)
    r = cloud_description(reference_xyz, reference_v_mps, anchors, radar)
    result = velocity_metrics(g['velocity'], r['velocity'])
    result.update(generated_points=g['total'], reference_points=r['total'],
        generated_velocity_coverage=g['valid']/g['total'] if g['total'] else None,
        reference_velocity_coverage=r['valid']/r['total'] if r['total'] else None)
    gv, rv = (np.digitize(c['velocity'], VELOCITY_EDGES_MPS) for c in (g, r))
    for cm in (5, 10, 20):
        cells = [np.column_stack((np.floor(c['points']/(cm/100)).astype(np.int64), v))
                 for c, v in ((g, gv), (r, rv))]
        result[f'xyzv_mass_tv_{cm}cm'] = mass_tv(*cells)
    result['range_velocity_mass_tv_25cm'] = mass_tv(
        np.column_stack((np.floor(g['range']/.25).astype(np.int64), gv)),
        np.column_stack((np.floor(r['range']/.25).astype(np.int64), rv)))
    result['region_velocity_mass_tv'] = mass_tv(np.column_stack((g['region'], gv)),
                                               np.column_stack((r['region'], rv)))
    for label, c in (('generated', g), ('reference', r)):
        result[f'{label}_empty'] = float(c['total'] == 0)
    if not include_groups:
        return result
    groups = {'near_15cm': (lambda c: c['distance'] <= .15),
              '15_to_30cm': (lambda c: (c['distance'] > .15) & (c['distance'] <= .30)),
              'over_30cm': (lambda c: c['distance'] > .30)}
    for a in range(len(anchors)+1):
        groups[f'region_{a}'] = lambda c, a=a: c['region'] == a
    # Fixed sensor-range bins compare local conditional velocity, not only a global histogram.
    for lo, hi in ((0, 1), (1, 2), (2, 3), (3, np.inf)):
        groups[f'range_{lo}_{hi}m'] = lambda c, lo=lo, hi=hi: (c['range'] >= lo) & (c['range'] < hi)
    for name, predicate in groups.items():
        gs, rs = predicate(g), predicate(r)
        values = velocity_metrics(g['velocity'][gs], r['velocity'][rs])
        for key in ('velocity_w1_mps', 'abs_velocity_w1_mps', 'sign_mass_tv'):
            result[f'{name}_{key}'] = values[key]
        result[f'{name}_generated_points'] = int(gs.sum())
        result[f'{name}_reference_points'] = int(rs.sum())
        gm = float(gs.mean()) if len(gs) else None
        rm = float(rs.mean()) if len(rs) else None
        result[f'{name}_mass_gap'] = abs(gm-rm) if gm is not None and rm is not None else None
    return result
