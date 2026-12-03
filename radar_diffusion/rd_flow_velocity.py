"""Assign Doppler bins to generated XYZ and compare velocity sources on fixed points."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .evaluate_v5 import summarize
from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER, backproject_gt_rd
from .train_latent_flow import _rd_cell_metrics
from .xyzv_metrics import evaluate_xyzv_pair


@dataclass(frozen=True)
class AssignmentConfig:
    threshold: float = .25
    range_radius_bins: int = 1
    confidence_weight: float = .5
    unmatched_cost: float = 1.6
    smpl_neighbours: int = 4
    smpl_radius_m: float = .15
    smpl_spatial_sigma_m: float = .075
    smpl_velocity_sigma_mps: float = .25
    smpl_weight: float = .75
    ambiguity_margin: float = .05
    ambiguity_min_velocity_bins: int = 2


@dataclass(frozen=True)
class VelocityAssignment:
    velocity_mps: np.ndarray
    source_cells: np.ndarray
    source_probability: np.ndarray
    range_bin_offset: np.ndarray

    @property
    def valid(self):
        return self.source_cells >= 0


def predicted_rd_cells(probability, threshold):
    probability = np.asarray(probability)
    if probability.shape != (RD_RANGE_BINS, RD_DOPPLER_BINS):
        raise ValueError('Expected a single [range, Doppler] probability map')
    return np.flatnonzero(probability >= threshold)


def _smpl_motion_cost(points, anchors, world_velocity, radar, candidate_velocity, config):
    # Form the ray from the radar to the anchor, so receding motion is positive.
    ray = anchors - radar
    radius = np.linalg.norm(ray, axis=1)
    valid = np.isfinite(world_velocity).all(axis=1) & (radius > 0)
    if not valid.any():
        return 0.
    radial = np.einsum('ij,ij->i', world_velocity[valid], ray[valid]) / radius[valid]
    distance, index = cKDTree(anchors[valid]).query(
        points, k=list(range(1, min(config.smpl_neighbours, len(radial)) + 1)))
    weight = np.exp(-.5 * (distance / config.smpl_spatial_sigma_m) ** 2)
    weight[distance > config.smpl_radius_m] = 0.
    # Keep distinct local velocity hypotheses instead of averaging opposing velocities.
    difference = radial[index, None] - candidate_velocity[None, None, :]
    likelihood = np.exp(-.5 * (difference / config.smpl_velocity_sigma_mps) ** 2)
    total = weight.sum(axis=1, keepdims=True)
    support = (weight[..., None] * likelihood).sum(axis=1) / np.maximum(total, 1.e-12)
    return config.smpl_weight * weight.max(axis=1, keepdims=True) * (1. - support)


def _ambiguous_matches(cost, rows, cols, doppler, config):
    """Detect cheap substitutions and two-point swaps with distinct velocities."""
    same_solution_cost = cost[rows, cols]
    swapped = cost[np.ix_(rows, cols)]
    swap_delta = swapped + swapped.T - same_solution_cost[:, None] - same_solution_cost[None, :]
    distant = np.abs(doppler[cols, None] - doppler[cols][None, :]) >= config.ambiguity_min_velocity_bins
    ambiguous = (distant & (swap_delta <= config.ambiguity_margin)).any(axis=1)
    free = np.setdiff1d(np.arange(len(doppler)), cols, assume_unique=True)
    alternative = cost[np.ix_(rows, free)] - same_solution_cost[:, None]
    distant = np.abs(doppler[cols, None] - doppler[free][None, :]) >= config.ambiguity_min_velocity_bins
    return ambiguous | (distant & (alternative <= config.ambiguity_margin)).any(axis=1)


def assign_rd_velocity(points, probability, radar, *, anchors=None, surface_velocity=None,
                       config=AssignmentConfig()):
    """Match one frame in world coordinates. Unassigned points have NaN velocity."""
    points, radar = np.asarray(points, dtype=float), np.asarray(radar, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or radar.shape != (3,):
        raise ValueError('Expected XYZ points [N, 3] and one world-space radar origin')
    probability = np.asarray(probability)
    cells = predicted_rd_cells(probability, config.threshold)
    result = VelocityAssignment(np.full(len(points), np.nan), np.full(len(points), -1, dtype=np.int64),
                                np.full(len(points), np.nan), np.full(len(points), np.nan))
    if not len(points) or not len(cells):
        return result

    slant_bins = np.linalg.norm(points - radar, axis=1) / RANGE_STEP
    rounded = np.rint(slant_bins)
    in_bounds = (rounded >= 0) & (rounded < RD_RANGE_BINS)
    distance_id, doppler_id = np.divmod(cells, RD_DOPPLER_BINS)
    eligible = in_bounds[:, None] & (np.abs(rounded[:, None] - distance_id) <= config.range_radius_bins)
    active = np.flatnonzero(eligible.any(axis=1))
    reachable = np.flatnonzero(eligible.any(axis=0))
    if not len(active):
        return result
    cells, distance_id, doppler_id = cells[reachable], distance_id[reachable], doppler_id[reachable]
    cell_probability = probability.reshape(-1)[cells]
    cell_velocity = (doppler_id - RD_ZERO_DOPPLER) * VELOCITY_STEP
    cost = np.abs(slant_bins[active, None] - distance_id)
    cost -= config.confidence_weight * np.log(cell_probability.astype(float))
    if surface_velocity is not None:
        cost += _smpl_motion_cost(points[active], np.asarray(anchors), np.asarray(surface_velocity),
                                  radar, cell_velocity, config)
    cost = np.where(eligible[np.ix_(active, reachable)] & (cost < config.unmatched_cost), cost, np.inf)
    # Each row gets its own unmatched option. Real columns are shared between rows.
    dummy = np.full((len(active), len(active)), np.inf)
    np.fill_diagonal(dummy, config.unmatched_cost)
    rows, cols = linear_sum_assignment(np.concatenate((cost, dummy), axis=1))
    matched = cols < len(cells)
    rows, cols = rows[matched], cols[matched]
    distinct = ~_ambiguous_matches(cost, rows, cols, doppler_id, config)
    rows, cols = active[rows[distinct]], cols[distinct]
    result.velocity_mps[rows] = cell_velocity[cols]
    result.source_cells[rows] = cells[cols]
    result.source_probability[rows] = cell_probability[cols]
    result.range_bin_offset[rows] = distance_id[cols] - rounded[rows]
    return result


def _paired_velocity_metrics(distance, velocity, reference_v):
    """Match spatially first for error metrics, and keep all fast GT in the recall denominator."""
    valid = np.isfinite(velocity)
    fast = np.abs(reference_v) >= 1.
    metrics = dict(fast_gt_points=int(fast.sum()), fast_joint_hits=0, fast_xyz_hits=0,
                   fast_joint_recall_5cm=None, fast_gt_xyz_coverage_5cm=None)
    for prefix in ('', 'fast_'):
        metrics.update({f'{prefix}{name}': None for name in (
            'paired_velocity_mae_mps', 'paired_velocity_sign_accuracy', 'paired_velocity_within_1_bin')})
        metrics[f'{prefix}paired_velocity_points'] = 0
    if fast.any():
        metrics.update(fast_joint_recall_5cm=0., fast_gt_xyz_coverage_5cm=0.)
    if not len(reference_v) or not len(velocity):
        return metrics
    within = distance <= .05
    nearest = distance.argmin(axis=1)
    paired = within[np.arange(len(reference_v)), nearest] & valid[nearest]
    error = np.abs(reference_v - velocity[nearest])
    same_sign = np.sign(reference_v) == np.sign(velocity[nearest])
    one_bin = VELOCITY_STEP + 1.e-6  # Float32 CSV velocities can round across the exact boundary.
    for prefix, selected in (('', paired), ('fast_', paired & fast)):
        metrics[f'{prefix}paired_velocity_points'] = int(selected.sum())
        if selected.any():
            metrics[f'{prefix}paired_velocity_mae_mps'] = float(error[selected].mean())
            metrics[f'{prefix}paired_velocity_sign_accuracy'] = float(same_sign[selected].mean())
            metrics[f'{prefix}paired_velocity_within_1_bin'] = float((error[selected] <= one_bin).mean())
    if fast.any():
        fast_ref = reference_v[fast, None]
        nearby = within[fast]
        hit = nearby & valid & (np.sign(fast_ref) == np.sign(velocity)) & (np.abs(fast_ref - velocity) <= one_bin)
        metrics.update(fast_joint_hits=int(hit.any(axis=1).sum()), fast_xyz_hits=int(nearby.any(axis=1).sum()),
                       fast_joint_recall_5cm=float(hit.any(axis=1).mean()),
                       fast_gt_xyz_coverage_5cm=float(nearby.any(axis=1).mean()))
    return metrics


class RDFlowVelocityComparison:
    def __init__(self, config=AssignmentConfig()):
        self.config = config
        self.rows = {name: [] for name in ('ae_head', 'rd_range_confidence', 'rd_smpl', 'rd_pred')}
        self.smpl_frames = 0

    def add(self, *, sequence, points, ae_velocity, reference, reference_velocity,
            anchors, surface_velocity, radar, probability, rd_gt):
        distance = cdist(reference, points)
        measured = np.flatnonzero(rd_gt)
        predicted = predicted_rd_cells(probability, self.config.threshold)
        self.rows['rd_pred'].append(dict(sequence=sequence, **_rd_cell_metrics(predicted, measured)))
        self.smpl_frames += int(surface_velocity is not None)
        range_match = assign_rd_velocity(points, probability, radar, config=self.config)
        smpl_match = range_match if surface_velocity is None else assign_rd_velocity(
            points, probability, radar, anchors=anchors, surface_velocity=surface_velocity, config=self.config)
        fast_predicted = np.abs((predicted % RD_DOPPLER_BINS - RD_ZERO_DOPPLER) * VELOCITY_STEP) >= 1.
        methods = (('ae_head', ae_velocity, None), ('rd_range_confidence', range_match.velocity_mps, range_match),
                   ('rd_smpl', smpl_match.velocity_mps, smpl_match))
        for name, velocity, assignment in methods:
            metrics = evaluate_xyzv_pair(points, velocity, reference, reference_velocity, anchors, radar,
                                         include_groups=False)
            metrics.update(_paired_velocity_metrics(distance, velocity, reference_velocity))
            valid = np.isfinite(velocity)
            xyzv = np.column_stack((points[valid], velocity[valid]))
            cells = backproject_gt_rd(xyzv, radar)['cells']
            metrics.update(_rd_cell_metrics(cells, measured))
            if assignment is not None:
                count = int(valid.sum())
                used_fast = int((np.abs(velocity[valid]) >= 1.).sum())
                shifted = int((assignment.range_bin_offset[valid] != 0).sum())
                metrics.update(unmatched_xyz_points=len(points) - count, unused_rd_cells=len(predicted) - count,
                               used_fast_rd_cells=used_fast, unused_fast_rd_cells=int(fast_predicted.sum()) - used_fast,
                               shifted_rd_matches=shifted, shifted_rd_match_fraction=shifted / count if count else None)
            self.rows[name].append(dict(sequence=sequence, **metrics))

    def report(self):
        methods = {}
        for name, rows in self.rows.items():
            methods[name] = summarize(rows, metric_keys=tuple(k for k in rows[0] if k != 'sequence'))
            if name != 'rd_pred':
                totals = {k: sum(row[k] for row in rows) for k in (
                    'fast_gt_points', 'fast_joint_hits', 'fast_xyz_hits', 'generated_points', 'generated_valid_v_points')}
                for key, num, den in (
                    ('fast_joint_recall_5cm', 'fast_joint_hits', 'fast_gt_points'),
                    ('fast_gt_xyz_coverage_5cm', 'fast_xyz_hits', 'fast_gt_points'),
                    ('generated_velocity_coverage', 'generated_valid_v_points', 'generated_points'),
                ):
                    totals[key] = totals[num] / totals[den] if totals[den] else None
                methods[name]['point_pooled'] = totals
        return dict(protocol='rd_flow_velocity_comparison_v1', assignment=asdict(self.config),
                    velocity_reference='raw', smpl_motion_frames=self.smpl_frames,
                    frames=len(self.rows['ae_head']), methods=methods)
