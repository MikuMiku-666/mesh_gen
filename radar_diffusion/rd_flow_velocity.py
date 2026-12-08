"""Assign Doppler bins to generated XYZ and compare velocity sources on fixed points."""

from dataclasses import asdict, dataclass, fields, replace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .evaluate_v5 import summarize
from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER, backproject_gt_rd
from .train_latent_flow import _rd_cell_metrics
from .xyzv_metrics import evaluate_xyzv_pair, joint_velocity_hits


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
    reject_ambiguous: bool = True
    angle_weight: float = .35
    angle_min_mass: float = .05


@dataclass(frozen=True)
class VelocityAssignment:
    velocity_mps: np.ndarray
    source_cells: np.ndarray
    source_probability: np.ndarray
    range_bin_offset: np.ndarray
    eligible_points: int = 0
    affordable_points: int = 0
    matched_before_ambiguity: int = 0
    ambiguous_rejected: int = 0

    @property
    def valid(self):
        return self.source_cells >= 0


def assignment_configs(specs):
    """Parse ``label:key=value,...`` overrides into named AssignmentConfig instances."""
    types = {field.name: field.type for field in fields(AssignmentConfig)}
    configs = {}
    for spec in specs or ['default:']:
        label, _, overrides = spec.partition(':')
        if not label:
            raise ValueError(f'Expected a configuration label in {spec!r}')
        values = {}
        for item in filter(None, overrides.split(',')):
            key, _, raw = item.partition('=')
            if key not in types:
                raise ValueError(f'Unknown assignment option: {key}')
            kind = types[key]
            if kind is bool:
                values[key] = raw.strip().lower() in ('1', 'true', 'yes')
            else:
                values[key] = kind(raw)
        configs[label] = AssignmentConfig(**values)
    return configs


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


def _range_eligibility(points, radar, cells, radius):
    slant = np.linalg.norm(points - radar, axis=1) / RANGE_STEP
    rounded = np.rint(slant)
    in_bounds = (rounded >= 0) & (rounded < RD_RANGE_BINS)
    rows = cells // RD_DOPPLER_BINS
    return slant, in_bounds[:, None] & (np.abs(rounded[:, None] - rows) <= radius)


def assign_rd_velocity(points, probability, radar, *, anchors=None, surface_velocity=None, angle_mass=None,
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

    slant_bins, eligible = _range_eligibility(points, radar, cells, config.range_radius_bins)
    rounded = np.rint(slant_bins)
    distance_id, doppler_id = np.divmod(cells, RD_DOPPLER_BINS)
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
    eligible = eligible[np.ix_(active, reachable)]
    if angle_mass is not None:
        mass = angle_mass(points[active], radar, cells, eligible)
        cost -= config.angle_weight * np.log(np.maximum(mass, 1.e-12) / config.angle_min_mass)
        eligible &= mass >= config.angle_min_mass
    cost = np.where(eligible & (cost < config.unmatched_cost), cost, np.inf)
    affordable = int(np.isfinite(cost).any(axis=1).sum())
    # Each row gets its own unmatched option. Real columns are shared between rows.
    dummy = np.full((len(active), len(active)), np.inf)
    np.fill_diagonal(dummy, config.unmatched_cost)
    rows, cols = linear_sum_assignment(np.concatenate((cost, dummy), axis=1))
    matched = cols < len(cells)
    rows, cols = rows[matched], cols[matched]
    before = len(rows)
    rejected = 0
    if config.reject_ambiguous:
        distinct = ~_ambiguous_matches(cost, rows, cols, doppler_id, config)
        rejected = int((~distinct).sum())
        rows, cols = rows[distinct], cols[distinct]
    rows, cols = active[rows], cols
    result.velocity_mps[rows] = cell_velocity[cols]
    result.source_cells[rows] = cells[cols]
    result.source_probability[rows] = cell_probability[cols]
    result.range_bin_offset[rows] = distance_id[cols] - rounded[rows]
    return replace(result, eligible_points=len(active), affordable_points=affordable,
                   matched_before_ambiguity=before, ambiguous_rejected=rejected)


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
        nearby = within[fast]
        hit = joint_velocity_hits(nearby, reference_v[fast], velocity)
        metrics.update(fast_joint_hits=int(hit.sum()), fast_xyz_hits=int(nearby.any(axis=1).sum()),
                       fast_joint_recall_5cm=float(hit.mean()),
                       fast_gt_xyz_coverage_5cm=float(nearby.any(axis=1).mean()))
    return metrics


def _same_point_control(distance, ae_velocity, method_velocity, reference_v):
    """Compare the AE and the assigned velocity on exactly the same points and GT pairs."""
    metrics = dict(same_point_points=0, same_point_ae_error_sum=0., same_point_method_error_sum=0.,
                   same_point_ae_sign_hits=0, same_point_method_sign_hits=0,
                   same_point_ae_bin_hits=0, same_point_method_bin_hits=0)
    metrics.update({f'same_point_{name}': None for name in (
        'ae_mae_mps', 'method_mae_mps', 'ae_sign_accuracy', 'method_sign_accuracy',
        'ae_within_1_bin', 'method_within_1_bin')})
    valid = np.isfinite(method_velocity)
    if not len(reference_v) or not len(method_velocity) or not valid.any():
        return metrics
    nearest = distance.argmin(axis=1)
    within = distance[np.arange(len(reference_v)), nearest] <= .05
    selected = within & valid[nearest]
    if not selected.any():
        return metrics
    index = nearest[selected]
    one_bin = VELOCITY_STEP + 1.e-6
    for prefix, velocity in (('ae', ae_velocity), ('method', method_velocity)):
        error = np.abs(reference_v[selected] - velocity[index])
        sign = np.sign(reference_v[selected]) == np.sign(velocity[index])
        close = error <= one_bin
        metrics[f'same_point_{prefix}_error_sum'] = float(error.sum())
        metrics[f'same_point_{prefix}_sign_hits'] = int(sign.sum())
        metrics[f'same_point_{prefix}_bin_hits'] = int(close.sum())
        metrics[f'same_point_{prefix}_mae_mps'] = float(error.mean())
        metrics[f'same_point_{prefix}_sign_accuracy'] = float(sign.mean())
        metrics[f'same_point_{prefix}_within_1_bin'] = float(close.mean())
    metrics['same_point_points'] = int(selected.sum())
    return metrics


class RDFlowVelocityComparison:
    """Compare the AE Doppler head with post-hoc RD assignment on identical generated points."""

    def __init__(self, configs=None, angle_scorer=None):
        self.configs = dict(configs or {'default': AssignmentConfig()})
        self.angle_scorer = angle_scorer
        self.fast2 = {}
        self.oracle = {label: [0, 0] for label in self.configs}
        if angle_scorer is not None and any(
                config.threshold != angle_scorer.threshold or config.angle_min_mass <= 0
                for config in self.configs.values()):
            raise ValueError('Angle comparison requires the checkpoint threshold and positive angle_min_mass')
        self.rows = {'ae_head': []}
        for label in self.configs:
            for name in ('rd_range_confidence', 'rd_smpl', 'rd_range_hybrid', 'rd_smpl_hybrid', 'rd_pred'):
                self.rows[self._key(name, label)] = []
            if angle_scorer is not None:
                self.rows[self._key('rd_angle_hybrid', label)] = []
        self.smpl_frames = 0

    @staticmethod
    def _key(name, label):
        return name if label == 'default' else f'{name}:{label}'

    @staticmethod
    def _metrics(points, velocity, reference, reference_velocity, anchors, radar, distance, measured, *,
                 ae_velocity=None, assignment=None, predicted=None, assigned=None):
        metrics = evaluate_xyzv_pair(points, velocity, reference, reference_velocity, anchors, radar,
                                     include_groups=False)
        metrics.update(_paired_velocity_metrics(distance, velocity, reference_velocity))
        valid = np.isfinite(velocity)
        xyzv = np.column_stack((points[valid], velocity[valid]))
        metrics.update(_rd_cell_metrics(backproject_gt_rd(xyzv, radar)['cells'], measured))
        if ae_velocity is not None:
            metrics.update(_same_point_control(distance, ae_velocity, velocity, reference_velocity))
        if assignment is not None:
            count = int(valid.sum())
            used_fast = int((np.abs(velocity[valid]) >= 1.).sum())
            shifted = int((assignment.range_bin_offset[valid] != 0).sum())
            fast_predicted = np.abs((predicted % RD_DOPPLER_BINS - RD_ZERO_DOPPLER) * VELOCITY_STEP) >= 1.
            metrics.update(unmatched_xyz_points=len(points) - count, unused_rd_cells=len(predicted) - count,
                           used_fast_rd_cells=used_fast, unused_fast_rd_cells=int(fast_predicted.sum()) - used_fast,
                           shifted_rd_matches=shifted, shifted_rd_match_fraction=shifted / count if count else None,
                           eligible_points=assignment.eligible_points,
                           affordable_points=assignment.affordable_points,
                           lsa_matched_points=assignment.matched_before_ambiguity,
                           ambiguous_rejected_points=assignment.ambiguous_rejected)
        if assigned is not None:
            metrics.update(rd_assigned_points=assigned)
        return metrics

    def _record_fast2(self, name, velocity, fast_v, nearby):
        points, hits = self.fast2.setdefault(name, np.zeros(2, dtype=np.int64))
        matched = joint_velocity_hits(nearby, fast_v, velocity)
        self.fast2[name][:] = points + len(fast_v), hits + matched.sum()

    def add(self, *, sequence, points, ae_velocity, reference, reference_velocity,
            anchors, surface_velocity, radar, probability, rd_gt, angle_mass=None):
        distance = cdist(reference, points)
        measured = np.flatnonzero(rd_gt)
        if angle_mass is not None:
            from .rd_flow_angle import candidate_fast_oracle

            fast = np.abs(reference_velocity) >= 2.
            fast_v, nearby = reference_velocity[fast], distance[fast] <= .05
            self._record_fast2('ae_head', ae_velocity, fast_v, nearby)
        self.smpl_frames += int(surface_velocity is not None)
        self.rows['ae_head'].append(dict(sequence=sequence, **self._metrics(
            points, ae_velocity, reference, reference_velocity, anchors, radar, distance, measured)))
        for label, config in self.configs.items():
            predicted = predicted_rd_cells(probability, config.threshold)
            self.rows[self._key('rd_pred', label)].append(
                dict(sequence=sequence, **_rd_cell_metrics(predicted, measured)))
            range_match = assign_rd_velocity(points, probability, radar, config=config)
            smpl_match = range_match if surface_velocity is None else assign_rd_velocity(
                points, probability, radar, anchors=anchors, surface_velocity=surface_velocity, config=config)
            assignments = [('rd_range_confidence', 'rd_range_hybrid', range_match),
                           ('rd_smpl', 'rd_smpl_hybrid', smpl_match)]
            if angle_mass is not None:
                angle_match = assign_rd_velocity(points, probability, radar, angle_mass=angle_mass, config=config)
                assignments.append((None, 'rd_angle_hybrid', angle_match))
                _, eligible = _range_eligibility(points, radar, predicted, config.range_radius_bins)
                self.oracle[label][0] += len(fast_v)
                self.oracle[label][1] += candidate_fast_oracle(nearby, fast_v, predicted, eligible)
            for name, hybrid, assignment in assignments:
                if name is not None:
                    self.rows[self._key(name, label)].append(dict(sequence=sequence, **self._metrics(
                        points, assignment.velocity_mps, reference, reference_velocity, anchors, radar, distance,
                        measured, ae_velocity=ae_velocity, assignment=assignment, predicted=predicted)))
                # Keep the AE velocity wherever the RD map could not be assigned, so the RD metrics
                # measure the assignment itself instead of the number of refused points.
                fallback = np.where(assignment.valid, assignment.velocity_mps, ae_velocity)
                metrics = self._metrics(
                    points, fallback, reference, reference_velocity, anchors, radar, distance, measured,
                    ae_velocity=ae_velocity if angle_mass is None else None, assigned=int(assignment.valid.sum()))
                if angle_mass is not None:
                    metrics.update(_same_point_control(distance, ae_velocity, assignment.velocity_mps, reference_velocity))
                    self._record_fast2(self._key(hybrid, label), fallback, fast_v, nearby)
                self.rows[self._key(hybrid, label)].append(dict(sequence=sequence, **metrics))

    def report(self):
        methods = {}
        for name, rows in self.rows.items():
            methods[name] = summarize(rows, metric_keys=tuple(k for k in rows[0] if k != 'sequence'))
            if name.startswith('rd_pred'):
                continue
            totals = {k: sum(row[k] for row in rows) for k in (
                'fast_gt_points', 'fast_joint_hits', 'fast_xyz_hits', 'generated_points', 'generated_valid_v_points')}
            for key, num, den in (
                ('fast_joint_recall_5cm', 'fast_joint_hits', 'fast_gt_points'),
                ('fast_gt_xyz_coverage_5cm', 'fast_xyz_hits', 'fast_gt_points'),
                ('generated_velocity_coverage', 'generated_valid_v_points', 'generated_points'),
            ):
                totals[key] = totals[num] / totals[den] if totals[den] else None
            if 'same_point_points' in rows[0]:
                control = {k: sum(row[k] for row in rows) for k in (
                    'same_point_points', 'same_point_ae_error_sum', 'same_point_method_error_sum',
                    'same_point_ae_sign_hits', 'same_point_method_sign_hits',
                    'same_point_ae_bin_hits', 'same_point_method_bin_hits')}
                totals.update(control)
                points = control['same_point_points']
                if points:
                    totals.update(same_point_ae_mae_mps=control['same_point_ae_error_sum'] / points,
                                  same_point_method_mae_mps=control['same_point_method_error_sum'] / points,
                                  same_point_ae_sign_accuracy=control['same_point_ae_sign_hits'] / points,
                                  same_point_method_sign_accuracy=control['same_point_method_sign_hits'] / points,
                                  same_point_ae_within_1_bin=control['same_point_ae_bin_hits'] / points,
                                  same_point_method_within_1_bin=control['same_point_method_bin_hits'] / points)
            methods[name]['point_pooled'] = totals
        result = dict(protocol='rd_flow_velocity_comparison_v2',
                      assignment={label: asdict(config) for label, config in self.configs.items()},
                      velocity_reference='raw', smpl_motion_frames=self.smpl_frames,
                      frames=len(self.rows['ae_head']), methods=methods)
        if self.angle_scorer is not None:
            result['protocol'] = 'rd_flow_velocity_comparison_v3'
            for name, (points, hits) in self.fast2.items():
                methods[name]['point_pooled']['fast2_joint_recall_5cm'] = float(hits / points) if points else None
            result['fast2_candidate_oracle'] = {
                label: dict(gt_points=points, hits=hits, recall=hits / points if points else None)
                for label, (points, hits) in self.oracle.items()}
        return result
