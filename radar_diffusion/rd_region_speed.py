"""Attribute measured RD returns to SMPL body parts and compare radial-speed windows."""

from __future__ import annotations

import numpy as np
import torch

from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_angle_parts import PART_NAMES, part_membership
from .rd_init import (RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER,
                      compute_vertex_velocity)
from .rd_speed_metrics import DEFAULT_SPEED_EDGES, ratio, speed_buckets


REGION_SPEED_PROTOCOL = 'rd_region_speed_attribution_v1'
DEFAULT_SCALES = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
DEFAULT_TOLERANCES = (0, 1, 5)
SPEED_HIST_STEP_MPS = 0.01
SPEED_HIST_MAX_MPS = 4.0
RATIO_HIST_STEP = 0.05
RATIO_HIST_MAX = 8.0
DISTANCE_HIST_STEP_M = 0.005
DISTANCE_HIST_MAX_M = 0.5
DISTANCE_MATCH_M = 0.15
DISTANCE_OFF_BODY_M = 0.30
RATIO_FLOOR_MPS = 0.05
QUANTILES = (0.5, 0.9, 0.99)
RATIO_QUANTILES = (0.25, 0.5, 0.75)

CAVEATS = (
    'Coverage matches each measured point to its nearest posed SMPL vertex and bins that vertex '
    'radial speed; it is not the first-hit RD_init cell recall and applies no visibility weighting.',
    'Scaled coverage is a GT-to-prediction coverage diagnostic only; it cannot measure the extra '
    'false candidates a per-part speed scale would add to RD_init.',
    'Part labels follow smpl_bone_parts_v3; points farther than 0.15 m from every bone are unmatched.',
    'Speed buckets use the GT RD cell-center radial speed, matching the Stage 1 speed-bucket protocol; '
    'absolute-speed quantiles use the measured per-point V.',
    'Histogram quantiles are interpolated inside fixed bins; values beyond the last edge are reported '
    'at that edge.',
)


def velocity_flavors(current_vertices, prev_neighbor, next_neighbor):
    """Central, forward-only and backward-only vertex velocities plus the stored spread."""
    central, spread = compute_vertex_velocity(current_vertices, prev_neighbor, next_neighbor)
    current = np.asarray(current_vertices, dtype=np.float64)
    forward = None
    backward = None
    if next_neighbor is not None:
        forward = (np.asarray(next_neighbor[1], dtype=np.float64) - current) / next_neighbor[0]
    if prev_neighbor is not None:
        backward = (current - np.asarray(prev_neighbor[1], dtype=np.float64)) / prev_neighbor[0]
    return dict(central=central, spread=spread, forward=forward, backward=backward)


def radial_unit(points, origin):
    """Unit direction from the radar to each point and its slant range."""
    delta = np.asarray(points, dtype=np.float64) - np.asarray(origin, dtype=np.float64).reshape(1, 3)
    slant = np.linalg.norm(delta, axis=1)
    return delta / np.maximum(slant[:, None], 1e-9), slant


def point_rd_bins(points, radial_velocity, origin, *, range_step=RANGE_STEP,
                  velocity_step=VELOCITY_STEP):
    """Per-point RD bins and in-grid mask, binning exactly like backproject_gt_rd."""
    _, slant = radial_unit(points, origin)
    r_bin = np.rint(slant / range_step).astype(np.int64)
    v_bin = np.rint(np.asarray(radial_velocity, dtype=np.float64) / velocity_step).astype(np.int64) + RD_ZERO_DOPPLER
    in_grid = (r_bin >= 0) & (r_bin < RD_RANGE_BINS) & (v_bin >= 0) & (v_bin < RD_DOPPLER_BINS)
    return r_bin, v_bin, in_grid


def dominant_radial(vr_forward, vr_backward):
    """Sign-preserving choice of the larger one-sided radial speed."""
    forward = np.asarray(vr_forward, dtype=np.float64)
    backward = np.asarray(vr_backward, dtype=np.float64)
    if forward.shape != backward.shape:
        raise ValueError('Forward and backward radial speeds must have the same shape')
    return np.where(np.abs(forward) >= np.abs(backward), forward, backward)


def part_labels(points, joints):
    """Hard body-part labels from the posed SMPL skeleton (smpl_bone_parts_v3)."""
    points = np.asarray(points, dtype=np.float64)
    joints = np.asarray(joints, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or joints.ndim != 2 or joints.shape[1] != 3:
        raise ValueError('Expected [N, 3] points and [J, 3] joints')
    if not len(points):
        return np.empty(0, dtype=np.int64)
    membership = part_membership(torch.as_tensor(points, dtype=torch.float32).reshape(1, -1, 3),
                                 torch.as_tensor(joints, dtype=torch.float32).reshape(1, -1, 3))
    return membership.argmax(-1).reshape(-1).to(torch.int64).numpy()


def nearest_vertex(points, vertices, block=256):
    """Index of the nearest posed vertex and its distance for every point."""
    points = np.asarray(points, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError('Expected [N, 3] points and [V, 3] vertices')
    if not len(points):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    vertex_square = np.einsum('ij,ij->i', vertices, vertices)
    index = np.empty(len(points), dtype=np.int64)
    distance = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), block):
        chunk = points[start:start + block]
        square = (np.einsum('ij,ij->i', chunk, chunk)[:, None] + vertex_square[None, :]
                  - 2.0 * (chunk @ vertices.T))
        nearest = np.argmin(square, axis=1)
        index[start:start + block] = nearest
        distance[start:start + block] = np.sqrt(np.maximum(square[np.arange(len(chunk)), nearest], 0.0))
    return index, distance


def histogram_edges(step, maximum):
    return np.arange(step, maximum + step * 0.5, step, dtype=np.float64)


def histogram_index(values, edges):
    return np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(values, dtype=np.float64),
                           side='right')


def quantile_from_counts(counts, edges, probability):
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        return None
    target = probability * total
    cumulative = np.cumsum(counts)
    index = min(int(np.searchsorted(cumulative, target, side='left')), len(counts) - 1)
    if index >= len(edges):
        return float(edges[-1])
    low = float(edges[index - 1]) if index > 0 else 0.0
    high = float(edges[index])
    previous = int(cumulative[index - 1]) if index > 0 else 0
    span = int(counts[index])
    fraction = (target - previous) / span if span else 0.0
    return float(low + min(max(fraction, 0.0), 1.0) * (high - low))


class RegionSpeedAccumulator:
    """Pooled per-part counts, coverage and histograms for one split or action."""

    def __init__(self, edges=DEFAULT_SPEED_EDGES, scales=DEFAULT_SCALES,
                 tolerances=DEFAULT_TOLERANCES):
        buckets = speed_buckets(edges)
        self.edges = tuple(float(x) for x in edges)
        self.partitions = tuple((name, bucket['lower_mps'], bucket['upper_mps'])
                                for name, bucket in buckets.items() if bucket['kind'] == 'partition')
        self.cumulative = tuple((name, bucket['lower_mps'])
                                for name, bucket in buckets.items() if bucket['kind'] == 'cumulative')
        self.scales = tuple(float(scale) for scale in scales)
        self.tolerances = tuple(int(tolerance) for tolerance in tolerances)
        if not self.scales or any(not np.isfinite(scale) or scale <= 0 for scale in self.scales):
            raise ValueError('Scales must be finite and positive')
        if not self.tolerances or any(tolerance < 0 for tolerance in self.tolerances):
            raise ValueError('Tolerances must be nonnegative')
        self.variant_names = (('central', 'dominant')
                              + tuple(f'dominant_x{scale:g}' for scale in self.scales))
        self.partition_lowers = np.asarray([lower for _, lower, _ in self.partitions], dtype=np.float64)
        parts, buckets_count = len(PART_NAMES), len(self.partitions)
        self.frames = 0
        self.frames_without_velocity = 0
        self.single_sided_frames = 0
        self.arm_gate_frames = 0
        self.raw_points = 0
        self.out_of_bounds_points = 0
        self.placeholder_rows = 0
        self.points = np.zeros(parts, dtype=np.int64)
        self.bucket_points = np.zeros((parts, buckets_count), dtype=np.int64)
        self.coverage = np.zeros((parts, buckets_count, len(self.variant_names), len(self.tolerances)),
                                 dtype=np.int64)
        self.sign_agree = np.zeros((parts, buckets_count), dtype=np.int64)
        self.dominant_ge_gt = np.zeros((parts, buckets_count), dtype=np.int64)
        self.speed_edges = histogram_edges(SPEED_HIST_STEP_MPS, SPEED_HIST_MAX_MPS)
        self.ratio_edges = histogram_edges(RATIO_HIST_STEP, RATIO_HIST_MAX)
        self.distance_edges = histogram_edges(DISTANCE_HIST_STEP_M, DISTANCE_HIST_MAX_M)
        self.hist = {field: np.zeros((parts, len(self.speed_edges) + 1), dtype=np.int64)
                     for field in ('gt_speed', 'vr_central', 'vr_forward', 'vr_backward',
                                   'vr_dominant', 'vr_spread')}
        self.distance_hist = np.zeros((parts, len(self.distance_edges) + 1), dtype=np.int64)
        self.distance_bucket_hist = np.zeros((parts, buckets_count, len(self.distance_edges) + 1),
                                             dtype=np.int64)
        self.ratio_hist = np.zeros((parts, buckets_count, len(self.ratio_edges) + 1), dtype=np.int64)

    def _shape(self):
        return len(PART_NAMES), len(self.partitions)

    def _histogram(self, labels, values, edges):
        width = len(edges) + 1
        index = histogram_index(values, edges)
        return np.bincount(labels * width + index,
                           minlength=len(PART_NAMES) * width).reshape(len(PART_NAMES), width)

    def update(self, frame):
        labels = np.asarray(frame['labels'], dtype=np.int64)
        if labels.size == 0:
            return
        if np.any(labels < 0) or np.any(labels >= len(PART_NAMES)):
            raise ValueError('Part labels are outside the known part range')
        bins = np.asarray(frame['gt_bins'], dtype=np.int64)
        if bins.shape != labels.shape:
            raise ValueError('Per-point arrays must share one length')
        gt_radial = np.asarray(frame['gt_radial'], dtype=np.float64)
        vr_dominant = np.asarray(frame['vr_dominant'], dtype=np.float64)
        speed = np.abs((bins - RD_ZERO_DOPPLER) * VELOCITY_STEP)
        bucket = np.clip(np.searchsorted(self.partition_lowers, speed, side='right') - 1,
                         0, len(self.partitions) - 1)
        key = labels * len(self.partitions) + bucket
        size = len(PART_NAMES) * len(self.partitions)
        shape = self._shape()
        self.points += np.bincount(labels, minlength=len(PART_NAMES))
        self.bucket_points += np.bincount(key, minlength=size).reshape(shape)
        self.sign_agree += np.bincount(
            key[np.sign(vr_dominant) == np.sign(gt_radial)], minlength=size).reshape(shape)
        self.dominant_ge_gt += np.bincount(
            key[np.abs(vr_dominant) >= np.abs(gt_radial)], minlength=size).reshape(shape)

        variants = [np.asarray(frame['vr_central'], dtype=np.float64), vr_dominant]
        variants += [vr_dominant * scale for scale in self.scales]
        for v, radial in enumerate(variants):
            predicted = np.rint(radial / VELOCITY_STEP).astype(np.int64) + RD_ZERO_DOPPLER
            inside = (predicted >= 0) & (predicted < RD_DOPPLER_BINS)
            delta = np.abs(bins - predicted)
            for t, tolerance in enumerate(self.tolerances):
                hit = inside & (delta <= tolerance)
                self.coverage[:, :, v, t] += np.bincount(key[hit], minlength=size).reshape(shape)

        for field, values in (('gt_speed', np.abs(gt_radial)),
                              ('vr_central', np.abs(frame['vr_central'])),
                              ('vr_forward', np.abs(frame['vr_forward'])),
                              ('vr_backward', np.abs(frame['vr_backward'])),
                              ('vr_dominant', np.abs(vr_dominant)),
                              ('vr_spread', np.abs(frame['vr_spread']))):
            self.hist[field] += self._histogram(labels, values, self.speed_edges)
        self.distance_hist += self._histogram(labels, np.asarray(frame['distance'], dtype=np.float64),
                                              self.distance_edges)
        distance = np.asarray(frame['distance'], dtype=np.float64)
        width = len(self.distance_edges) + 1
        self.distance_bucket_hist += np.bincount(
            key * width + histogram_index(distance, self.distance_edges),
            minlength=size * width).reshape(*shape, width)
        ratio_values = np.abs(gt_radial) / np.maximum(np.abs(vr_dominant), RATIO_FLOOR_MPS)
        width = len(self.ratio_edges) + 1
        self.ratio_hist += np.bincount(
            key * width + histogram_index(ratio_values, self.ratio_edges),
            minlength=size * width).reshape(*shape, width)

    def merge(self, other):
        for field in ('frames', 'frames_without_velocity', 'single_sided_frames', 'arm_gate_frames',
                      'raw_points', 'out_of_bounds_points', 'placeholder_rows'):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.points += other.points
        self.bucket_points += other.bucket_points
        self.coverage += other.coverage
        self.sign_agree += other.sign_agree
        self.dominant_ge_gt += other.dominant_ge_gt
        self.distance_hist += other.distance_hist
        self.distance_bucket_hist += other.distance_bucket_hist
        self.ratio_hist += other.ratio_hist
        for field, values in other.hist.items():
            self.hist[field] += values
        return self

    def _quantiles(self, counts, edges, probabilities=QUANTILES):
        return {f'p{int(round(q * 100))}': quantile_from_counts(counts, edges, q)
                for q in probabilities}

    def _distance_entry(self, counts):
        total = int(counts.sum())
        return dict(
            nearest_vertex_distance_m=self._quantiles(counts, self.distance_edges),
            over_15cm=ratio(int(counts[histogram_index(DISTANCE_MATCH_M, self.distance_edges):].sum()),
                            total),
            over_30cm=ratio(int(counts[histogram_index(DISTANCE_OFF_BODY_M, self.distance_edges):].sum()),
                            total))

    def _entry(self, part_points, points, bucket_total, sign, dominant, coverage, ratio_counts,
               distance_counts):
        return dict(
            gt_points=int(points),
            fraction_of_part=ratio(points, part_points),
            fraction_of_bucket=ratio(points, bucket_total),
            sign_agreement=ratio(sign, points),
            dominant_ge_gt=ratio(dominant, points),
            ratio_gt_over_dominant=self._quantiles(ratio_counts, self.ratio_edges, RATIO_QUANTILES),
            **self._distance_entry(distance_counts),
            coverage={variant: {f'tol{tolerance}': ratio(coverage[v, t], points)
                                for t, tolerance in enumerate(self.tolerances)}
                      for v, variant in enumerate(self.variant_names)})

    def _bucket_entry(self, part, indices):
        points = int(self.bucket_points[part, indices].sum())
        bucket_total = int(self.bucket_points[:, indices].sum())
        return self._entry(int(self.points[part]), points, bucket_total,
                           int(self.sign_agree[part, indices].sum()),
                           int(self.dominant_ge_gt[part, indices].sum()),
                           self.coverage[part, indices].sum(0),
                           self.ratio_hist[part, indices].sum(0),
                           self.distance_bucket_hist[part, indices].sum(0))

    def report(self, compact=False):
        total = int(self.points.sum())
        parts = {}
        for part, name in enumerate(PART_NAMES):
            buckets = {bucket_name: self._bucket_entry(part, [index])
                       for index, (bucket_name, _, _) in enumerate(self.partitions)}
            for bucket_name, lower in self.cumulative:
                indices = [index for index, (_, low, _) in enumerate(self.partitions)
                           if low >= lower - 1e-12]
                buckets[bucket_name] = self._bucket_entry(part, indices)
            entry = dict(
                gt_points=int(self.points[part]),
                gt_point_fraction=ratio(self.points[part], total),
                **self._distance_entry(self.distance_hist[part]),
                gt_abs_speed_mps=self._quantiles(self.hist['gt_speed'][part], self.speed_edges),
                smpl_abs_radial_mps={field: self._quantiles(self.hist[field][part], self.speed_edges)
                                     for field in ('vr_central', 'vr_forward', 'vr_backward',
                                                   'vr_dominant', 'vr_spread')},
                buckets=buckets)
            if compact:
                entry = dict(gt_points=entry['gt_points'], gt_point_fraction=entry['gt_point_fraction'],
                             buckets={key: dict(gt_points=value['gt_points'],
                                                fraction_of_bucket=value['fraction_of_bucket'],
                                                nearest_vertex_distance_m=value['nearest_vertex_distance_m'],
                                                over_15cm=value['over_15cm'],
                                                over_30cm=value['over_30cm'],
                                                coverage={variant: value['coverage'][variant]
                                                          for variant in ('central', 'dominant')},
                                                ratio_gt_over_dominant=value['ratio_gt_over_dominant'])
                                      for key, value in buckets.items()})
            parts[name] = entry
        return dict(
            frames=self.frames, frames_without_velocity=self.frames_without_velocity,
            single_sided_frames=self.single_sided_frames, arm_gate_frames=self.arm_gate_frames,
            raw_valid_points=self.raw_points, out_of_bounds_points=self.out_of_bounds_points,
            placeholder_rows=self.placeholder_rows, gt_points=total,
            unmatched_fraction=ratio(int(self.points[PART_NAMES.index('unmatched')]), total),
            parts=parts)

    def metadata(self):
        return dict(
            version=REGION_SPEED_PROTOCOL, edges_mps=list(self.edges),
            scales=list(self.scales), tolerances_bins=list(self.tolerances),
            variants=list(self.variant_names), part_names=list(PART_NAMES),
            speed_basis='absolute radial speed of the GT RD cell center for buckets; measured '
                        'per-point V for quantiles and sign agreement',
            variant_basis='central = current RD_init window; dominant = larger one-sided radial '
                          'speed with its sign; dominant_x<s> = dominant multiplied by a per-part scale',
            coverage_basis='fraction of in-grid measured points whose GT Doppler bin is matched by '
                           'the predicted bin of the nearest SMPL vertex within the tolerance',
            ratio_basis=f'|v_gt| / max(|v_dominant|, {RATIO_FLOOR_MPS:g} m/s), pooled per part and bucket',
            distance_basis='Distance from each measured point to its nearest posed SMPL vertex, '
                           f'pooled per part and bucket; over_15cm and over_30cm are the fractions '
                           f'beyond {DISTANCE_MATCH_M:g} m and {DISTANCE_OFF_BODY_M:g} m',
            histogram=dict(speed_step_mps=SPEED_HIST_STEP_MPS, speed_max_mps=SPEED_HIST_MAX_MPS,
                           ratio_step=RATIO_HIST_STEP, ratio_max=RATIO_HIST_MAX,
                           distance_step_m=DISTANCE_HIST_STEP_M, distance_max_m=DISTANCE_HIST_MAX_M),
            caveats=list(CAVEATS))
