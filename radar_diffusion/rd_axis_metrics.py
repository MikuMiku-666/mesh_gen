"""GT-conditioned range/Doppler coverage, without assuming point correspondence."""

from __future__ import annotations

import numpy as np

from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER
from .rd_speed_metrics import DEFAULT_SPEED_EDGES, bucket_metadata, ratio, speed_buckets


AXIS_RADII = (0, 1, 2, 3, 5, 10, None)
DISTANCE_NAMES = ('range_any_doppler', 'doppler_any_range',
                  'range_given_doppler_1', 'doppler_given_range_1')
FAILURE_NAMES = ('joint_within_1', 'range_support_only', 'doppler_support_only',
                 'both_axes_supported_but_not_joint', 'neither_axis_supported')


def _rectangle_count(prefix, batch, row, col, range_radius, doppler_radius):
    """Integral-image rectangle queries, with clipping rather than edge wrapping."""
    r = RD_RANGE_BINS if range_radius is None else range_radius
    v = RD_DOPPLER_BINS if doppler_radius is None else doppler_radius
    r0, r1 = np.maximum(row - r, 0), np.minimum(row + r + 1, RD_RANGE_BINS)
    v0, v1 = np.maximum(col - v, 0), np.minimum(col + v + 1, RD_DOPPLER_BINS)
    return prefix[batch, r1, v1] - prefix[batch, r0, v1] - prefix[batch, r1, v0] + prefix[batch, r0, v0]


def _minimum_axis_distance(prefix, batch, row, col, *, range_axis, other_radius):
    """Nearest bin distance; sentinel 128 denotes no candidate under the other-axis constraint."""
    def count(radius):
        return _rectangle_count(prefix, batch, row, col,
                                radius if range_axis else other_radius,
                                other_radius if range_axis else radius)
    available = count(None) > 0
    lo = np.full(len(row), -1, dtype=np.int64)
    hi = np.full(len(row), 128, dtype=np.int64)
    # 129 possible distances (0..127 plus the no-candidate sentinel).
    for _ in range(8):
        mid = (lo + hi) // 2
        found = count(mid) > 0
        hi = np.where(found, mid, hi)
        lo = np.where(found, lo, mid)
    return np.where(available, hi, 128)


class RDAxisCoverage:
    def __init__(self, edges=DEFAULT_SPEED_EDGES):
        self.buckets = {'all': dict(direction='abs', lower_mps=0., upper_mps=None, kind='all',
                                    columns=np.ones(RD_DOPPLER_BINS, dtype=bool))} | speed_buckets(edges)
        self.frames = 0
        self.stats = {name: dict(gt=0, hits=np.zeros((len(AXIS_RADII), len(AXIS_RADII)), dtype=np.int64),
                                 failures=np.zeros(len(FAILURE_NAMES), dtype=np.int64),
                                 fast_range_hits=np.zeros(2, dtype=np.int64),
                                 distances={key: np.zeros(129, dtype=np.int64) for key in DISTANCE_NAMES})
                      for name in self.buckets}

    def update(self, pred, gt):
        pred, gt = np.asarray(pred, dtype=bool), np.asarray(gt, dtype=bool)
        if pred.shape != gt.shape or gt.ndim != 3 or gt.shape[1:] != (RD_RANGE_BINS, RD_DOPPLER_BINS):
            raise ValueError('Expected aligned [frames, range, Doppler] binary maps')
        self.frames += len(gt)
        b, row, col = np.nonzero(gt)
        if not len(row):
            return
        prefix = np.pad(pred.astype(np.int32), ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)
        hits = np.stack([np.stack([_rectangle_count(prefix, b, row, col, r, v) > 0
                                  for v in AXIS_RADII], axis=-1) for r in AXIS_RADII], axis=-2)
        joint, r_support, v_support = hits[:, 1, 1], hits[:, 1, -1], hits[:, -1, 1]
        failures = np.stack((joint, r_support & ~v_support, ~r_support & v_support,
                             r_support & v_support & ~joint, ~r_support & ~v_support), axis=-1)
        distances = {
            'range_any_doppler': _minimum_axis_distance(prefix, b, row, col, range_axis=True, other_radius=None),
            'doppler_any_range': _minimum_axis_distance(prefix, b, row, col, range_axis=False, other_radius=None),
            'range_given_doppler_1': _minimum_axis_distance(prefix, b, row, col, range_axis=True, other_radius=1),
            'doppler_given_range_1': _minimum_axis_distance(prefix, b, row, col, range_axis=False, other_radius=1),
        }
        velocity = np.abs((np.arange(RD_DOPPLER_BINS) - RD_ZERO_DOPPLER) * VELOCITY_STEP)
        fast_range = []
        for cutoff in (1., 2.):
            rows = pred[:, :, velocity >= cutoff].any(-1)
            row_prefix = np.pad(rows.astype(np.int32), ((0, 0), (1, 0))).cumsum(-1)
            fast_range.append(row_prefix[b, np.minimum(row + 2, RD_RANGE_BINS)]
                              - row_prefix[b, np.maximum(row - 1, 0)] > 0)
        fast_range = np.stack(fast_range, axis=-1)
        for name, bucket in self.buckets.items():
            use, st = bucket['columns'][col], self.stats[name]
            st['gt'] += int(use.sum())
            st['hits'] += hits[use].sum(0)
            st['failures'] += failures[use].sum(0)
            st['fast_range_hits'] += fast_range[use].sum(0)
            for key, values in distances.items():
                st['distances'][key] += np.bincount(values[use], minlength=129)

    def report(self, threshold):
        buckets = {}
        for name, bucket in self.buckets.items():
            st, distances = self.stats[name], {}
            for key, histogram in st['distances'].items():
                count = int(histogram[:128].sum())
                unit = RANGE_STEP if key.startswith('range') else VELOCITY_STEP
                quantiles = {}
                for label, q in (('p50', .5), ('p90', .9)):
                    value = int(np.searchsorted(np.cumsum(histogram[:128]), max(1, int(np.ceil(q * count)))))
                    quantiles[label + '_bins'] = value if count else None
                    quantiles[label + '_physical'] = value * unit if count else None
                distances[key] = dict(candidate_gt_cells=count, no_candidate_gt_cells=int(histogram[128]),
                                       candidate_fraction=ratio(count, st['gt']),
                                       mean_bins=ratio(np.dot(np.arange(128), histogram[:128]), count),
                                       unit='m' if key.startswith('range') else 'm/s', **quantiles)
            buckets[name] = bucket_metadata(bucket) | dict(
                gt_cells=st['gt'],
                recall_grid=(st['hits'] / st['gt']).tolist() if st['gt'] else [[None] * len(AXIS_RADII) for _ in AXIS_RADII],
                hit_counts=st['hits'].tolist(),
                failure_partition={key: dict(gt_cells=int(n), fraction=ratio(n, st['gt']))
                                   for key, n in zip(FAILURE_NAMES, st['failures'])},
                range_1_support_from_fast_predictions={str(int(cutoff)): ratio(n, st['gt'])
                                                       for cutoff, n in zip((1., 2.), st['fast_range_hits'])},
                nearest_axis_distances=distances)
        return dict(version='rd_gt_axis_coverage_v1', threshold=threshold, evaluated_frames=self.frames,
                    range_radii_bins=list(AXIS_RADII), doppler_radii_bins=list(AXIS_RADII),
                    range_step_m=RANGE_STEP, velocity_step_mps=VELOCITY_STEP, buckets=buckets,
                    protocol='Each GT cell queries same-frame selected predictions; buckets depend on GT velocity. '
                             'A hit requires ONE prediction satisfying BOTH tolerances. Null radius means unconstrained.',
                    limitation='Coverage is not one-to-one matching or scatterer identity. Unconstrained range support '
                               'may come from slow body returns; axis distance quantiles exclude and count missing candidates. '
                               'Range is slant distance, not full XYZ position.',
                    aggregation='Pooled GT cells; no independent alignment and no sequence macro')
