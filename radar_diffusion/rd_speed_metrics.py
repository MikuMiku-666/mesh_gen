"""Descriptive radial-speed buckets for RD labels and detector outputs."""

from __future__ import annotations

import numpy as np

from .fmcw import VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER


SPEED_PROTOCOL = 'rd_radial_speed_buckets_v1'
DEFAULT_SPEED_EDGES = (0.2, 1.0, 2.0)
PROBABILITY_BINS = 4096


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def speed_buckets(edges=DEFAULT_SPEED_EDGES):
    edges = tuple(float(x) for x in edges)
    if (not edges or any(not np.isfinite(x) or x <= 0 for x in edges)
            or any(a >= b for a, b in zip(edges, edges[1:]))):
        raise ValueError('Speed edges must be finite, positive and strictly increasing')
    velocity = (np.arange(RD_DOPPLER_BINS) - RD_ZERO_DOPPLER) * VELOCITY_STEP
    buckets = {}
    for low, high in zip((0., *edges), (*edges, None)):
        label = f'{low:g}_{high:g}' if high is not None else f'{low:g}_plus'
        mask = np.abs(velocity) >= low
        if high is not None:
            mask &= np.abs(velocity) < high
        for direction, signed in (('abs', np.ones_like(mask)), ('negative', velocity < 0),
                                  ('positive', velocity > 0)):
            buckets[f'{direction}_{label}'] = dict(
                direction=direction, lower_mps=low, upper_mps=high,
                kind='partition' if direction == 'abs' else 'signed_subset', columns=mask & signed)
    buckets['zero'] = dict(direction='zero', lower_mps=0., upper_mps=0.,
                           kind='signed_subset', columns=velocity == 0)
    for edge in edges:
        buckets[f'abs_ge_{edge:g}'] = dict(direction='abs', lower_mps=edge, upper_mps=None,
                                         kind='cumulative', columns=np.abs(velocity) >= edge)
    return buckets


def bucket_metadata(bucket):
    columns = np.flatnonzero(bucket['columns'])
    return {k: v for k, v in bucket.items() if k != 'columns'} | dict(
        doppler_bins=columns.tolist(), grid_cells_per_frame=int(len(columns) * RD_RANGE_BINS))


def speed_metadata(edges):
    return dict(version=SPEED_PROTOCOL, edges_mps=list(edges),
                speed_basis='absolute radial velocity of RD cell center, in m/s',
                interval='lower inclusive, upper exclusive; final interval is unbounded',
                sign='negative: approaching radar; positive: receding; zero reported separately',
                aggregation='Only kind=partition buckets form a disjoint absolute-speed partition; '
                            'signed subsets and cumulative buckets overlap it',
                velocity_step_mps=VELOCITY_STEP)


def gt_speed_distribution(cell_columns, point_columns, edges=DEFAULT_SPEED_EDGES):
    """Summarize [frames, Doppler] counts, including empty frames in count means."""
    cells = np.asarray(cell_columns, dtype=np.int64)
    points = np.asarray(point_columns, dtype=np.int64)
    if (cells.ndim != 2 or cells.shape[1] != RD_DOPPLER_BINS or points.shape != cells.shape
            or np.any(cells < 0) or np.any(points < cells)
            or np.any((points > 0) & (cells == 0))):
        raise ValueError('Expected nonnegative frame/column counts with points >= occupied cells')
    frames = len(cells)
    total_cells, total_points = int(cells.sum()), int(points.sum())
    buckets = {}
    for name, bucket in speed_buckets(edges).items():
        c = cells[:, bucket['columns']].sum(-1)
        p = points[:, bucket['columns']].sum(-1)
        buckets[name] = bucket_metadata(bucket) | dict(
            gt_cells=int(c.sum()), gt_points=int(p.sum()), frames_with_points=int((p > 0).sum()),
            gt_cell_fraction=ratio(c.sum(), total_cells), gt_point_fraction=ratio(p.sum(), total_points),
            mean_gt_cells=ratio(c.sum(), frames), mean_gt_points=ratio(p.sum(), frames),
            frame_presence_fraction=ratio((p > 0).sum(), frames))
    return dict(frames=frames, gt_cells=total_cells, gt_points=total_points, buckets=buckets)


def aggregate_gt_speed(reports):
    """Pool counts and separately average each sequence's pooled fractions."""
    if not reports:
        raise ValueError('No sequences available for speed analysis')
    frames = sum(x['frames'] for x in reports)
    cells = sum(x['gt_cells'] for x in reports)
    points = sum(x['gt_points'] for x in reports)
    buckets, macro = {}, {}
    for name, first in reports[0]['buckets'].items():
        rows = [x['buckets'][name] for x in reports]
        c, p, present = (sum(x[k] for x in rows) for k in ('gt_cells', 'gt_points', 'frames_with_points'))
        meta = {k: v for k, v in first.items() if k in (
            'direction', 'lower_mps', 'upper_mps', 'kind', 'doppler_bins', 'grid_cells_per_frame')}
        buckets[name] = meta | dict(gt_cells=c, gt_points=p, frames_with_points=present,
                                    gt_cell_fraction=ratio(c, cells), gt_point_fraction=ratio(p, points),
                                    mean_gt_cells=ratio(c, frames), mean_gt_points=ratio(p, frames),
                                    frame_presence_fraction=ratio(present, frames))
        macro[name] = {}
        for key in ('gt_cell_fraction', 'gt_point_fraction', 'mean_gt_cells', 'mean_gt_points',
                    'frame_presence_fraction'):
            valid = [x[key] for x in rows if x[key] is not None]
            macro[name][key] = dict(mean=float(np.mean(valid)) if valid else None, sequences=len(valid))
    return dict(sequences=len(reports), pooled=dict(frames=frames, gt_cells=cells, gt_points=points,
                                                   buckets=buckets), sequence_macro=macro)


def average_precision_from_hist(pos_hist, neg_hist):
    total_pos = float(pos_hist.sum())
    if total_pos <= 0:
        return None
    pos_desc = pos_hist[::-1].astype(np.float64)
    neg_desc = neg_hist[::-1].astype(np.float64)
    cum_tp = np.cumsum(pos_desc)
    precision = cum_tp / np.maximum(cum_tp + np.cumsum(neg_desc), 1e-12)
    delta_recall = pos_desc / total_pos
    return float(np.sum(precision * delta_recall))


class SpeedDetectionMetrics:
    """Streaming cell-weighted diagnostics; does not change selection or losses."""

    def __init__(self, edges, *, min_pos_norm=32., focal_gamma=0.):
        self.edges = tuple(edges)
        self.buckets = speed_buckets(self.edges)
        self.min_pos_norm, self.focal_gamma = min_pos_norm, focal_gamma
        self.frames = self.total_gt = 0
        self.total_bce = 0.
        self.stats = {name: dict(gt=0, probability_sum=0., expected=0., count_abs_error=0.,
                                 positive_bce=0., negative_bce=0.,
                                 pos_hist=np.zeros(PROBABILITY_BINS, dtype=np.int64),
                                 neg_hist=np.zeros(PROBABILITY_BINS, dtype=np.int64), detections={})
                      for name in self.buckets}

    def update_probabilities(self, probs, logits, gt, *, bce_map=None):
        probs, gt = np.asarray(probs), np.asarray(gt, dtype=bool)
        self.frames += len(gt)
        self.total_gt += int(gt.sum())
        # Use the native BCE/focal map when provided: recomputing in float64 can
        # differ from float32 training on the many near-zero negative terms.
        if bce_map is not None:
            bce = np.array(bce_map, dtype=np.float64, copy=True)
        else:
            logits = np.asarray(logits, dtype=np.float64)
            bce = np.logaddexp(0., logits) - logits * gt
            if self.focal_gamma > 0:
                p_t = np.where(gt, probs, 1. - probs)
                bce *= np.maximum(1. - p_t, 0.) ** self.focal_gamma
        bce /= np.maximum(gt.sum((1, 2)), self.min_pos_norm)[:, None, None]
        self.total_bce += float(bce.sum())
        bin_ids = np.clip((probs * PROBABILITY_BINS).astype(np.int64), 0, PROBABILITY_BINS - 1)
        for name, bucket in self.buckets.items():
            col, st = bucket['columns'], self.stats[name]
            p, g, b, ids = probs[:, :, col], gt[:, :, col], bce[:, :, col], bin_ids[:, :, col]
            gt_count, pred_count = g.sum((1, 2)), p.sum((1, 2), dtype=np.float64)
            st['gt'] += int(gt_count.sum())
            st['probability_sum'] += float(p[g].sum(dtype=np.float64))
            st['expected'] += float(pred_count.sum())
            st['count_abs_error'] += float(np.abs(pred_count - gt_count).sum())
            st['positive_bce'] += float(b[g].sum())
            st['negative_bce'] += float(b[~g].sum())
            st['pos_hist'] += np.bincount(ids[g], minlength=PROBABILITY_BINS)
            st['neg_hist'] += np.bincount(ids[~g], minlength=PROBABILITY_BINS)

    def update_mask(self, key, pred, gt, gt_dilated, pred_dilated):
        # Dilate the whole map BEFORE bucketing: a neighboring hit may cross a speed edge.
        arrays = [np.asarray(x, dtype=bool) for x in (pred, gt, gt_dilated, pred_dilated)]
        pred, gt, gt_dilated, pred_dilated = arrays
        maps = (pred & gt, pred & ~gt, ~pred & gt, pred & gt_dilated, pred, gt & pred_dilated)
        columns = np.stack([x.sum((0, 1)) for x in maps])
        for name, bucket in self.buckets.items():
            dest = self.stats[name]['detections'].setdefault(key, np.zeros(6, dtype=np.int64))
            dest += columns[:, bucket['columns']].sum(-1)

    def _detection(self, stats, gt):
        tp, fp, fn, pred_near, predicted, gt_near = (int(x) for x in stats)
        precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
        return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                    f1=ratio(2 * tp, 2 * tp + fp + fn), mean_predicted_cells=ratio(predicted, self.frames),
                    mean_count_bias=ratio(predicted - gt, self.frames),
                    tol1_precision=ratio(pred_near, predicted), tol1_recall=ratio(gt_near, gt))

    def report(self, selected_threshold, thresholds):
        buckets = {}
        for name, bucket in self.buckets.items():
            st = self.stats[name]
            histogram = st['pos_hist']
            quantiles = {}
            for label, q in (('p10', .1), ('p50', .5), ('p90', .9)):
                index = int(np.searchsorted(np.cumsum(histogram), max(1, int(np.ceil(q * st['gt'])))))
                quantiles[label] = (min(index / PROBABILITY_BINS, 1.) if st['gt'] else None)
            sweep = {format(t, '.12g'): self._detection(st['detections'][t], st['gt']) for t in thresholds}
            positive, negative = st['positive_bce'], st['negative_bce']
            buckets[name] = bucket_metadata(bucket) | dict(
                gt_cells=st['gt'], gt_cell_fraction=ratio(st['gt'], self.total_gt),
                mean_gt_cells=ratio(st['gt'], self.frames),
                mean_expected_cells=ratio(st['expected'], self.frames),
                expected_count_bias=ratio(st['expected'] - st['gt'], self.frames),
                expected_count_mae=ratio(st['count_abs_error'], self.frames),
                gt_probability=dict(mean=ratio(st['probability_sum'], st['gt']), **quantiles),
                ap=average_precision_from_hist(st['pos_hist'], st['neg_hist']),
                bce_norm=dict(positive=ratio(positive, self.frames), negative=ratio(negative, self.frames),
                              total=ratio(positive + negative, self.frames),
                              fraction_of_global=ratio(positive + negative, self.total_bce)),
                at_selected_threshold=sweep[format(selected_threshold, '.12g')], threshold_sweep=sweep,
                adaptive_expected_topk=self._detection(st['detections']['topk'], st['gt']),
                rd_init_direct_baseline=self._detection(st['detections']['init'], st['gt']))
        return speed_metadata(self.edges) | dict(
            evaluated_frames=self.frames, gt_cells=self.total_gt, buckets=buckets,
            count_basis='binary occupied RD cells, not raw point multiplicity',
            probability_quantile_resolution=1. / PROBABILITY_BINS,
            metric_aggregation='pooled frame-cells; not sequence macro',
            tolerance='Chebyshev +/-1 bin coverage, not one-to-one matching; neighbors may cross bucket edges',
            bce_basis='BCE including configured focal factor and per-frame max(GT cells, min_pos_norm); '
                      'Dice and count terms are not decomposed',
            selected_threshold=selected_threshold)
