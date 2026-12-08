"""Probability calibration, mass decomposition, broadband-row split, and decoding comparison
for Stage 1 RD detectors (Diagnostic B).
"""

from __future__ import annotations

import math

import numpy as np

from .fmcw import VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER
from .rd_speed_metrics import DEFAULT_SPEED_EDGES, PROBABILITY_BINS, ratio, speed_buckets


CALIBRATION_PROTOCOL = 'rd_speed_calibration_v1'
PROB_BIN_EDGES = (0.01, 0.05, 0.10, 0.25, 0.50)
PROB_BIN_LABELS = (
    'p_0_0.01',
    'p_0.01_0.05',
    'p_0.05_0.10',
    'p_0.10_0.25',
    'p_0.25_0.50',
    'p_0.50_1.00',
)
MASS_REGION_NAMES = ('on_gt', 'on_gt_tol1_non_gt', 'on_fast_gt_row_other', 'on_background')
ROW_REGIME_NAMES = ('narrowband', 'broadband_unipolar', 'broadband_bipolar')
DEFAULT_BROADBAND_MIN_VBINS = 10
DEFAULT_PRIMARY_THRESHOLD = 0.25

DECODER_NAMES = (
    'thresh_0.30',
    'thresh_0.25',
    'thresh_0.15',
    'thresh_0.10',
    'adaptive_topk',
    'hybrid_slow025_fast_thresh010',
    'bernoulli_raw',
    'bernoulli_floor_0.02',
    'bernoulli_floor_0.05',
    'hybrid_slow025_fast_bern005',
)

CAVEATS = (
    'Expected cell counts sum probabilities across all cells in a speed bucket; compare the '
    'per-probability-bin mass decomposition to separate signal on GT rows from diffuse background mass.',
    'Bernoulli decoding draws independent per-cell samples from calibrated marginal probabilities '
    'with a fixed RNG seed; it preserves expected counts and marginal speed distributions but '
    'trades exact per-frame precision/F1 when per-cell probabilities are low.',
    'Row regimes partition |v|>=fast_mps GT cells by the GT high-speed Doppler occupancy in their '
    'own r_bin +/- 1 band: narrowband (<broadband_min_vbins fast v-bins), broadband_unipolar '
    '(>=broadband_min_vbins fast v-bins, single sign), and broadband_bipolar '
    '(>=broadband_min_vbins fast v-bins with both positive and negative fast GT cells).',
)


def _dilate_1bin_np(mask: np.ndarray) -> np.ndarray:
    """Chebyshev 1-bin dilation on [B, H, W] boolean arrays."""
    mask = np.asarray(mask, dtype=bool)
    padded = np.pad(mask, ((0, 0), (1, 1), (1, 1)), mode='constant', constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dr in range(3):
        for dv in range(3):
            out |= padded[:, dr:dr + mask.shape[1], dv:dv + mask.shape[2]]
    return out


def _dilate_rows_1bin_np(row_mask: np.ndarray) -> np.ndarray:
    """1-bin range-row dilation on [B, H] boolean arrays."""
    padded = np.pad(row_mask, ((0, 0), (1, 1)), mode='constant', constant_values=False)
    return padded[:, :-2] | padded[:, 1:-1] | padded[:, 2:]


def _dilate_axis_np(mask: np.ndarray, *, r_tol: int, v_tol: int) -> np.ndarray:
    """Rectangular dilation (+/-r_tol in range, +/-v_tol in Doppler) on [B, H, W] boolean arrays."""
    mask = np.asarray(mask, dtype=bool)
    h, w = mask.shape[1], mask.shape[2]
    if r_tol > 0:
        cs = np.zeros((mask.shape[0], h + 1, w), dtype=np.int32)
        cs[:, 1:, :] = np.cumsum(mask, axis=1)
        r_idx = np.arange(h)
        lo = np.maximum(0, r_idx - r_tol)
        hi = np.minimum(h, r_idx + r_tol + 1)
        mask = (cs[:, hi, :] - cs[:, lo, :]) > 0
    if v_tol > 0:
        cs = np.zeros((mask.shape[0], h, w + 1), dtype=np.int32)
        cs[:, :, 1:] = np.cumsum(mask, axis=2)
        v_idx = np.arange(w)
        lo = np.maximum(0, v_idx - v_tol)
        hi = np.minimum(w, v_idx + v_tol + 1)
        mask = (cs[:, :, hi] - cs[:, :, lo]) > 0
    return mask


def _prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    prec = ratio(tp, tp + fp)
    rec = ratio(tp, tp + fn)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (
        0.0 if (tp + fp + fn) > 0 else None
    )
    return dict(precision=prec, recall=rec, f1=f1)


def _quantiles_from_prob_hist(hist: np.ndarray, probs=(0.10, 0.25, 0.50, 0.75, 0.90)) -> dict[str, float | None]:
    total = int(hist.sum())
    if total == 0:
        return {f'p{int(round(q * 100))}': None for q in probs}
    cumulative = np.cumsum(hist)
    out = {}
    for q in probs:
        idx = int(np.searchsorted(cumulative, max(1, int(math.ceil(q * total)))))
        out[f'p{int(round(q * 100))}'] = min(idx / PROBABILITY_BINS, 1.0)
    return out


def _adaptive_topk_mask(probs: np.ndarray) -> np.ndarray:
    """Per-frame adaptive Top-K matching rounded expected cell count."""
    n, h, w = probs.shape
    flat = probs.reshape(n, h * w)
    k_each = np.clip(np.rint(flat.sum(axis=1)).astype(np.int64), 0, h * w)
    mask = np.zeros_like(flat, dtype=bool)
    k_max = int(k_each.max()) if n else 0
    if k_max > 0:
        part_idx = np.argpartition(flat, h * w - k_max, axis=1)[:, h * w - k_max:]
        part_vals = np.take_along_axis(flat, part_idx, axis=1)
        order = np.argsort(-part_vals, axis=1)
        top_idx = np.take_along_axis(part_idx, order, axis=1)
        for i in range(n):
            k = int(k_each[i])
            if k > 0:
                mask[i, top_idx[i, :k]] = True
    return mask.reshape(n, h, w)


class SpeedCalibrationAccumulator:
    """Streaming probability calibration, broadband-row, and decoder comparison diagnostics."""

    def __init__(
        self,
        edges: tuple[float, ...] = DEFAULT_SPEED_EDGES,
        *,
        primary_threshold: float = DEFAULT_PRIMARY_THRESHOLD,
        broadband_min_vbins: int = DEFAULT_BROADBAND_MIN_VBINS,
        seed: int = 20261208,
    ):
        self.edges = tuple(float(x) for x in edges)
        self.primary_threshold = float(primary_threshold)
        self.broadband_min_vbins = int(broadband_min_vbins)
        self.seed = int(seed)
        if not (0.0 < self.primary_threshold < 1.0):
            raise ValueError('primary_threshold must lie in (0, 1)')
        if self.broadband_min_vbins < 1:
            raise ValueError('broadband_min_vbins must be >= 1')

        raw_buckets = speed_buckets(self.edges)
        self.fast_mps = float(max(self.edges))
        self.bucket_columns: dict[str, np.ndarray] = {'global': np.ones(RD_DOPPLER_BINS, dtype=bool)}
        self.bucket_meta: dict[str, dict] = {
            'global': dict(kind='global', lower_mps=0.0, upper_mps=None,
                           grid_cells_per_frame=RD_RANGE_BINS * RD_DOPPLER_BINS)
        }
        partition_names: list[str] = []
        for name, info in raw_buckets.items():
            if info['kind'] in ('partition', 'cumulative'):
                cols = np.asarray(info['columns'], dtype=bool)
                self.bucket_columns[name] = cols
                self.bucket_meta[name] = dict(
                    kind=info['kind'],
                    lower_mps=info['lower_mps'],
                    upper_mps=info['upper_mps'],
                    grid_cells_per_frame=int(cols.sum()) * RD_RANGE_BINS,
                )
                if info['kind'] == 'partition':
                    partition_names.append(name)

        self.bucket_names = tuple(self.bucket_columns.keys())
        self.partition_names = tuple(partition_names)

        # Map each bucket to its exact disjoint union of partition buckets.
        self.bucket_parts: dict[str, tuple[str, ...]] = {}
        for name in self.bucket_names:
            cols = self.bucket_columns[name]
            parts = tuple(p for p in self.partition_names if np.all(cols[self.bucket_columns[p]]))
            reconstructed = np.zeros(RD_DOPPLER_BINS, dtype=bool)
            for p in parts:
                reconstructed |= self.bucket_columns[p]
            if not np.array_equal(reconstructed, cols):
                raise RuntimeError(f'Bucket {name!r} is not an exact union of partition buckets')
            self.bucket_parts[name] = parts

        v_axis = (np.arange(RD_DOPPLER_BINS, dtype=np.float64) - RD_ZERO_DOPPLER) * VELOCITY_STEP
        self.v_axis = v_axis
        self.fast_cols = np.abs(v_axis) >= self.fast_mps
        self.fast_pos_cols = v_axis >= self.fast_mps
        self.fast_neg_cols = v_axis <= -self.fast_mps
        self.ge1_cols = np.abs(v_axis) >= 1.0
        self.neg_sign_cols = v_axis < -0.2
        self.stat_sign_cols = np.abs(v_axis) <= 0.2
        self.pos_sign_cols = v_axis > 0.2

        self.rng = np.random.default_rng(self.seed)
        self.frames = 0
        self.frames_with_gt = 0
        self.prob_edges = np.asarray(PROB_BIN_EDGES, dtype=np.float64)
        n_pbins = len(PROB_BIN_LABELS)
        n_regions = len(MASS_REGION_NAMES)

        # Per-partition-bucket cell-level calibration & probability-mass accumulators.
        self.part_gt = {name: 0 for name in self.partition_names}
        self.part_expected = {name: 0.0 for name in self.partition_names}
        self.part_gt_prob_sum = {name: 0.0 for name in self.partition_names}
        self.part_gt_hist = {name: np.zeros(PROBABILITY_BINS, dtype=np.int64) for name in self.partition_names}
        self.part_pbin_cells = {name: np.zeros(n_pbins, dtype=np.int64) for name in self.partition_names}
        self.part_pbin_mass = {name: np.zeros(n_pbins, dtype=np.float64) for name in self.partition_names}
        self.part_pbin_gt = {name: np.zeros(n_pbins, dtype=np.int64) for name in self.partition_names}
        self.part_pbin_region_mass = {
            name: np.zeros((n_pbins, n_regions), dtype=np.float64) for name in self.partition_names
        }
        self.part_pbin_region_cells = {
            name: np.zeros((n_pbins, n_regions), dtype=np.int64) for name in self.partition_names
        }
        # Frame-level expected-count AE must be tracked per bucket (non-additive across union).
        self.bucket_count_ae = {name: 0.0 for name in self.bucket_names}

        # Row-regime breakdown for |v| >= fast_mps GT cells and active fast rows.
        self.regime_gt_cells = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_gt_prob_sum = {r: 0.0 for r in ROW_REGIME_NAMES}
        self.regime_gt_hist = {r: np.zeros(PROBABILITY_BINS, dtype=np.int64) for r in ROW_REGIME_NAMES}
        self.regime_hit_exact = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_hit_tol1 = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_hit_r1_v5 = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_hit_r1_vfast = {r: 0 for r in ROW_REGIME_NAMES}
        # Row-level expected vs GT counts (counted once per active (frame, r_bin) with >=1 fast GT cell).
        self.regime_active_rows = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_row_gt_fast = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_row_exp_fast = {r: 0.0 for r in ROW_REGIME_NAMES}
        self.regime_row_exp_fast_above005 = {r: 0.0 for r in ROW_REGIME_NAMES}
        self.regime_row_pred_primary_fast = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_row_pred010_fast = {r: 0 for r in ROW_REGIME_NAMES}
        self.regime_row_bern005_fast = {r: 0 for r in ROW_REGIME_NAMES}

        # Decoder comparison accumulators.
        # Per decoder x bucket: [tp, fp, fn, pred_near_gt, pred_total, gt_near_pred]
        self.dec_bucket = {
            dec: {name: np.zeros(6, dtype=np.int64) for name in self.bucket_names}
            for dec in DECODER_NAMES
        }
        self.dec_bucket_ae = {
            dec: {name: 0.0 for name in self.bucket_names}
            for dec in DECODER_NAMES
        }
        # Per-frame discrete marginal TVs (on non-empty GT frames).
        self.dec_range_tv_sum = {dec: 0.0 for dec in DECODER_NAMES}
        self.dec_doppler_tv_sum = {dec: 0.0 for dec in DECODER_NAMES}
        self.dec_sign_tv_sum = {dec: 0.0 for dec in DECODER_NAMES}
        self.dec_empty_match = {dec: 0 for dec in DECODER_NAMES}

    def update(self, probs: np.ndarray, gt_mask: np.ndarray) -> None:
        probs = np.asarray(probs, dtype=np.float32)
        gt = np.asarray(gt_mask, dtype=bool)
        if probs.ndim != 3 or probs.shape != gt.shape or probs.shape[1:] != (RD_RANGE_BINS, RD_DOPPLER_BINS):
            raise ValueError('Expected [N, 128, 128] probs and gt_mask')
        n = probs.shape[0]
        if n == 0:
            return
        self.frames += n
        probs64 = probs.astype(np.float64)
        gt_dil = _dilate_1bin_np(gt)
        prob_bin_id = np.digitize(probs, self.prob_edges, right=False)  # 0..5
        fine_bin_id = np.clip((probs * PROBABILITY_BINS).astype(np.int64), 0, PROBABILITY_BINS - 1)

        # Build fast-GT row support mask: [N, H] indicating r_bin +/- 1 contains any |v| >= fast_mps GT.
        fast_gt = gt & self.fast_cols[None, None, :]
        fast_gt_rows = fast_gt.any(axis=2)  # [N, H]
        fast_gt_rows_dil = _dilate_rows_1bin_np(fast_gt_rows)  # [N, H]

        # Region ids per cell: 0=on_gt, 1=on_gt_tol1_non_gt, 2=on_fast_gt_row_other, 3=on_background
        region_id = np.full(gt.shape, 3, dtype=np.int64)
        region_id[fast_gt_rows_dil[:, :, None] & np.ones((1, 1, RD_DOPPLER_BINS), dtype=bool)] = 2
        region_id[gt_dil & ~gt] = 1
        region_id[gt] = 0

        n_pbins = len(PROB_BIN_LABELS)
        n_regions = len(MASS_REGION_NAMES)

        # 1. Per-partition-bucket calibration & probability-mass decomposition (visits every cell once).
        part_gt_pf: dict[str, np.ndarray] = {}
        part_exp_pf: dict[str, np.ndarray] = {}
        for name in self.partition_names:
            cols = self.bucket_columns[name]
            p_b = probs64[:, :, cols]
            g_b = gt[:, :, cols]
            pb_b = prob_bin_id[:, :, cols]
            reg_b = region_id[:, :, cols]
            fb_b = fine_bin_id[:, :, cols]

            gt_pf = g_b.sum(axis=(1, 2)).astype(np.float64)
            exp_pf = p_b.sum(axis=(1, 2))
            part_gt_pf[name] = gt_pf
            part_exp_pf[name] = exp_pf
            self.part_gt[name] += int(gt_pf.sum())
            self.part_expected[name] += float(exp_pf.sum())
            if g_b.any():
                self.part_gt_prob_sum[name] += float(p_b[g_b].sum())
                self.part_gt_hist[name] += np.bincount(fb_b[g_b], minlength=PROBABILITY_BINS)

            flat_pb = pb_b.ravel()
            flat_p = p_b.ravel()
            flat_g = g_b.ravel()
            flat_pair = flat_pb * n_regions + reg_b.ravel()

            self.part_pbin_cells[name] += np.bincount(flat_pb, minlength=n_pbins)
            self.part_pbin_mass[name] += np.bincount(flat_pb, weights=flat_p, minlength=n_pbins)
            self.part_pbin_gt[name] += np.bincount(flat_pb[flat_g], minlength=n_pbins)
            self.part_pbin_region_cells[name] += np.bincount(
                flat_pair, minlength=n_pbins * n_regions
            ).reshape(n_pbins, n_regions)
            self.part_pbin_region_mass[name] += np.bincount(
                flat_pair, weights=flat_p, minlength=n_pbins * n_regions
            ).reshape(n_pbins, n_regions)

        for name in self.bucket_names:
            parts = self.bucket_parts[name]
            gt_pf = sum(part_gt_pf[p] for p in parts)
            exp_pf = sum(part_exp_pf[p] for p in parts)
            self.bucket_count_ae[name] += float(np.abs(exp_pf - gt_pf).sum())

        # 2. Construct decoded binary masks for all decoders (coupled RNG across Bernoulli variants).
        u = self.rng.random(probs.shape, dtype=np.float32)
        pred_030 = probs >= 0.30
        pred_025 = probs >= 0.25
        pred_015 = probs >= 0.15
        pred_010 = probs >= 0.10
        pred_primary = pred_025 if abs(self.primary_threshold - 0.25) < 1e-12 else (probs >= self.primary_threshold)
        bern_raw = u < probs
        bern_002 = (probs >= 0.02) & (u < probs)
        bern_005 = (probs >= 0.05) & (u < probs)
        hybrid_thresh010 = np.where(self.ge1_cols[None, None, :], pred_010, pred_025)
        hybrid_bern005 = np.where(self.ge1_cols[None, None, :], bern_005, pred_025)
        decoders = {
            'thresh_0.30': pred_030,
            'thresh_0.25': pred_025,
            'thresh_0.15': pred_015,
            'thresh_0.10': pred_010,
            'adaptive_topk': _adaptive_topk_mask(probs),
            'hybrid_slow025_fast_thresh010': hybrid_thresh010,
            'bernoulli_raw': bern_raw,
            'bernoulli_floor_0.02': bern_002,
            'bernoulli_floor_0.05': bern_005,
            'hybrid_slow025_fast_bern005': hybrid_bern005,
        }

        pred_primary_dil1 = _dilate_1bin_np(pred_primary)

        # 3. Broadband vs narrowband row regimes for |v| >= fast_mps GT.
        if fast_gt.any():
            pos_grid = gt & self.fast_pos_cols[None, None, :]
            neg_grid = gt & self.fast_neg_cols[None, None, :]
            pos_pad = np.pad(pos_grid, ((0, 0), (1, 1), (0, 0)), mode='constant', constant_values=False)
            neg_pad = np.pad(neg_grid, ((0, 0), (1, 1), (0, 0)), mode='constant', constant_values=False)
            pos_band = pos_pad[:, :-2, :] | pos_pad[:, 1:-1, :] | pos_pad[:, 2:, :]
            neg_band = neg_pad[:, :-2, :] | neg_pad[:, 1:-1, :] | neg_pad[:, 2:, :]
            unique_fast_vbins = (pos_band | neg_band).sum(axis=2)  # [N, H]
            bipolar_row = pos_band.any(axis=2) & neg_band.any(axis=2)  # [N, H]
            is_broadband = unique_fast_vbins >= self.broadband_min_vbins

            row_regime = np.zeros((n, RD_RANGE_BINS), dtype=np.int64)  # 0=narrowband
            row_regime[is_broadband & ~bipolar_row] = 1
            row_regime[is_broadband & bipolar_row] = 2

            pred_primary_r1_v5 = _dilate_axis_np(pred_primary, r_tol=1, v_tol=5)
            pred_primary_fast_rows = _dilate_rows_1bin_np(
                (pred_primary & self.fast_cols[None, None, :]).any(axis=2)
            )
            pred_primary_r1_vfast = (
                pred_primary_fast_rows[:, :, None] & np.ones((1, 1, RD_DOPPLER_BINS), dtype=bool)
            )

            row_gt_fast = fast_gt.sum(axis=2)
            fast_probs = probs64[:, :, self.fast_cols]
            row_exp_fast = fast_probs.sum(axis=2)
            row_exp_fast_005 = np.where(fast_probs >= 0.05, fast_probs, 0.0).sum(axis=2)
            row_pred_primary_fast = pred_primary[:, :, self.fast_cols].sum(axis=2)
            row_pred010_fast = pred_010[:, :, self.fast_cols].sum(axis=2)
            row_bern005_fast = bern_005[:, :, self.fast_cols].sum(axis=2)

            for r_idx, r_name in enumerate(ROW_REGIME_NAMES):
                active_rows = fast_gt_rows & (row_regime == r_idx)
                if not active_rows.any():
                    continue
                self.regime_active_rows[r_name] += int(active_rows.sum())
                self.regime_row_gt_fast[r_name] += int(row_gt_fast[active_rows].sum())
                self.regime_row_exp_fast[r_name] += float(row_exp_fast[active_rows].sum())
                self.regime_row_exp_fast_above005[r_name] += float(row_exp_fast_005[active_rows].sum())
                self.regime_row_pred_primary_fast[r_name] += int(row_pred_primary_fast[active_rows].sum())
                self.regime_row_pred010_fast[r_name] += int(row_pred010_fast[active_rows].sum())
                self.regime_row_bern005_fast[r_name] += int(row_bern005_fast[active_rows].sum())

                cell_mask = fast_gt & (row_regime[:, :, None] == r_idx)
                self.regime_gt_cells[r_name] += int(cell_mask.sum())
                self.regime_gt_prob_sum[r_name] += float(probs64[cell_mask].sum())
                self.regime_gt_hist[r_name] += np.bincount(fine_bin_id[cell_mask], minlength=PROBABILITY_BINS)
                self.regime_hit_exact[r_name] += int((cell_mask & pred_primary).sum())
                self.regime_hit_tol1[r_name] += int((cell_mask & pred_primary_dil1).sum())
                self.regime_hit_r1_v5[r_name] += int((cell_mask & pred_primary_r1_v5).sum())
                self.regime_hit_r1_vfast[r_name] += int((cell_mask & pred_primary_r1_vfast).sum())

        # 4. Evaluate all decoders across buckets and discrete marginal distributions.
        gt_frame_sum = gt.sum(axis=(1, 2))
        has_gt = gt_frame_sum > 0
        self.frames_with_gt += int(has_gt.sum())
        if has_gt.any():
            g_nonempty = gt[has_gt].astype(np.float64)
            g_tot = gt_frame_sum[has_gt].astype(np.float64)
            g_range = g_nonempty.sum(axis=2) / g_tot[:, None]
            g_dop = g_nonempty.sum(axis=1) / g_tot[:, None]
            g_sign = np.stack((
                g_dop[:, self.neg_sign_cols].sum(axis=1),
                g_dop[:, self.stat_sign_cols].sum(axis=1),
                g_dop[:, self.pos_sign_cols].sum(axis=1),
            ), axis=1)

        reuse_025_dil = abs(self.primary_threshold - 0.25) < 1e-12
        for dec, mask in decoders.items():
            mask_dil = pred_primary_dil1 if (dec == 'thresh_0.25' and reuse_025_dil) else _dilate_1bin_np(mask)
            maps = (
                mask & gt,
                mask & ~gt,
                ~mask & gt,
                mask & gt_dil,
                mask,
                gt & mask_dil,
            )
            col_counts = np.stack([m.sum(axis=(0, 1)) for m in maps])  # [6, W]
            dec_part_pf = {
                p: mask[:, :, self.bucket_columns[p]].sum(axis=(1, 2)).astype(np.float64)
                for p in self.partition_names
            }
            for name in self.bucket_names:
                cols = self.bucket_columns[name]
                self.dec_bucket[dec][name] += col_counts[:, cols].sum(axis=1)
                parts = self.bucket_parts[name]
                pred_f = sum(dec_part_pf[p] for p in parts)
                gt_f = sum(part_gt_pf[p] for p in parts)
                self.dec_bucket_ae[dec][name] += float(np.abs(pred_f - gt_f).sum())

            pred_frame_sum = mask.sum(axis=(1, 2))
            self.dec_empty_match[dec] += int(((pred_frame_sum == 0) == (gt_frame_sum == 0)).sum())
            if has_gt.any():
                m_nonempty = mask[has_gt].astype(np.float64)
                m_tot = pred_frame_sum[has_gt].astype(np.float64)
                non_zero = m_tot > 0
                if non_zero.any():
                    m_range = m_nonempty[non_zero].sum(axis=2) / m_tot[non_zero, None]
                    m_dop = m_nonempty[non_zero].sum(axis=1) / m_tot[non_zero, None]
                    m_sign = np.stack((
                        m_dop[:, self.neg_sign_cols].sum(axis=1),
                        m_dop[:, self.stat_sign_cols].sum(axis=1),
                        m_dop[:, self.pos_sign_cols].sum(axis=1),
                    ), axis=1)
                    self.dec_range_tv_sum[dec] += float(0.5 * np.abs(m_range - g_range[non_zero]).sum())
                    self.dec_doppler_tv_sum[dec] += float(0.5 * np.abs(m_dop - g_dop[non_zero]).sum())
                    self.dec_sign_tv_sum[dec] += float(0.5 * np.abs(m_sign - g_sign[non_zero]).sum())
                empty_pred = int((~non_zero).sum())
                if empty_pred:
                    self.dec_range_tv_sum[dec] += float(empty_pred)
                    self.dec_doppler_tv_sum[dec] += float(empty_pred)
                    self.dec_sign_tv_sum[dec] += float(empty_pred)

    def _sum_bucket_parts(self, name: str):
        parts = self.bucket_parts[name]
        gt_c = sum(self.part_gt[p] for p in parts)
        exp_c = sum(self.part_expected[p] for p in parts)
        gt_prob_sum = sum(self.part_gt_prob_sum[p] for p in parts)
        gt_hist = sum(self.part_gt_hist[p] for p in parts)
        pbin_cells = sum(self.part_pbin_cells[p] for p in parts)
        pbin_mass = sum(self.part_pbin_mass[p] for p in parts)
        pbin_gt = sum(self.part_pbin_gt[p] for p in parts)
        pbin_reg_cells = sum(self.part_pbin_region_cells[p] for p in parts)
        pbin_reg_mass = sum(self.part_pbin_region_mass[p] for p in parts)
        return gt_c, exp_c, gt_prob_sum, gt_hist, pbin_cells, pbin_mass, pbin_gt, pbin_reg_cells, pbin_reg_mass

    def report(self) -> dict:
        f = self.frames
        total_gt = sum(self.part_gt[p] for p in self.partition_names)

        buckets_out = {}
        for name in self.bucket_names:
            (
                gt_c,
                exp_c,
                gt_prob_sum,
                gt_hist,
                pbin_cells,
                pbin_mass,
                pbin_gt,
                pbin_reg_cells,
                pbin_reg_mass,
            ) = self._sum_bucket_parts(name)
            pbin_rows = {}
            for i, plabel in enumerate(PROB_BIN_LABELS):
                cells_i = int(pbin_cells[i])
                mass_i = float(pbin_mass[i])
                gt_i = int(pbin_gt[i])
                region_mass = {
                    rname: dict(
                        mass_per_frame=ratio(float(pbin_reg_mass[i, j]), f),
                        fraction_of_pbin_mass=ratio(float(pbin_reg_mass[i, j]), mass_i),
                        cells_per_frame=ratio(int(pbin_reg_cells[i, j]), f),
                    )
                    for j, rname in enumerate(MASS_REGION_NAMES)
                }
                pbin_rows[plabel] = dict(
                    cells_per_frame=ratio(cells_i, f),
                    expected_mass_per_frame=ratio(mass_i, f),
                    fraction_of_bucket_expected=ratio(mass_i, exp_c),
                    gt_per_frame=ratio(gt_i, f),
                    fraction_of_bucket_gt=ratio(gt_i, gt_c),
                    mean_pred_prob=ratio(mass_i, cells_i),
                    empirical_positive_rate=ratio(gt_i, cells_i),
                    mass_by_region=region_mass,
                )

            pred025 = int(self.dec_bucket['thresh_0.25'][name][4])
            topk_c = int(self.dec_bucket['adaptive_topk'][name][4])
            buckets_out[name] = self.bucket_meta[name] | dict(
                gt_cells=gt_c,
                gt_cell_fraction=ratio(gt_c, total_gt),
                mean_gt_cells=ratio(gt_c, f),
                mean_expected_cells=ratio(exp_c, f),
                expected_over_gt=ratio(exp_c, gt_c),
                expected_count_bias=ratio(exp_c - gt_c, f),
                expected_count_mae=ratio(self.bucket_count_ae[name], f),
                mean_pred_at_025=ratio(pred025, f),
                pred_at_025_over_gt=ratio(pred025, gt_c),
                pred_at_025_over_expected=ratio(pred025, exp_c),
                mean_pred_topk=ratio(topk_c, f),
                pred_topk_over_gt=ratio(topk_c, gt_c),
                gt_probability=dict(
                    mean=ratio(gt_prob_sum, gt_c),
                    **_quantiles_from_prob_hist(gt_hist),
                ),
                probability_bins=pbin_rows,
            )

        total_fast_gt = sum(self.regime_gt_cells.values())
        regimes_out = {}
        for r_name in ROW_REGIME_NAMES:
            g_c = self.regime_gt_cells[r_name]
            rows_n = self.regime_active_rows[r_name]
            row_gt = self.regime_row_gt_fast[r_name]
            row_exp = self.regime_row_exp_fast[r_name]
            row_exp005 = self.regime_row_exp_fast_above005[r_name]
            row_pprim = self.regime_row_pred_primary_fast[r_name]
            row_p010 = self.regime_row_pred010_fast[r_name]
            row_b005 = self.regime_row_bern005_fast[r_name]
            regimes_out[r_name] = dict(
                gt_cells=g_c,
                fraction_of_fast_gt=ratio(g_c, total_fast_gt),
                gt_probability=dict(
                    mean=ratio(self.regime_gt_prob_sum[r_name], g_c),
                    **_quantiles_from_prob_hist(self.regime_gt_hist[r_name]),
                ),
                recall_at_primary=dict(
                    threshold=self.primary_threshold,
                    exact=ratio(self.regime_hit_exact[r_name], g_c),
                    tol1=ratio(self.regime_hit_tol1[r_name], g_c),
                    r1_v5=ratio(self.regime_hit_r1_v5[r_name], g_c),
                    r1_vfast=ratio(self.regime_hit_r1_vfast[r_name], g_c),
                ),
                active_rows=rows_n,
                mean_gt_fast_per_active_row=ratio(row_gt, rows_n),
                mean_expected_fast_per_active_row=ratio(row_exp, rows_n),
                mean_expected_fast_above005_per_active_row=ratio(row_exp005, rows_n),
                mean_pred_primary_fast_per_active_row=ratio(row_pprim, rows_n),
                mean_pred010_fast_per_active_row=ratio(row_p010, rows_n),
                mean_bern005_fast_per_active_row=ratio(row_b005, rows_n),
                row_expected_over_gt=ratio(row_exp, row_gt),
                row_expected_above005_over_gt=ratio(row_exp005, row_gt),
                row_pred_primary_over_gt=ratio(row_pprim, row_gt),
                row_pred010_over_gt=ratio(row_p010, row_gt),
                row_bern005_over_gt=ratio(row_b005, row_gt),
            )

        decoders_out = {}
        for dec in DECODER_NAMES:
            by_bucket = {}
            for name in self.bucket_names:
                tp, fp, fn, pred_near, pred_tot, gt_near = (int(x) for x in self.dec_bucket[dec][name])
                gt_c = sum(self.part_gt[p] for p in self.bucket_parts[name])
                tol1_p = ratio(pred_near, pred_tot)
                tol1_r = ratio(gt_near, gt_c)
                tol1_f1 = (2.0 * tol1_p * tol1_r / (tol1_p + tol1_r)) if (
                    tol1_p is not None and tol1_r is not None and (tol1_p + tol1_r) > 0
                ) else (0.0 if (pred_tot + gt_c) > 0 else None)
                by_bucket[name] = dict(
                    mean_predicted_cells=ratio(pred_tot, f),
                    mean_gt_cells=ratio(gt_c, f),
                    pred_over_gt=ratio(pred_tot, gt_c),
                    mean_count_bias=ratio(pred_tot - gt_c, f),
                    mean_count_mae=ratio(self.dec_bucket_ae[dec][name], f),
                    exact=_prf(tp, fp, fn),
                    tol1=dict(precision=tol1_p, recall=tol1_r, f1=tol1_f1),
                )
            decoders_out[dec] = dict(
                empty_frame_match=ratio(self.dec_empty_match[dec], f),
                discrete_range_mass_tv=ratio(self.dec_range_tv_sum[dec], self.frames_with_gt),
                discrete_doppler_mass_tv=ratio(self.dec_doppler_tv_sum[dec], self.frames_with_gt),
                discrete_doppler_sign_tv=ratio(self.dec_sign_tv_sum[dec], self.frames_with_gt),
                buckets=by_bucket,
            )

        return dict(
            protocol=CALIBRATION_PROTOCOL,
            evaluated_frames=f,
            non_empty_gt_frames=self.frames_with_gt,
            edges_mps=list(self.edges),
            fast_mps=self.fast_mps,
            primary_threshold=self.primary_threshold,
            broadband_min_vbins=self.broadband_min_vbins,
            sampling_seed=self.seed,
            prob_bin_edges=list(PROB_BIN_EDGES),
            prob_bin_labels=list(PROB_BIN_LABELS),
            mass_regions=list(MASS_REGION_NAMES),
            row_regimes=list(ROW_REGIME_NAMES),
            decoders_evaluated=list(DECODER_NAMES),
            caveats=list(CAVEATS),
            buckets=buckets_out,
            fast_row_regimes=regimes_out,
            decoders=decoders_out,
        )
