"""Read-only coverage and 3D-anchor ceiling audit for a prepared SMPL/GT RD cache."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.ndimage import maximum_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.prepare import _json_write, _outside_source
from radar_diffusion.rd_init import (
    RD_CACHE_VERSION,
    RD_DOPPLER_BINS,
    RD_RANGE_BINS,
    RD_TOTAL_CELLS,
    RD_ZERO_DOPPLER,
)


ACTION_RE = re.compile(r'_people\d+_(?:fast|slow)_(.+)_\d+$')
COUNT_EDGES = np.array([1, 2, 3, 4, 8, 16, 32])
COUNT_LABELS = ('0', '1', '2', '3', '4-7', '8-15', '16-31', '32+')
COUNT_BINS = len(COUNT_LABELS)


def _parse_action(sequence_name: str) -> str:
    base = Path(sequence_name).name
    match = ACTION_RE.search(base)
    return match.group(1) if match else 'unknown'


def _audit_sequence(
    rd_npz: Path,
    radii: tuple[int, ...],
    base_npz: Path | None = None,
    max_frames: int | None = None,
    high_speed_mps: float = 1.0,
) -> dict:
    with np.load(rd_npz, allow_pickle=False) as z:
        centers = z['centers']
        if max_frames is not None and max_frames > 0:
            centers = centers[:max_frames]
        init_offsets = z['init_offsets']
        init_cells = z['init_cells']
        init_features = z['init_features']
        init_anchors = z['init_anchors']
        gt_offsets = z['gt_offsets']
        gt_cells = z['gt_cells']
        gt_counts = z['gt_counts']
        exact_ray_counts = 'init_direct_ray_counts' in z
        ray_counts = (z['init_direct_ray_counts'] if exact_ray_counts else
                      np.rint(np.expm1(init_features[:, 1].astype(np.float64))).astype(np.int64))
        origin = z['radar_origin_m'].astype(np.float64)
        max_r_res = float(z['max_range_bin_residual'])
        max_v_res = float(z['max_doppler_bin_residual'])
        oob = int(z['out_of_bounds_points'][centers].sum())
        raw_pts = int(z['raw_valid_points'][centers].sum())

    base_attrs = base_offsets = base_th = None
    if base_npz is not None:
        with np.load(base_npz, allow_pickle=False) as bz:
            base_attrs = bz['attributes']
            base_offsets = bz['offsets']
            base_th = bz['translations']

    gt_total = 0
    multi_point_cells = 0
    empty_gt_frames = 0
    direct_hits = {r: 0 for r in radii}
    direct_cand = {r: 0 for r in radii}
    all_hits = {r: 0 for r in radii}
    all_cand = {r: 0 for r in radii}

    anchor_errors: list[np.ndarray] = []
    anchor_spreads: list[np.ndarray] = []
    multiplicity = np.zeros((2, COUNT_BINS, COUNT_BINS), dtype=np.int64)

    grid_dir = np.zeros((RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)
    grid_all = np.zeros((RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=bool)

    for c in centers:
        c = int(c)
        g0, g1 = int(gt_offsets[c]), int(gt_offsets[c + 1])
        i0, i1 = int(init_offsets[c]), int(init_offsets[c + 1])
        g_c = gt_cells[g0:g1].astype(np.int64)
        g_cnt = gt_counts[g0:g1]
        i_c = init_cells[i0:i1].astype(np.int64)
        dir_mask = init_features[i0:i1, 0] > 0.5
        i_dir = i_c[dir_mask]

        # Count each frame-cell once, including cells occupied on only one side.
        occupied = np.union1d(i_dir, g_c)
        smpl_bins = np.zeros(len(occupied), dtype=np.int64)
        gt_bins = np.zeros_like(smpl_bins)
        smpl_bins[np.searchsorted(occupied, i_dir)] = np.searchsorted(
            COUNT_EDGES, ray_counts[i0:i1][dir_mask], side='right')
        gt_bins[np.searchsorted(occupied, g_c)] = np.searchsorted(COUNT_EDGES, g_cnt, side='right')
        pairs = smpl_bins * COUNT_BINS + gt_bins
        fast = np.abs(occupied % RD_DOPPLER_BINS - RD_ZERO_DOPPLER) * VELOCITY_STEP >= high_speed_mps
        multiplicity[0] += np.bincount(pairs, minlength=COUNT_BINS**2).reshape(COUNT_BINS, COUNT_BINS)
        multiplicity[1] += np.bincount(pairs[fast], minlength=COUNT_BINS**2).reshape(COUNT_BINS, COUNT_BINS)

        if len(g_c) == 0:
            empty_gt_frames += 1
        gt_total += len(g_c)
        multi_point_cells += int((g_cnt > 1).sum())

        grid_dir.fill(False)
        grid_all.fill(False)
        if len(i_dir):
            grid_dir.reshape(RD_TOTAL_CELLS)[i_dir] = True
        if len(i_c):
            grid_all.reshape(RD_TOTAL_CELLS)[i_c] = True

        for r in radii:
            if r == 0:
                dil_dir = grid_dir
                dil_all = grid_all
            else:
                size = 2 * r + 1
                dil_dir = maximum_filter(grid_dir, size=size, mode='constant', cval=False)
                dil_all = maximum_filter(grid_all, size=size, mode='constant', cval=False)
            direct_cand[r] += int(dil_dir.sum())
            all_cand[r] += int(dil_all.sum())
            if len(g_c):
                direct_hits[r] += int(dil_dir.reshape(RD_TOTAL_CELLS)[g_c].sum())
                all_hits[r] += int(dil_all.reshape(RD_TOTAL_CELLS)[g_c].sum())

        if base_attrs is not None and len(g_c) and len(i_dir):
            raw = base_attrs[base_offsets[c]:base_offsets[c + 1]].astype(np.float64)
            valid = (raw != 0.0).any(axis=1)
            raw = raw[valid]
            if len(raw):
                r_bin = np.rint(np.linalg.norm(raw[:, :3] - origin[None, :], axis=1) / RANGE_STEP).astype(np.int64)
                v_bin = np.rint(raw[:, 3] / VELOCITY_STEP).astype(np.int64) + RD_ZERO_DOPPLER
                in_b = (r_bin >= 0) & (r_bin < RD_RANGE_BINS) & (v_bin >= 0) & (v_bin < RD_DOPPLER_BINS)
                raw = raw[in_b]
                pt_cell = r_bin[in_b] * RD_DOPPLER_BINS + v_bin[in_b]
                pos_in_init = np.searchsorted(i_dir, pt_cell)
                matched = (pos_in_init < len(i_dir)) & (i_dir[np.minimum(pos_in_init, len(i_dir) - 1)] == pt_cell)
                if matched.any():
                    dir_anchors = init_anchors[i0:i1][dir_mask].astype(np.float64)
                    sel_anchors = dir_anchors[pos_in_init[matched]]
                    pred_xyz = base_th[c].astype(np.float64)[None, :] + sel_anchors[:, :3]
                    err = np.linalg.norm(pred_xyz - raw[matched, :3], axis=1)
                    anchor_errors.append(err)
                    anchor_spreads.append(sel_anchors[:, 3])

    frames_n = len(centers)
    return dict(
        frames=frames_n,
        empty_gt_frames=empty_gt_frames,
        raw_valid_points=raw_pts,
        out_of_bounds_points=oob,
        gt_cells=gt_total,
        multi_point_cells=multi_point_cells,
        max_range_bin_residual=max_r_res,
        max_doppler_bin_residual=max_v_res,
        direct_hits=direct_hits,
        direct_candidates=direct_cand,
        all_hits=all_hits,
        all_candidates=all_cand,
        anchor_errors=(np.concatenate(anchor_errors) if anchor_errors else np.empty(0, dtype=np.float64)),
        anchor_spreads=(np.concatenate(anchor_spreads) if anchor_spreads else np.empty(0, dtype=np.float64)),
        exact_ray_counts=exact_ray_counts,
        multiplicity=multiplicity,
    )


def _multiplicity_summary(table: np.ndarray) -> dict:
    ray_hist = table.sum(axis=1)
    gt_hist = table.sum(axis=0)
    gt_positive = int(gt_hist[1:].sum())
    smpl_positive = int(ray_hist[1:].sum())
    return dict(
        smpl_direct_rays_per_occupied_cell=dict(zip(COUNT_LABELS[1:], ray_hist[1:].tolist())),
        gt_points_per_detected_cell=dict(zip(COUNT_LABELS[1:], gt_hist[1:].tolist())),
        smpl_multi_ray_cell_fraction=(int(ray_hist[2:].sum()) / smpl_positive if smpl_positive else None),
        gt_multi_point_cell_fraction=(int(gt_hist[2:].sum()) / gt_positive if gt_positive else None),
        gt_detected_cells_without_direct_smpl=int(table[0, 1:].sum()),
        joint_cell_counts=table.tolist(),
    )


def _aggregate(records: list[dict], radii: tuple[int, ...]) -> dict:
    frames = sum(r['frames'] for r in records)
    empty_frames = sum(r['empty_gt_frames'] for r in records)
    gt_cells = sum(r['gt_cells'] for r in records)
    raw_pts = sum(r['raw_valid_points'] for r in records)
    oob = sum(r['out_of_bounds_points'] for r in records)
    multi = sum(r['multi_point_cells'] for r in records)
    multiplicity = np.sum([r['multiplicity'] for r in records], axis=0)
    exact_sequences = sum(r['exact_ray_counts'] for r in records)

    coverage = {}
    for radius in radii:
        d_hits = sum(r['direct_hits'][radius] for r in records)
        d_cand = sum(r['direct_candidates'][radius] for r in records)
        a_hits = sum(r['all_hits'][radius] for r in records)
        a_cand = sum(r['all_candidates'][radius] for r in records)

        d_rec = d_hits / gt_cells if gt_cells else None
        d_prec = d_hits / d_cand if d_cand else None
        a_rec = a_hits / gt_cells if gt_cells else None
        a_prec = a_hits / a_cand if a_cand else None
        coverage[f'radius_{radius}'] = dict(
            direct_recall=d_rec,
            direct_precision=d_prec,
            direct_f1=(2 * d_rec * d_prec / (d_rec + d_prec) if d_rec and d_prec else 0.0),
            direct_candidates_per_frame=(d_cand / frames if frames else 0.0),
            with_ground_recall=a_rec,
            with_ground_precision=a_prec,
            with_ground_f1=(2 * a_rec * a_prec / (a_rec + a_prec) if a_rec and a_prec else 0.0),
            with_ground_candidates_per_frame=(a_cand / frames if frames else 0.0),
            ground_recall_gain=((a_rec - d_rec) if (a_rec is not None and d_rec is not None) else None),
        )

    errs_list = [r['anchor_errors'] for r in records if len(r['anchor_errors'])]
    sp_list = [r['anchor_spreads'] for r in records if len(r['anchor_spreads'])]
    anchor_3d = None
    if errs_list:
        errs = np.concatenate(errs_list)
        sps = np.concatenate(sp_list)
        anchor_3d = dict(
            matched_points=int(len(errs)),
            median_xyz_error_m=float(np.median(errs)),
            mean_xyz_error_m=float(np.mean(errs)),
            p95_xyz_error_m=float(np.percentile(errs, 95)),
            within_10cm_fraction=float((errs <= 0.10).mean()),
            within_15cm_fraction=float((errs <= 0.15).mean()),
            mean_cell_xyz_rms_spread_m=float(np.mean(sps)),
        )

    return dict(
        sequences=len(records),
        frames=frames,
        empty_gt_frame_fraction=(empty_frames / frames if frames else 0.0),
        raw_valid_points=raw_pts,
        out_of_bounds_points=oob,
        gt_cells=gt_cells,
        mean_gt_cells_per_frame=(gt_cells / frames if frames else 0.0),
        multi_point_cell_fraction=(multi / gt_cells if gt_cells else 0.0),
        max_range_bin_residual=max((r['max_range_bin_residual'] for r in records), default=0.0),
        max_doppler_bin_residual=max((r['max_doppler_bin_residual'] for r in records), default=0.0),
        candidate_coverage=coverage,
        exact_cell_3d_anchor_vs_gt=anchor_3d,
        cell_multiplicity=dict(
            count_bins=list(COUNT_LABELS),
            joint_axes=['smpl_direct_ray_count', 'gt_point_count'],
            exact_smpl_count_sequences=exact_sequences,
            reconstructed_smpl_count_sequences=len(records) - exact_sequences,
            all=_multiplicity_summary(multiplicity[0]),
            high_speed=_multiplicity_summary(multiplicity[1]),
        ),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rd-cache', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=None,
                        help='Optional training/base cache to also evaluate 3D anchor vs raw GT XYZ distance')
    parser.add_argument('--split', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--radii', type=int, nargs='+', default=[0, 1, 2, 3, 5])
    parser.add_argument('--max-frames-per-sequence', type=int, default=None)
    parser.add_argument('--high-speed-mps', type=float, default=1.0,
                        help='Minimum absolute bin-center speed in the high-speed multiplicity report')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args(argv)

    radii = tuple(sorted(set(args.radii)))
    if any(r < 0 for r in radii):
        parser.error('radii must be nonnegative integers')
    if not np.isfinite(args.high_speed_mps) or args.high_speed_mps <= 0.0:
        parser.error('high-speed-mps must be finite and positive')

    rd_root = args.rd_cache.resolve()
    if args.output is not None:
        _outside_source(rd_root, args.output.resolve())
        if args.cache is not None:
            _outside_source(args.cache.resolve(), args.output.resolve())

    rd_index = json.loads((rd_root / 'index.json').read_text(encoding='utf-8'))
    if rd_index.get('version') != RD_CACHE_VERSION:
        raise ValueError(f'Unsupported RD cache version: {rd_index.get("version")!r}')

    cache_root = args.cache.resolve() if args.cache is not None else None
    cache_index = json.loads((cache_root / 'index.json').read_text(encoding='utf-8')) if cache_root else None

    report = dict(
        rd_cache=str(rd_root),
        preparation_signature=rd_index['preparation_signature'],
        radii=list(radii),
        high_speed_mps=args.high_speed_mps,
        splits={},
    )
    for split in args.split:
        names = rd_index.get('splits', {}).get(split, [])
        if not names:
            continue
        seq_records = []
        by_action: dict[str, list[dict]] = defaultdict(list)
        for name in names:
            rd_npz = rd_root / rd_index['sequences'][name]['file']
            base_npz = (cache_root / cache_index['sequences'][name]['file']) if cache_index else None
            rec = _audit_sequence(rd_npz, radii, base_npz=base_npz, max_frames=args.max_frames_per_sequence,
                                  high_speed_mps=args.high_speed_mps)
            seq_records.append(rec)
            by_action[_parse_action(name)].append(rec)
        split_summary = _aggregate(seq_records, radii)
        split_summary['by_action'] = {
            act: _aggregate(recs, radii) for act, recs in sorted(by_action.items())
        }
        report['splits'][split] = split_summary

    if args.output is not None:
        _json_write(args.output.resolve(), report)
    for split, summary in report['splits'].items():
        printable = {k: v for k, v in summary.items() if k != 'by_action'}
        print(f'=== {split} ===')
        print(json.dumps(printable, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
