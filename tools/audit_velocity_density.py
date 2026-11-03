"""Read-only audit: SMPL per-anchor radial velocity vs. real radar point density.

FMCW R-D + CFAR pipelines suppress static clutter, so detections concentrate
where the body moves.  This tool tests that hypothesis against real data: for
each sampled frame it poses SMPL, computes 48 surface-anchor velocities by
backward difference (the same convention as the training cache), and compares
anchor radial speed with local radar point density and the points' V channel.

The radar CSV row i is paired with SMPL frame i, the same row-order assumption
the training cache uses.  The correspondence itself remains pending
confirmation: correlations alone cannot confirm temporal alignment. Compare local occupancy
across speed bins, spatial strata, radii and non-wrapping time-shift controls.  Read-only over the data root; all
outputs go to the selected local directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar_diffusion.geometry import SMPLGeometry  # noqa: E402

RADAR_POSITION_DEFAULT = (0.0, 0.0, 2.1)
RADAR_FILE_DEFAULT = "pointcloud/pcdata_aligned.csv"
SPEED_BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.7), (0.7, 1.5), (1.5, math.inf)]
MOVING_BUCKETS = [(0, 0), (1, 4), (5, 9), (10, 19), (20, 48)]
POINT_V_BINS = [(0.0, 0.0), (0.0, 0.3), (0.3, 0.7), (0.7, 1.5), (1.5, math.inf)]


def bin_label(lo, hi):
    if math.isinf(hi):
        return f"{lo:g}+"
    if lo == hi:
        return f"{lo:g}"
    return f"{lo:g}-{hi:g}"


def masks_for_bins(bins, values):
    for lo, hi in bins:
        if lo == hi:
            yield values == lo
        elif math.isinf(hi):
            yield values >= lo
        else:
            lower = values > lo if (lo, lo) in bins else values >= lo
            yield lower & (values < hi)


def bin_stats(mask, values):
    values = np.asarray(values, dtype=np.float64)[mask]
    if values.size == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
    }


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    if x.std() == 0.0 or y.std() == 0.0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rankdata(a):
    order = np.argsort(a, kind="mergesort")
    sorted_a = a[order]
    positions = np.arange(a.size, dtype=np.float64)
    ranks = np.empty(a.size, dtype=np.float64)
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        ranks[order[i:j + 1]] = positions[i:j + 1].mean()
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        return None
    return pearson(rankdata(x), rankdata(y))


def correlation(x, y):
    return {
        "n": int(np.asarray(x).size),
        "pearson": pearson(x, y),
        "spearman": spearman(x, y),
    }


def parse_radar_rows(path):
    """Mirror radar_diffusion.data.parse_radar_row: timestamp, X..Y..Z..V blocks.

    Invalid rows stay in place so the SMPL/radar pairing is never shifted.
    """
    timestamps, attributes, valid, errors = [], [], [], []
    with path.open(newline="", encoding="utf-8-sig", buffering=1024 * 1024) as stream:
        for line, row in enumerate(csv.reader(stream), 1):
            try:
                fields = list(row)
                while fields and not fields[-1].strip():
                    fields.pop()
                if not fields:
                    raise ValueError("missing radar timestamp")
                values = np.asarray([float(x) for x in fields], dtype=np.float64)
                if not np.isfinite(values).all():
                    raise ValueError("nonfinite radar timestamp/attribute")
                if (len(values) - 1) % 4:
                    raise ValueError("radar payload must contain four equal X/Y/Z/V blocks")
                timestamps.append(float(values[0]))
                attributes.append(values[1:].reshape(4, -1).T.astype(np.float32))
                valid.append(True)
            except (ValueError, OverflowError) as exc:
                timestamps.append(np.nan)
                attributes.append(np.empty((0, 4), dtype=np.float32))
                valid.append(False)
                errors.append({"line": line, "reason": str(exc)})
    return (np.asarray(timestamps, dtype=np.float64), attributes,
            np.asarray(valid, dtype=bool), errors)


def posed_geometry(geom, frames):
    """Per-frame world joints and anchor centers; invalid frames stay zeroed.

    Mirrors SMPLGeometry.encode's parsing, FK, and sampled-face handling via
    its private helpers so the audit sees exactly the anchors the model trains on.
    """
    faces = geom._asset["faces"][geom.face_indices]
    unique_vertices = np.unique(faces)
    lookup = np.full(geom._asset["v_template"].shape[0], -1, dtype=np.int64)
    lookup[unique_vertices] = np.arange(len(unique_vertices))
    local_faces = lookup[faces]

    count = len(frames)
    centers = np.zeros((count, geom.surface_points, 3), dtype=np.float32)
    joints = np.zeros((count, 24, 3), dtype=np.float32)
    valid = np.zeros(count, dtype=bool)
    identities = np.zeros(count, dtype=np.int64)
    identity_valid = np.zeros(count, dtype=bool)
    frame_indices = [None] * count
    for i, frame in enumerate(frames):
        try:
            poses, rh, shapes, th, identity, frame_index = geom._parse_frame(frame)
            vertices, joints_i, _ = geom._forward(
                poses, rh, shapes, th, vertex_indices=unique_vertices
            )
        except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, IndexError):
            continue
        centers[i] = vertices[local_faces].mean(axis=1)
        joints[i] = joints_i
        valid[i] = True
        frame_indices[i] = frame_index
        if identity is not None:
            identities[i] = identity
            identity_valid[i] = True
    return centers, joints, valid, identities, identity_valid, frame_indices


def anchor_velocities(centers, valid, identities, identity_valid, frame_indices,
                      timestamps, sensor, max_gap):
    """Backward-difference anchor velocity, mirroring the training cache rules.

    Returns signed radial velocity per anchor per frame; rows without a usable previous
    frame stay zero.  Radial velocity is positive toward the radar.
    """
    count = len(valid)
    speeds = np.zeros((count, centers.shape[1]), dtype=np.float64)
    speed_valid = np.zeros(count, dtype=bool)
    for i in range(1, count):
        previous = i - 1
        if not (valid[i] and valid[previous]
                and identity_valid[i] and identity_valid[previous]
                and identities[i] == identities[previous]):
            continue
        current_index = frame_indices[i]
        previous_index = frame_indices[previous]
        if current_index is not None or previous_index is not None:
            if current_index is None or previous_index is None or current_index != previous_index + 1:
                continue
        dt = timestamps[i] - timestamps[previous]
        if not np.isfinite(dt) or dt <= 0.0 or dt > max_gap:
            continue
        velocity = (centers[i] - centers[previous]) / dt
        to_sensor = sensor - centers[i]
        lengths = np.linalg.norm(to_sensor, axis=-1, keepdims=True)
        unit = np.divide(to_sensor, lengths, out=np.zeros_like(to_sensor), where=lengths > 1e-8)
        radial = np.sum(velocity * unit, axis=-1)
        speeds[i] = radial
        speed_valid[i] = True
    return speeds, speed_valid


def stats(values):
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    return bin_stats(np.ones(values.size, dtype=bool), values)


def local_counts(d2, radius):
    """Overlapping balls and unique nearest-anchor ownership, both radius limited."""
    anchors, count = d2.shape
    nearest = d2.argmin(axis=0) if count else np.empty(0, dtype=int)
    distances = np.sqrt(d2[nearest, np.arange(count)])
    inside = distances < radius
    unique = np.bincount(nearest[inside], minlength=anchors).astype(float)
    return (d2 < radius**2).sum(axis=1).astype(float), unique, nearest, distances


def speed_table(speeds, counts, frame_counts, mask=None):
    """One row per anchor-frame; empty radar frames have zero occupancy/share."""
    speeds, counts = np.asarray(speeds), np.asarray(counts)
    totals = np.broadcast_to(np.asarray(frame_counts)[:, None], counts.shape)
    shares = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    if mask is None:
        mask = np.ones(speeds.shape, dtype=bool)
    rows = []
    for (lo, hi), bucket in zip(SPEED_BINS, masks_for_bins(SPEED_BINS, speeds)):
        selected = mask & bucket
        n = int(selected.sum())
        rows.append(dict(speed_range_mps=bin_label(lo, hi), anchor_frames=n,
                         detected_probability=float((counts[selected] > 0).mean()) if n else None,
                         point_count=stats(counts[selected]), frame_point_share=stats(shares[selected])))
    return rows


def paired_velocity_diagnostic(v, vr):
    """OLS V = intercept + slope * geometric_vr; units/sign remain unconfirmed."""
    v, vr = np.asarray(v, dtype=float), np.asarray(vr, dtype=float)
    valid = np.isfinite(v) & np.isfinite(vr)
    v, vr = v[valid], vr[valid]
    answer = dict(signed=correlation(v, vr), absolute=correlation(np.abs(v), np.abs(vr)),
                  slope=None, intercept=None, rmse=None)
    if len(vr) >= 2 and np.var(vr) > 0:
        slope = float(np.dot(vr-vr.mean(), v-v.mean()) / np.sum((vr-vr.mean())**2))
        intercept = float(v.mean()-slope*vr.mean())
        answer.update(slope=slope, intercept=intercept,
                      rmse=float(np.sqrt(np.mean((v-intercept-slope*vr)**2))))
    return answer


def common_lag_frames(speed_valid, radar_valid, lags):
    """Common targets for every lag; never wrap or cross invalid motion segments."""
    speed_valid = np.asarray(speed_valid, dtype=bool)
    segments = np.cumsum(~speed_valid)
    targets = np.flatnonzero(speed_valid & radar_valid)
    keep = np.ones(len(targets), dtype=bool)
    for lag in lags:
        source = targets + lag
        in_bounds = (source >= 0) & (source < len(speed_valid))
        clipped = np.clip(source, 0, max(len(speed_valid)-1, 0))
        if not len(speed_valid):
            return targets
        keep &= in_bounds & speed_valid[clipped] & (segments[clipped] == segments[targets])
    return targets[keep]


def summarize_observations(centers, radial, timestamps, attributes, radar_valid,
                           speed_valid, sensor, radii, lags, association_radius,
                           moving_threshold):
    targets = common_lag_frames(speed_valid, radar_valid, lags)
    anchor_count = centers.shape[1]
    frame_counts = np.array([len(attributes[i]) for i in targets], dtype=float)
    ranges = np.linalg.norm(centers[targets]-sensor, axis=-1)
    observations = {str(radius): {key: [] for key in ('ball', 'nearest', 'coverage')}
                    for radius in radii}
    point_v, point_dist, point_nearest = [], [], []
    for i in targets:
        xyz = attributes[i][:, :3]
        d2 = ((xyz[None, :, :]-centers[i, :, None, :])**2).sum(-1)
        for radius in radii:
            ball, unique, nearest, distance = local_counts(d2, radius)
            obs = observations[str(radius)]
            obs['ball'].append(ball)
            obs['nearest'].append(unique)
            obs['coverage'].append(float((distance < radius).mean()) if len(distance) else np.nan)
        point_v.append(attributes[i][:, 3])
        point_dist.append(distance)
        point_nearest.append(nearest)
    count_array = lambda rows: np.asarray(rows, dtype=float).reshape(len(targets), anchor_count)
    concatenate = lambda rows: np.concatenate(rows) if rows else np.empty(0)
    v = concatenate(point_v)
    distance = concatenate(point_dist)
    near = distance < association_radius
    by_lag = {}
    for lag in lags:
        signed = radial[targets+lag]
        speeds = np.abs(signed)
        vr = concatenate([signed[j, nearest] for j, nearest in enumerate(point_nearest)])
        moving = (speeds >= moving_threshold).sum(axis=1)
        buckets = []
        for lo, hi in MOVING_BUCKETS:
            selected = (moving >= lo) & (moving <= hi)
            buckets.append(dict(moving_anchors=bin_label(lo, hi),
                                frames=int(selected.sum()), point_count=stats(frame_counts[selected])))
        result = dict(lag_frames=lag, target_frames=len(targets),
                      actual_time_shift_seconds=stats(timestamps[targets+lag]-timestamps[targets]),
                      point_velocity_diagnostic=paired_velocity_diagnostic(v[near], vr[near]),
                      frame_correlations=dict(moving_anchors_vs_point_count=correlation(moving, frame_counts),
                                              sum_anchor_speed_vs_point_count=correlation(speeds.sum(axis=1), frame_counts)),
                      frame_moving_anchor_buckets=buckets, by_radius={})
        for radius in radii:
            obs = observations[str(radius)]
            tables = {}
            for method in ('ball', 'nearest'):
                counts = count_array(obs[method])
                anchor_tables = {}
                for anchor in range(anchor_count):
                    mask = np.zeros(speeds.shape, dtype=bool)
                    mask[:, anchor] = True
                    anchor_tables[str(anchor)] = speed_table(speeds, counts, frame_counts, mask)
                range_tables = {}
                for lo, hi in ((0., 1.), (1., 2.), (2., 3.), (3., math.inf)):
                    mask = (ranges >= lo) & (ranges < hi)
                    range_tables[bin_label(lo, hi)] = speed_table(speeds, counts, frame_counts, mask)
                # Joint anchor/range strata reduce mixing of different body locations/distances.
                joint_tables = {}
                for anchor in range(anchor_count):
                    joint_tables[str(anchor)] = {}
                    for lo, hi in ((0., 1.), (1., 2.), (2., 3.), (3., math.inf)):
                        mask = (ranges >= lo) & (ranges < hi)
                        mask[:, np.arange(anchor_count) != anchor] = False
                        if mask.any():
                            joint_tables[str(anchor)][bin_label(lo, hi)] = speed_table(speeds, counts, frame_counts, mask)
                tables[method] = dict(speed_bins=speed_table(speeds, counts, frame_counts),
                                      by_anchor_id=anchor_tables, by_anchor_range_m=range_tables,
                                      by_anchor_id_and_range_m=joint_tables)
            result['by_radius'][str(radius)] = dict(associations=tables,
                point_coverage=stats(obs['coverage']),
                unmatched_point_fraction=(float(1-count_array(obs['nearest']).sum()/frame_counts.sum())
                                          if frame_counts.sum() else None))
        by_lag[str(lag)] = result
    return dict(frames_with_valid_motion=int(speed_valid.sum()),
                common_target_frames=len(targets), empty_target_frames=int((frame_counts == 0).sum()),
                target_frame_indices=targets.tolist(),
                associated_points=int(near.sum()), total_points=len(v),
                association_unmatched_fraction=float(1-near.mean()) if len(near) else None,
                warning='No common frames; use longer sequences or smaller lags.' if not len(targets) else None,
                by_lag=by_lag)


def audit_sequence(geom, seq_dir, radar_file, sensor, args):
    frames = json.loads((seq_dir/'smpl'/'smpl.json').read_text(encoding='utf-8-sig'))['frames']
    path = seq_dir/radar_file
    if not path.is_file():
        return dict(sequence=seq_dir.name, error=f'missing radar file: {radar_file}')
    timestamps, attributes, radar_valid, errors = parse_radar_rows(path)
    if len(timestamps) != len(frames):
        return dict(sequence=seq_dir.name, error='SMPL/radar row counts differ; pairing ambiguous')
    start = max(0, (len(frames)-args.max_frames)//2) if args.max_frames else 0
    stop = min(len(frames), start+args.max_frames) if args.max_frames else len(frames)
    # Keep one preceding frame for the first target block's backward difference.
    load_start = max(0, start-1)
    frames = frames[load_start:stop]
    timestamps, attributes, radar_valid = (x[load_start:stop] for x in (timestamps, attributes, radar_valid))
    centers, _, valid, identities, identity_valid, frame_indices = posed_geometry(geom, frames)
    radial, speed_valid = anchor_velocities(centers, valid, identities, identity_valid,
                                           frame_indices, timestamps, sensor, args.max_gap)
    # The halo is used for differentiation, never as a target or lag source.
    speed_valid[:start-load_start] = False
    summary = summarize_observations(centers, radial, timestamps, attributes, radar_valid,
        speed_valid, sensor, args.radii, args.lags, args.association_radius, args.moving_threshold)
    summary['target_frame_indices'] = [int(frame_indices[i]) if frame_indices[i] is not None
                                       else i+load_start for i in summary['target_frame_indices']]
    summary.update(sequence=seq_dir.name, sampled_from_row=start,
                   frames_sampled=stop-start, radar_row_errors=len(errors),
                   anchor_face_indices=geom.face_indices.tolist())
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--smpl-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample', action='append', default=[])
    parser.add_argument('--radar-file', default=RADAR_FILE_DEFAULT)
    parser.add_argument('--radar-position', type=float, nargs=3, default=RADAR_POSITION_DEFAULT)
    parser.add_argument('--radius', type=float, default=.15, help='Primary radius; included in --radii')
    parser.add_argument('--radii', type=float, nargs='+', default=[.10, .15, .25])
    parser.add_argument('--lags', type=int, nargs='+', default=[0, -30, 30],
                        help='Velocity source i+lag against geometry/points at i; no wrapping')
    parser.add_argument('--association-radius', type=float, default=.30)
    parser.add_argument('--moving-threshold', type=float, default=.1)
    parser.add_argument('--max-gap', type=float, default=.25)
    parser.add_argument('--max-frames', type=int, default=0)
    args = parser.parse_args(argv)
    args.radii = sorted(set(args.radii+[args.radius]))
    args.lags = sorted(set(args.lags+[0]))
    numeric = [*args.radii, args.association_radius, args.max_gap, args.moving_threshold, *args.radar_position]
    if (not all(math.isfinite(x) for x in numeric) or min(args.radii) <= 0
            or args.association_radius <= 0 or args.max_gap <= 0
            or args.moving_threshold < 0 or args.max_frames < 0):
        parser.error('Require finite values, positive radii/max-gap, nonnegative threshold/max-frames')
    root, output = args.root.resolve(), args.output.resolve()
    if output == root or root in output.parents:
        parser.error('Output must be outside the dataset root')
    if not args.sample:
        parser.error('Select at least one --sample sequence')
    # Validate each requested path directly; do not enumerate the whole dataset.
    names = sorted(set(args.sample))
    for name in names:
        if Path(name).name != name or not (root/name/'smpl'/'smpl.json').is_file():
            parser.error(f'Unknown or invalid sequence: {name}')
    geom = SMPLGeometry(args.smpl_model, surface_points=48)
    sensor = np.asarray(args.radar_position, dtype=float)
    results = []
    for name in names:
        print(f'Auditing {name} ...', flush=True)
        result = audit_sequence(geom, root/name, args.radar_file, sensor, args)
        results.append(result)
        print(f"  common frames={result.get('common_target_frames', 0)}; "
              f"empty frames={result.get('empty_target_frames', 0)}; "
              f"warning={result.get('warning') or result.get('error')}", flush=True)
        for lag, lag_result in result.get('by_lag', {}).items():
            table = lag_result['by_radius'][str(args.radius)]['associations']['nearest']['speed_bins']
            print(f'  lag={lag}, nearest association, radius={args.radius}m:', flush=True)
            for row in table:
                print(f"    {row['speed_range_mps']} m/s: n={row['anchor_frames']}, "
                      f"P(points>0)={row['detected_probability']}, "
                      f"mean_N={row['point_count'].get('mean')}", flush=True)
    report = dict(protocol=dict(version=2, dataset_root=str(root), smpl_asset=str(geom.model_path),
        asset_sha256=geom.metadata['asset_sha256'], surface_points=geom.surface_points,
        surface_sampling=geom.metadata['surface_sampling'], radar_file=args.radar_file,
        radar_position_m=sensor.tolist(), radius_m=args.radius, radii_m=args.radii,
        lags_frames=args.lags, association_radius_m=args.association_radius,
        max_frames=args.max_frames, max_gap_s=args.max_gap, moving_threshold_mps=args.moving_threshold,
        velocity_convention='Backward finite difference; signed radial velocity positive TOWARD radar. Absolute speed is computed separately.',
        lag_convention='At target i, geometry and radar points stay at i; velocity is taken from i+lag. All lags use common targets within continuous valid motion segments; no wrap.',
        count_convention='Ball counts may overlap; nearest counts uniquely assign points within each radius. Empty frames contribute zeros to occupancy/count/share, no V pairs.',
        strata_convention='Per-sequence, fixed anchor ID, current anchor range, and joint anchor/range. IDs are sampled faces, not anatomical ground truth; residual confounding remains.',
        inference_caveat='Descriptive statistics only. Anchor/point rows and adjacent frames are dependent; no independent-row significance test. Global correlations are auxiliary.',
        pairing_caveat='row_order_pending_confirmation; lag controls are diagnostics, not synchronization proof. Weak correlations do not refute the mechanism.',
        v_channel_caveat='CSV V units/sign unverified. Nearest surface anchor is approximate; correlations/OLS do not establish units or pointwise velocity ground truth.'),
        sequences={r['sequence']: r for r in results})
    output.mkdir(parents=True, exist_ok=True)
    path = output/'velocity_density_audit.json'
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(f'Report: {path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())


