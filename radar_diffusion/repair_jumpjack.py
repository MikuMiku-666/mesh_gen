"""Conservative shoulder-elevation candidates for dual-radar jumping jacks."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from .data import read_radar_csv
from .geometry import SMPLGeometry, _digest_file
from .prepare import _json_write, _outside_source
from .rd_angle_parts import PART_BONES, PELVIS_BONES


ARMS = ((16, 18, 20, 22), (17, 19, 21, 23))
FIXED_BONES = tuple((a, b) for _, a, b in PART_BONES if a not in (16, 18, 20, 17, 19, 21))
FIXED_BONES += PELVIS_BONES + ((12, 16), (12, 17), (0, 3))
ANGLES_DEG = np.arange(0., 65., 5.)
MIN_SUPPORT = 4
MAX_SKEW_S = .040
MIN_HAND_ABOVE_EAR_M = .08


def unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if (length < 1e-6).any():
        raise ValueError('Degenerate SMPL torso axis')
    return vector / length


def world_skeleton(model, poses, rh, shapes, th):
    """Run the joint-only part of the same LBS used by SMPLGeometry."""
    asset = model._asset
    rest = asset['J_regressor'] @ asset['v_template']
    basis = np.einsum('jv,vck->jck', asset['J_regressor'], asset['shapedirs'], optimize=True)
    rest = rest + np.einsum('jck,tk->tjc', basis, shapes)
    local = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    world_rotation = np.empty_like(local)
    world_rotation[:, 0] = Rotation.from_rotvec(rh).as_matrix()
    joints = np.empty_like(rest)
    joints[:, 0] = np.einsum('tij,tj->ti', world_rotation[:, 0], rest[:, 0]) + th
    world_rotation[:, 0] = world_rotation[:, 0] @ local[:, 0]
    for joint, parent in enumerate(asset['parents'][1:], 1):
        world_rotation[:, joint] = world_rotation[:, parent] @ local[:, joint]
        offset = rest[:, joint] - rest[:, parent]
        joints[:, joint] = joints[:, parent] + np.einsum('tij,tj->ti', world_rotation[:, parent], offset)
    return joints, world_rotation


def segment_distances(points, starts, ends):
    delta = ends - starts
    offset = points[:, None, None] - starts
    along = np.sum(offset * delta, axis=-1) / np.maximum(np.sum(delta**2, axis=-1), 1e-12)
    return np.linalg.norm(offset - along.clip(0., 1.)[..., None] * delta, axis=-1)


def arm_observations(points, joint, chains, outward):
    """Use the same fixed arm search envelope for every candidate and both radars."""
    side = (points - joint[[16, 17]].mean(axis=0)) @ outward
    points = points[side >= .10]
    arm_distance = segment_distances(points, chains[:, :-1], chains[:, 1:]).min(axis=-1)
    a, b = np.asarray(FIXED_BONES).T
    body_distance = segment_distances(points, joint[a][None], joint[b][None]).min(axis=-1)[:, 0]
    nearest_arm = arm_distance.min(axis=-1)
    support = (nearest_arm <= .16) & (body_distance >= .13) & (nearest_arm + .04 <= body_distance)
    return arm_distance[support]


def angle_path(costs, times):
    """Choose a temporally coherent offset, including zero, across observed frames."""
    costs = costs.copy()
    supported = np.isfinite(costs[:, 1:]).any(axis=1)
    starts = np.flatnonzero(supported & ~np.r_[False, supported[:-1]])
    ends = np.flatnonzero(supported & ~np.r_[supported[1:], False]) + 1
    for start, end in zip(starts, ends, strict=True):
        if end - start < 3:
            costs[start:end, 1:] = np.inf
    change = np.abs(ANGLES_DEG[:, None] - ANGLES_DEG)
    back = np.zeros(costs.shape, dtype=np.int64)
    total = costs[0] + .0008 * ANGLES_DEG
    for row, dt in enumerate(np.diff(times), 1):
        transition = np.where(change <= 300. * dt + 2.5, .0008 * change, np.inf)
        if dt > .25:
            transition = .0008 * (ANGLES_DEG[:, None] + ANGLES_DEG)
        links = total[:, None] + transition
        back[row] = links.argmin(axis=0)
        total = costs[row] + links[back[row], np.arange(len(ANGLES_DEG))]
    path = np.empty(len(costs), dtype=np.int64)
    path[-1] = (total + .0008 * ANGLES_DEG).argmin()
    for row in range(len(path) - 1, 0, -1):
        path[row - 1] = back[row, path[row]]
    return path


def arm_sweep(arm, joints, outward, up, angles_deg):
    shoulder = joints[:, arm[0]]
    axis = unit(np.cross(outward, up))
    source = joints[:, arm]
    offsets = Rotation.from_rotvec((axis[:, None] * np.deg2rad(angles_deg)[..., None]).reshape(-1, 3))
    rotations = offsets.as_matrix().reshape(len(joints), len(ANGLES_DEG), 3, 3)
    chains = shoulder[:, None, None] + np.einsum('taij,tkj->taki', rotations, source - shoulder[:, None])
    upper = source[:, 1] - shoulder
    elevation = np.rad2deg(np.arctan2(np.sum(upper * up, axis=-1), np.sum(upper * outward, axis=-1)))
    return chains, rotations, elevation


def fit_arm(arm, joints, outward, up, fit_clouds, fit_rows, times):
    chains, rotations, elevation = arm_sweep(arm, joints, outward, up, ANGLES_DEG[None])
    cost = np.full((len(joints), len(ANGLES_DEG)), np.inf)
    cost[:, 0] = 0.
    for row in np.flatnonzero(fit_rows & (elevation >= -45.) & (elevation <= 80.)):
        dist = arm_observations(fit_clouds[row], joints[row], chains[row], outward[row])
        if len(dist) < MIN_SUPPORT:
            continue
        loss = np.minimum(dist, .25).mean(axis=0)
        gain = loss[0] - loss[1:]
        eligible = (elevation[row] + ANGLES_DEG[1:] <= 100.) & (gain >= .010 + .00025 * ANGLES_DEG[1:])
        cost[row, 1:] = np.where(eligible, -gain + .00025 * ANGLES_DEG[1:], np.inf)
    chosen = angle_path(cost, times)
    return chosen, chains, rotations[np.arange(len(joints)), chosen]


def parse_peak_window(text):
    try:
        start, first, last, end = (int(x) for x in text.split(':'))
    except ValueError as exc:
        raise argparse.ArgumentTypeError('Expected START:FIRST_PEAK:LAST_PEAK:END') from exc
    if not 0 <= start < first <= last < end:
        raise argparse.ArgumentTypeError('Expected 0 <= START < FIRST_PEAK <= LAST_PEAK < END')
    return start, first, last, end


def peak_phase(windows, times):
    phase = np.zeros(len(times))
    previous_end = -1
    for start, first, last, end in windows:
        if end >= len(times) or start <= previous_end:
            raise ValueError('Peak windows must be disjoint and within the sequence')
        previous_end = end
        if np.diff(times[start:end+1]).max() > .25:
            raise ValueError(f'Timestamp gap inside peak window {start}:{end}')
        rise = (times[start:first] - times[start]) / (times[first] - times[start])
        fall = (times[end] - times[last+1:end+1]) / (times[end] - times[last])
        phase[start:first] = .5 - .5 * np.cos(np.pi * rise)
        phase[first:last+1] = 1.
        phase[last+1:end+1] = .5 - .5 * np.cos(np.pi * fall)
    return phase


def load_ear_positions(model, path, frames, peak_rows):
    # OpenPose BODY25 indexes right ear 17 and left ear 18.
    regressor = np.load(path, allow_pickle=False)
    if regressor.shape != (25, len(model.template_vertices)):
        raise ValueError('Expected a BODY25 joint regressor for this SMPL topology')
    ears = regressor[[18, 17]]
    if not np.isfinite(ears).all() or not np.allclose(ears.sum(axis=1), 1.):
        raise ValueError('Invalid ear landmark rows in the BODY25 regressor')
    positions = np.zeros((len(frames), 2, 3))
    for row in peak_rows:
        positions[row] = ears @ model.world_mesh(frames[row])['vertices']
    return positions


def fit_arm_overhead(arm, joints, outward, up, fit_clouds, fit_rows, windows, phase, ears):
    """Fit one amplitude per peak window with a smooth offset and bilateral height supervision."""
    angles = phase[:, None] * ANGLES_DEG[None]
    chains, rotations, elevation = arm_sweep(arm, joints, outward, up, angles)
    choices = np.zeros(len(joints), dtype=int)
    bands = []
    for start, first, last, end in windows:
        peak = slice(first, last+1)
        height = np.einsum('taki,ti->tak', chains[peak, :, 2:] - ears[peak, None, None], up[peak])
        side = np.einsum('tai,ti->ta', chains[peak, :, 2] - joints[peak, 15, None], outward[peak])
        feasible = ((height[..., 0] >= 0.) & (height[..., 1] >= MIN_HAND_ABOVE_EAR_M) & (side >= .035)).all(axis=0)
        feasible &= (elevation[start:end+1, None] + angles[start:end+1] <= 100.).all(axis=0)
        if not feasible.any():
            raise ValueError(f'No feasible overhead candidate at {first}:{last} for shoulder joint {arm[0]}')
        losses = []
        for row in range(start+1, end):
            if not fit_rows[row] or phase[row] < .5:
                continue
            dist = arm_observations(fit_clouds[row], joints[row], chains[row], outward[row])
            if len(dist) >= MIN_SUPPORT:
                losses.append(np.minimum(dist, .25).mean(axis=0))
        support_weight = min(len(losses) / 6., 1.) if len(losses) >= 2 else 0.
        fit_loss = np.mean(losses, axis=0) if losses else np.zeros(len(ANGLES_DEG))
        # Sparse support can locate a peak without reliably determining how far to raise an arm.
        best = np.where(feasible, support_weight * fit_loss + .0015 * ANGLES_DEG, np.inf).argmin()
        choices[start+1:end] = best
        bands.append(dict(window=[start, first, last, end], angle_degrees=float(ANGLES_DEG[best]),
                          fit_radar_supported_frames=len(losses), fit_radar_weight=support_weight,
                          wrist_above_ear_m=height[:, [0, best], 0].tolist(),
                          hand_above_ear_m=height[:, [0, best], 1].tolist()))
    rows = np.arange(len(joints))
    return choices, chains, rotations[rows, choices], angles[rows, choices], bands


def load_radar(path, frame_count, *, allow_repeats=False):
    points, offsets, time, _, failures = read_radar_csv(path)
    if failures or len(time) != frame_count:
        raise ValueError(f'{path}: expected {frame_count} valid radar rows, found {len(time)} rows, errors {failures[:3]}')
    dt = np.diff(time)
    if (dt < 0).any() or (not allow_repeats and (dt == 0).any()):
        raise ValueError(f'{path}: invalid timestamp order')
    clouds = [points[a:b, :3] for a, b in zip(offsets[:-1], offsets[1:], strict=True)]
    return clouds, time


def ranges(frame_ids):
    return [[int(group[0]), int(group[-1])] for group in np.split(frame_ids, np.flatnonzero(np.diff(frame_ids) != 1) + 1)
            if len(group)]


def audit_arm(clouds, rows, joints, chains, outward, choices):
    pairs = []
    per_frame = []
    for row in rows:
        dist = arm_observations(clouds[row], joints[row], chains[row], outward[row])
        if len(dist):
            dist = dist[:, [0, choices[row]]]
            pairs.append(dist)
            per_frame.append(dist.mean(axis=0))
    if not pairs:
        return dict(frames=0, points=0, median_distance_m=None, p90_distance_m=None,
                    mean_frame_distance_m=None, within_10cm=None)
    pooled = np.concatenate(pairs)
    return dict(frames=len(pairs), points=len(pooled), median_distance_m=np.median(pooled, axis=0).tolist(),
                p90_distance_m=np.quantile(pooled, .90, axis=0).tolist(),
                mean_frame_distance_m=np.mean(per_frame, axis=0).tolist(),
                within_10cm=(pooled <= .10).mean(axis=0).tolist())


def preview(path, ids, rows, original, candidate, lateral, up, radars):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, grid = plt.subplots(len(rows), 2, squeeze=False, figsize=(8, 3.2 * len(rows)))
    for row, panels in zip(rows, grid, strict=True):
        pivot = original[row, 0]
        basis = np.stack([lateral[row], up[row]], axis=1)
        before, after = (original[row] - pivot) @ basis, (candidate[row] - pivot) @ basis
        clouds = [(radar[row] - pivot) @ basis for radar in radars]
        displayed = np.vstack([before, after, *clouds])
        lower, upper = displayed.min(axis=0) - .08, displayed.max(axis=0) + .08
        for idx, (ax, points) in enumerate(zip(panels, clouds, strict=True)):
            ax.scatter(*points.T, s=8, color='#466176', alpha=.45, label='Radar')
            for a, b in FIXED_BONES:
                ax.plot(*before[[a, b]].T, color='#6c7780', lw=1)
            for arm_no, chain in enumerate(ARMS):
                ax.plot(*before[list(chain)].T, '--o', ms=3, color='#bd6527', label='Original' if arm_no == 0 else None)
                ax.plot(*after[list(chain)].T, '-o', ms=3, color='#00766c', label='Candidate' if arm_no == 0 else None)
            ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect='equal',
                   title=f'Frame {ids[row]} · Radar {idx + 1}', xlabel='Lateral (m)', ylabel='Up (m)')
    handles, labels = grid[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 1 - .30 / fig.get_figheight()))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequence-dir', type=Path, required=True)
    parser.add_argument('--smpl-model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the source dataset')
    parser.add_argument('--overhead-window', type=parse_peak_window, action='append', default=[],
                        help='Explicit phase range START:FIRST_PEAK:LAST_PEAK:END, inclusive; repeatable')
    parser.add_argument('--body25-regressor', type=Path, help='EasyMocap BODY25 regressor for overhead ear landmarks')
    args = parser.parse_args()
    if bool(args.overhead_window) != bool(args.body25_regressor):
        parser.error('--overhead-window and --body25-regressor must be supplied together')
    seq = args.sequence_dir.resolve()
    out = args.output.resolve()
    _outside_source(seq.parent, out)
    if out.exists():
        raise FileExistsError(out)
    if not re.fullmatch(r'.+_people1_.+_move_jumpjack_\d+', seq.name):
        raise ValueError(f'Expected a pure single-person jumpjack sequence: {seq}')
    label_path = seq / 'smpl/smpl.json'
    source = json.loads(label_path.read_text(encoding='utf-8-sig'))
    frames = source['frames']
    if not frames or source.get('projected_geometry') is not None:
        raise ValueError('Expected nonempty EasyMocap SMPL labels without projected geometry')
    model = SMPLGeometry(args.smpl_model, surface_points=1)
    parsed = [model._parse_frame(frame) for frame in frames]
    poses, rh, shape, th = (np.stack(part) for part in zip(*(frame[:4] for frame in parsed), strict=True))
    identities, ids = (np.asarray(part) for part in zip(*(frame[4:] for frame in parsed), strict=True))
    if (identities[0] is None or not (identities == identities[0]).all()
            or not np.array_equal(ids, np.arange(len(frames)))):
        raise ValueError('Expected a single stable identity and consecutive zero-based frame IDs')
    radar_paths = [seq / 'pointcloud' / file for file in ('pcdata_aligned.csv', 'pcdata2_aligned.csv')]
    radar1, time1 = load_radar(radar_paths[0], len(frames))
    radar2, time2 = load_radar(radar_paths[1], len(frames), allow_repeats=True)
    skew = np.abs(time1 - time2)
    paired = (skew <= MAX_SKEW_S) & np.r_[True, np.diff(time2) > 0.]
    if paired.mean() < .5:
        raise ValueError('Fewer than half of rows have an eligible dual-radar pair; check alignment')
    original, world_rotation = world_skeleton(model, poses, rh, shape, th)
    sample = len(frames) // 2
    np.testing.assert_allclose(original[sample], model.world_mesh(frames[sample])['joints'], atol=1e-5, rtol=0)
    up = unit(original[:, 12] - original[:, 0])
    side = original[:, 16] - original[:, 17]
    lateral = unit(side - np.sum(side * up, axis=-1, keepdims=True) * up)
    windows = sorted(args.overhead_window)
    if windows:
        phase = peak_phase(windows, time1)
        peak_rows = np.flatnonzero(phase == 1.)
        ears = load_ear_positions(model, args.body25_regressor, frames, peak_rows)
    trial = copy.deepcopy(source)
    new_poses = poses.copy()
    raise_degrees = np.zeros((len(frames), len(ARMS)))
    report = dict(sequence=str(seq), protocol='jumpjack_shoulder_sweep_v1',
                  source_sha256={str(path): _digest_file(path) for path in [label_path, *radar_paths]},
                  smpl_model_sha256=model.metadata['asset_sha256'], fit_radar=2, independent_radar=1,
                  alignment='same row and frame_index, SMPL has no independent timestamps',
                  max_radar_skew_ms=1000. * MAX_SKEW_S, input_frames=len(frames), eligible_pairs=int(paired.sum()),
                  radar_skew_ms=dict(zip(('median', 'p95', 'max'), np.quantile(skew * 1000., [.5, .95, 1.]).tolist())),
                  paired_stats_order=['original', 'candidate'], arms={})
    if windows:
        report.update(protocol='jumpjack_overhead_peaks_v2_support_weighted', overhead_windows=windows,
                      body25_regressor_sha256=_digest_file(args.body25_regressor),
                      min_peak_hand_above_ear_m=MIN_HAND_ABOVE_EAR_M)
    for idx, (arm, name) in enumerate(zip(ARMS, ('left', 'right'), strict=True)):
        outward = lateral if idx == 0 else -lateral
        if windows:
            choices, chains, delta, degrees, bands = fit_arm_overhead(
                arm, original, outward, up, radar2, paired, windows, phase, ears[:, idx])
        else:
            choices, chains, delta = fit_arm(arm, original, outward, up, radar2, paired, time1)
            degrees = ANGLES_DEG[choices]
        rows = np.flatnonzero(degrees > 0.)
        joint = arm[0]
        parent = world_rotation[rows, model._asset['parents'][joint]]
        new_global = delta[rows] @ world_rotation[rows, joint]
        if len(rows):
            new_poses[rows, joint] = Rotation.from_matrix(parent.transpose(0, 2, 1) @ new_global).as_rotvec()
        raise_degrees[:, idx] = degrees
        report['arms'][name] = dict(changed_ranges_inclusive=ranges(ids[rows]), changed_frames=len(rows),
                                    max_raise_degrees=float(degrees.max()),
                                    radar1=audit_arm(radar1, rows, original, chains, outward, choices),
                                    radar2=audit_arm(radar2, rows, original, chains, outward, choices))
        if windows:
            matched_peaks = peak_rows[paired[peak_rows]]
            report['arms'][name].update(overhead_peaks=bands, radar1_peaks=audit_arm(
                radar1, matched_peaks, original, chains, outward, choices))
    rows = np.flatnonzero((raise_degrees > 0.).any(axis=1))
    report['changed_ranges_inclusive'] = ranges(ids[rows])
    report['changed_frames'] = len(rows)
    if len(rows):
        after, _ = world_skeleton(model, new_poses, rh, shape, th)
        fixed = [j for j in range(24) if all(j not in arm[1:] for arm in ARMS)]
        np.testing.assert_allclose(after[:, fixed], original[:, fixed], atol=1e-9, rtol=0)
        for row in rows:
            person = trial['frames'][row]['persons'][0]
            person['poses'] = new_poses[row].reshape(np.asarray(person['poses']).shape).tolist()
        sample = rows[len(rows) // 2]
        np.testing.assert_allclose(after[sample], model.world_mesh(trial['frames'][sample])['joints'], atol=1e-5, rtol=0)
        if windows:
            take = np.unique([*((first+last)//2 for _, first, last, _ in windows), windows[-1][1]])
        else:
            take = np.unique(np.r_[rows[[0, -1]], raise_degrees[:, raise_degrees.any(axis=0)].argmax(axis=0)])
        report['preview_frame_indices'] = ids[take].tolist()
        report['candidate_smpl'] = f'{seq.name}/smpl/smpl.json'
    else:
        report['candidate_smpl'] = None
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{out.name}-', dir=out.parent) as staging:
        result = Path(staging) / 'result'
        result.mkdir()
        if len(rows):
            preview(result / 'same_frame_comparison.png', ids, take, original, after, lateral, up, (radar1, radar2))
            _json_write(result / report['candidate_smpl'], trial)
        _json_write(result / 'report.json', report)
        result.rename(out)
    print(f'{len(rows)} candidate frames; report: {out / "report.json"}')


if __name__ == '__main__':
    main()
