"""Recover MM-Fi SMPL with LiveHPS and optional keypoint/LiDAR refinement."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

import h5py
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import normalize

from .evaluate_mmfi_v5 import FPS, MMFI_JOINTS, SMPL_JOINTS, crop_geometry_inputs, fit_lidar_smpl
from .geometry import SMPLGeometry, _digest_file, _load_asset
from .mmfi_mount import LIDAR_FLOOR_PLANES
from .pack_mmfi_lidar import LIDAR_FILE, LIDAR_PROTOCOL, read_sequence
from .prepare import _json_write, _outside_source
from .prepare_mmfi import FRAMES
from .train import resolve_device


WINDOW = 32
STRIDE = 16
POINTS = 256


def load_livehps(repo, checkpoint, device):
    path = repo.resolve() / 'models.py'
    if not path.is_file():
        raise FileNotFoundError(f'Expected the official LiveHPS checkout at {repo}')
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Missing LiveHPS checkpoint: {checkpoint}')
    spec = importlib.util.spec_from_file_location('livehps_upstream_models', path)
    upstream = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(upstream)
    finally:
        sys.path.pop(0)
    # Same architecture and key filtering as upstream's LiveHPS() and load_GPUS().
    model = upstream.ModelNet_shape(
        upstream.PBT(k=72, channel=3), upstream.SMPL_trans(in_c=1027),
        upstream.CPO(in_c=1096, hidden=1283, out_c=3, kp_num=24),
        upstream.CPO(in_c=1096, hidden=1283, out_c=6, kp_num=24),
        upstream.CPO(in_c=1096, hidden=1283, out_c=6, kp_num=24, shape=True))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    if not isinstance(state, dict):
        raise ValueError('Expected a LiveHPS state dictionary')
    model.load_state_dict({key.removeprefix('module.'): value for key, value in state.items()
                           if 'sa2' not in key.split('.')}, strict=True)
    return model.to(device).eval()


def extract_human(clouds, sequence):
    """Remove floor returns and track a connected component using LiDAR alone."""
    a, b, c = LIDAR_FLOOR_PLANES[sequence.split('/')[0]]
    normal = np.array([-a, -b, 1.])
    normal_length = np.linalg.norm(normal)
    activity = np.array([3., 0.])
    previous = activity
    result = []
    for frame_id, cloud in enumerate(clouds, 1):
        if not np.isfinite(cloud).all():
            raise ValueError(f'{sequence} frame {frame_id}: nonfinite LiDAR returns')
        height = (cloud @ normal - c) / normal_length
        points = cloud[(height >= .07) & (height <= 2.4) & (np.abs(cloud[:, 1]) <= 1.65)]
        if len(points) < 20:
            raise ValueError(f'{sequence} frame {frame_id}: fewer than 20 above-floor LiDAR returns')
        pairs = cKDTree(points).query_pairs(.23, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                           shape=(len(points), len(points)))
        _, labels = connected_components(graph, directed=False)
        counts = np.bincount(labels)
        best_score = -np.inf
        person = None
        for component in np.flatnonzero(counts >= 20):
            group = points[labels == component]
            center = np.median(group[:, :2], axis=0)
            span = np.ptp(group[:, 2])
            if span < .45:
                continue
            distance = np.linalg.norm(center - previous)
            activity_distance = np.linalg.norm(center - activity)
            score = len(group) * min(span, 1.5) / (1. + 5. * distance**2 + activity_distance**2)
            if score > best_score:
                best_score, person = score, group
        if person is None:
            raise ValueError(f'{sequence} frame {frame_id}: no human-sized LiDAR cluster')
        previous = np.median(person[:, :2], axis=0)
        result.append(person.astype(np.float32))
    return result


def sample_points(points):
    if len(points) <= POINTS:
        return points[np.arange(POINTS) % len(points)]
    selected = np.empty(POINTS, dtype=np.int64)
    distances = np.full(len(points), np.inf)
    index = np.argmax(np.sum(points**2, axis=1))
    for i in range(POINTS):
        selected[i] = index
        np.minimum(distances, np.sum((points - points[index])**2, axis=1), out=distances)
        index = np.argmax(distances)
    return points[selected]


def recover_frames(model, asset, clouds, device, batch_size):
    centers = np.stack([cloud.mean(axis=0) for cloud in clouds])
    samples = np.stack([sample_points(cloud - center) for cloud, center in zip(clouds, centers, strict=True)])
    if len(clouds) < WINDOW:
        raise ValueError('LiveHPS requires at least 32 contiguous frames')
    last = len(clouds) - WINDOW
    starts = sorted(set(range(0, last + 1, STRIDE)) | {last})
    blend = np.minimum(np.arange(1, WINDOW + 1), np.arange(WINDOW, 0, -1))
    rotation_sum = np.zeros((len(clouds), 24, 3, 3))
    pelvis_sum = np.zeros_like(centers, dtype=np.float64)
    weights = np.zeros(len(clouds))
    shapes = []
    with torch.inference_mode():
        for offset in range(0, len(starts), batch_size):
            windows = [slice(start, start + WINDOW) for start in starts[offset:offset + batch_size]]
            tensor = torch.as_tensor(np.stack([samples[window] for window in windows]), device=device)
            _, pose, betas, translation = model(tensor)
            pose = pose.reshape(len(windows), WINDOW, 24, 6)
            first = normalize(pose[..., :3], dim=-1)
            second_raw = pose[..., 3:]
            second = normalize(second_raw - (first * second_raw).sum(-1, keepdim=True) * first, dim=-1)
            # PyTorch3D's rotation_6d_to_matrix stores the first two matrix rows.
            matrices = torch.stack((first, second, torch.linalg.cross(first, second)), dim=-2).cpu().numpy()
            offsets = translation.reshape(len(windows), WINDOW, 3).cpu().numpy()
            beta = betas.reshape(len(windows), 10).cpu().numpy()
            if not (np.isfinite(matrices).all() and np.isfinite(offsets).all() and np.isfinite(beta).all()
                    and np.all(np.linalg.det(matrices) > .99)):
                raise ValueError('Invalid LiveHPS pose, shape, or translation')
            for window, rotation, translation, shape in zip(windows, matrices, offsets, beta, strict=True):
                rotation_sum[window] += rotation * blend[:, None, None, None]
                pelvis_sum[window] += (translation + centers[window]) * blend[:, None]
                weights[window] += blend
                shapes.append(shape)
    # Orthogonalize the weighted overlap average to a proper rotation.
    u, _, vh = np.linalg.svd(rotation_sum)
    u[..., :, -1] *= np.linalg.det(u @ vh)[..., None]
    rotations = u @ vh
    pelvis = pelvis_sum / weights[:, None]
    shape = np.median(shapes, axis=0)
    shaped = asset['v_template'] + np.einsum('vck,k->vc', asset['shapedirs'], shape)
    rest_pelvis = asset['J_regressor'][0] @ shaped
    translation = pelvis - rotations[:, 0] @ rest_pelvis
    axes = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 24, 3)
    frames = []
    for i, (pose, th) in enumerate(zip(axes, translation, strict=True), 1):
        rh = pose[0].copy()
        pose[0] = 0.
        frames.append(dict(frame_index=i, persons=[dict(id=0, poses=pose.ravel().tolist(),
                           shapes=shape.tolist(), Rh=rh.tolist(), Th=th.tolist())]))
    return frames


def refine_frames(asset, initial, labels, clouds, device, joint_steps, lidar_steps):
    refined, diagnostics = [], []
    shape = None
    frame_ids = np.arange(1, len(initial) + 1)
    for start in range(0, len(initial), WINDOW):
        block = slice(start, start + WINDOW)
        frames, fit = fit_lidar_smpl(asset, frame_ids[block], labels[block], clouds[block],
                                     device, joint_steps, lidar_steps, initial_frames=initial[block],
                                     fixed_shape=shape, min_lidar_points=20)
        shape = frames[0]['persons'][0]['shapes']
        refined.extend(frames)
        diagnostics.append(dict(first_frame=start + 1, **fit))
    return refined, diagnostics


def compare_to_observations(geometry, frames, labels, clouds):
    if [frame['frame_index'] for frame in frames] != list(range(1, len(labels) + 1)):
        raise ValueError('Evaluation requires the same original frame IDs for all fits')
    target = labels[:, MMFI_JOINTS]
    estimates, lidar_errors = [], []
    for frame, cloud in zip(frames, clouds, strict=True):
        mesh = geometry.world_mesh(frame)
        estimates.append(mesh['joints'][list(SMPL_JOINTS)])
        if len(cloud):
            lidar_errors.append(cKDTree(mesh['vertices']).query(cloud)[0])
    predicted = np.stack(estimates)
    error = np.linalg.norm(predicted - target, axis=-1)
    ends = [MMFI_JOINTS.index(i) for i in (3, 6, 13, 16)]
    velocity_error = FPS * np.linalg.norm(np.diff(predicted, axis=0) - np.diff(target, axis=0), axis=-1)
    per_frame = error.mean(axis=1)
    return dict(joint_mean_m=float(per_frame.mean()), joint_p90_frame_m=float(np.quantile(per_frame, .9)),
                pelvis_mean_m=float(error[:, 0].mean()), wrist_ankle_mean_m=float(error[:, ends].mean()),
                joint_velocity_error_mean_mps=float(velocity_error.mean()),
                lidar_to_vertex_mean_m=float(np.concatenate(lidar_errors).mean()) if lidar_errors else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output', 'livehps-repo', 'checkpoint', 'smpl-model'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--baseline-fits', type=Path)
    parser.add_argument('--sequence', action='append', required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--joint-steps', type=int, default=80)
    parser.add_argument('--lidar-steps', type=int, default=60)
    args = parser.parse_args(argv)
    if min(args.batch_size, args.joint_steps, args.lidar_steps) < 1:
        parser.error('Batch size and fitting step counts must be positive')
    _outside_source(args.root, args.output)
    if args.baseline_fits:
        _outside_source(args.baseline_fits, args.output)
    source = args.root / LIDAR_FILE
    names = sorted(set(args.sequence))
    with h5py.File(source, 'r') as lidar:
        if lidar.attrs.get('protocol') != LIDAR_PROTOCOL or lidar.attrs.get('frames_per_sequence') != FRAMES:
            raise ValueError(f'Unexpected packed LiDAR format: {source}')
        for name in names:
            if not re.fullmatch(r'E0[1-4]/S(?:0[1-9]|[1-3][0-9]|40)/A(?:0[1-9]|1[0-9]|2[0-7])', name) or name not in lidar:
                parser.error(f'Unknown MM-Fi sequence: {name}')
            if args.baseline_fits and not (args.baseline_fits / name / 'smpl/smpl.json').is_file():
                parser.error(f'Missing existing SMPL fit for {name}')
        provenance = dict(lidar_path=str(source.resolve()), lidar_point_record_sha256=str(lidar.attrs['point_record_sha256']),
                          smpl_asset_sha256=_digest_file(args.smpl_model), livehps_checkpoint_sha256=_digest_file(args.checkpoint),
                          fps=FPS, frames_per_sequence=FRAMES, window=WINDOW, stride=STRIDE, points_per_frame=POINTS)
    pure_provenance = dict(protocol='mmfi_livehps_lidar_only_v1', **provenance)
    hybrid_provenance = dict(protocol='mmfi_livehps_lidar_keypoints_v1', **provenance, chunk_frames=WINDOW,
                             joint_steps=args.joint_steps, lidar_steps=args.lidar_steps, min_lidar_points=20)
    device = resolve_device(args.device)
    torch.set_num_threads(4)
    model = load_livehps(args.livehps_repo, args.checkpoint, device)
    asset = _load_asset(args.smpl_model)
    geometry = SMPLGeometry(args.smpl_model, surface_points=6)
    args.output.mkdir(parents=True, exist_ok=False)
    _json_write(args.output / 'lidar_only/manifest.json', pure_provenance)
    _json_write(args.output / 'refined/manifest.json', hybrid_provenance)
    report = {}
    for name in names:
        lidar, keypoints = read_sequence(source, name)
        human = extract_human(lidar, name)
        pure = recover_frames(model, asset, human, device, args.batch_size)
        _json_write(args.output / 'lidar_only' / name / 'smpl/smpl.json',
                    dict(sequence=name, provenance=pure_provenance, frames=pure))
        labels, cropped = crop_geometry_inputs(keypoints, lidar, np.arange(1, FRAMES + 1), min_lidar_points=0)
        refined, chunks = refine_frames(asset, pure, labels, cropped, device, args.joint_steps, args.lidar_steps)
        _json_write(args.output / 'refined' / name / 'smpl/smpl.json',
                    dict(sequence=name, provenance=hybrid_provenance, frames=refined, chunks=chunks))
        summary = dict(livehps=compare_to_observations(geometry, pure, labels, cropped),
                       refined=compare_to_observations(geometry, refined, labels, cropped),
                       pure_lidar_points_per_frame=[len(cloud) for cloud in human])
        if args.baseline_fits:
            baseline = json.loads((args.baseline_fits / name / 'smpl/smpl.json').read_text(encoding='utf-8'))
            if baseline.get('sequence') != name or baseline['provenance']['smpl_asset_sha256'] != provenance['smpl_asset_sha256']:
                raise ValueError(f'{name}: baseline has a different sequence ID or SMPL asset')
            summary['baseline'] = compare_to_observations(geometry, baseline['frames'], labels, cropped)
        report[name] = summary
        _json_write(args.output / 'comparison.json', report)
        print(name, {key: row['joint_mean_m'] for key, row in summary.items() if isinstance(row, dict)}, flush=True)


if __name__ == '__main__':
    main()
