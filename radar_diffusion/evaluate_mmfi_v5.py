"""Run a zero-shot V5 XYZ pilot using an SMPL fit to synchronized E04 LiDAR and joints."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import smooth_l1_loss

from .data import smpl_features, standardize_features, standardize_geometry
from .geometry import SMPLGeometry, _load_asset
from .physics_visibility import assign_faces_to_regions, visibility_evidence
from .prepare import _json_write, _outside_source
from .sample import _save_npz_atomic
from .sampling_grid import SamplingGrid, SamplingGridConfig
from .train import load_model_checkpoint, make_generator, resolve_device


MMFI_JOINTS = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16)
SMPL_JOINTS = (0, 2, 5, 8, 1, 4, 7, 6, 12, 15, 16, 18, 20, 17, 19, 21)
RADAR_POSITION = (0., 0., 0.)
RADAR_FORWARD = (1., 0., 0.)
FPS = 10.


def unit(vector):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError('Degenerate body-frame keypoint directions')
    return vector / norm


def load_geometry_inputs(sequence, frame_ids):
    labels = np.load(sequence / 'ground_truth.npy', allow_pickle=False)[frame_ids - 1]
    lidar = [np.fromfile(sequence / 'lidar' / f'frame{frame:03}.bin', dtype='<f8').reshape(-1, 3)
             for frame in frame_ids]
    return crop_geometry_inputs(labels, lidar, frame_ids)


def crop_geometry_inputs(labels, lidar_frames, frame_ids, *, min_lidar_points=20):
    labels = labels[..., [2, 0, 1]].astype(np.float32) * np.array([1, -1, -1], np.float32)
    if not np.isfinite(labels).all():
        raise ValueError('Nonfinite MM-Fi keypoints')
    clouds = []
    for frame, joints, lidar in zip(frame_ids, labels, lidar_frames, strict=True):
        margin = np.array([.25, .25, .12])
        inside = np.all((lidar >= joints.min(0) - margin) & (lidar <= joints.max(0) + margin), axis=-1)
        lidar = lidar[inside]
        near = np.linalg.norm(lidar[:, None] - joints[None], axis=-1).min(axis=1) < .33
        lidar = lidar[near]
        if len(lidar) < min_lidar_points:
            raise ValueError(f'Fewer than {min_lidar_points} LiDAR human returns in frame {frame}')
        clouds.append(lidar.astype(np.float32))
    return labels, clouds


def fit_lidar_smpl(asset, frame_ids, labels, clouds, device, joint_steps, lidar_steps, *,
                   fixed_shape=None, min_lidar_points=1, initial_frames=None):
    from smplx.lbs import batch_rodrigues, lbs

    def array(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    n = len(labels)
    lidar_counts = [len(cloud) for cloud in clouds]
    eligible_clouds = [len(cloud) >= min_lidar_points for cloud in clouds]
    width = max((count for count, eligible in zip(lidar_counts, eligible_clouds, strict=True)
                 if eligible), default=1)
    observation = np.zeros((n, width, 3), np.float32)
    mask = np.zeros((n, width), bool)
    for i, (cloud, eligible) in enumerate(zip(clouds, eligible_clouds, strict=True)):
        if eligible:
            observation[i, :len(cloud)] = cloud
            mask[i, :len(cloud)] = True
    lidar_available = any(eligible_clouds)
    observation = array(observation)
    mask = torch.from_numpy(mask).to(device)
    target = array(labels[:, MMFI_JOINTS])
    template = array(asset['v_template'])
    shapes = array(asset['shapedirs'])
    pose_basis = array(asset['posedirs'].reshape(-1, 207).T)
    weights = array(asset['weights'])
    regressor = array(asset['J_regressor'])
    parents = torch.from_numpy(asset['parents']).to(device)
    if initial_frames is None:
        left = unit((labels[:, 4] - labels[:, 1]) + (labels[:, 11] - labels[:, 14]))
        up = labels[:, 8] - labels[:, 0]
        up = unit(up - np.sum(left * up, axis=-1, keepdims=True) * left)
        base_rotation = array(np.stack((left, up, np.cross(left, up)), axis=-1))
        pose_init = torch.zeros(n, 23, 3, device=device)
        pelvis_init = array(labels[:, 0])
        shape_init = torch.zeros(1, 10, device=device)
    else:
        if [int(frame['frame_index']) for frame in initial_frames] != list(frame_ids):
            raise ValueError('Initial SMPL frames must match the fitted frame IDs')
        people = [frame['persons'][0] for frame in initial_frames]
        base_rotation = array(Rotation.from_rotvec([p['Rh'] for p in people]).as_matrix())
        poses = array([p['poses'] for p in people]).reshape(n, 24, 3)
        if torch.count_nonzero(poses[:, 0]):
            raise ValueError('Initial SMPL must store the root rotation in Rh')
        pose_init = poses[:, 1:]
        initial_shapes = array([p['shapes'] for p in people]).reshape(n, 10)
        shape_init = initial_shapes[:1]
        root_shape_basis = torch.einsum('v,vck->ck', regressor[0], shapes)
        rest_roots = regressor[0] @ template + initial_shapes @ root_shape_basis.T
        pelvis_init = array([p['Th'] for p in people]) + (base_rotation @ rest_roots[..., None]).squeeze(-1)
    pose = pose_init.detach().clone().requires_grad_()
    delta = torch.zeros(n, 3, device=device, requires_grad=True)
    pelvis = pelvis_init.detach().clone().requires_grad_()
    betas = (shape_init.detach().clone().requires_grad_() if fixed_shape is None
             else array(fixed_shape).reshape(1, 10))
    zero_root = torch.zeros(n, 1, 3, device=device)
    batch = torch.arange(n, device=device)[:, None]

    def body():
        vertices, joints = lbs(betas.expand(n, -1), torch.cat((zero_root, pose), dim=1).flatten(1),
                                template, shapes, pose_basis, regressor, parents, weights)
        rotation = batch_rodrigues(delta) @ base_rotation
        translation = pelvis - (joints[:, :1] @ rotation.mT).squeeze(1)
        return vertices @ rotation.mT + translation[:, None], joints @ rotation.mT + translation[:, None], rotation, translation

    def lidar_distances(vertices):
        with torch.no_grad():
            nearest = torch.cdist(observation, vertices.detach()).argmin(-1)
        return torch.linalg.vector_norm(vertices[batch, nearest] - observation, dim=-1)

    with torch.no_grad():
        initial_vertices, initial_joints, _, _ = body()
        initial_joints_m = float(torch.linalg.vector_norm(initial_joints[:, SMPL_JOINTS] - target, dim=-1).mean())
        initial_lidar_m = float(lidar_distances(initial_vertices)[mask].mean()) if lidar_available else None
    parameters = [pose, delta, pelvis]
    if betas.requires_grad:
        parameters.append(betas)
    optimizer = torch.optim.Adam(parameters, lr=.025)
    for step in range(joint_steps + lidar_steps):
        optimizer.zero_grad()
        vertices, joints, _, _ = body()
        joint_loss = smooth_l1_loss(joints[:, SMPL_JOINTS], target, beta=.05)
        loss = (joint_loss + .0007 * (pose - pose_init).square().mean()
                + .0003 * (betas - shape_init).square().mean())
        loss = loss + .001 * delta.square().mean()
        if n > 1:
            loss = loss + .002 * (pose[1:] - pose[:-1]).square().mean()
        if lidar_available and step >= joint_steps:
            loss = loss + .35 * smooth_l1_loss(lidar_distances(vertices)[mask],
                                               torch.zeros_like(observation[..., 0][mask]), beta=.08)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        vertices, joints, rotations, translations = body()
        joint_error = torch.linalg.vector_norm(joints[:, SMPL_JOINTS] - target, dim=-1)
        lidar_error = lidar_distances(vertices)[mask] if lidar_available else None
        if not torch.isfinite(vertices).all() or not torch.isfinite(joint_error).all():
            raise ValueError('Nonfinite SMPL fit')
        roots = Rotation.from_matrix(rotations.cpu().numpy()).as_rotvec()
        params = torch.cat((zero_root, pose), 1).flatten(1).cpu().numpy()
        translations = translations.cpu().numpy()
        beta = betas[0].cpu().tolist()
        diagnostics = dict(initial_joints_mean_m=initial_joints_m, initial_lidar_to_vertex_mean_m=initial_lidar_m,
                           fitted_joints_mean_m=float(joint_error.mean()),
                           fitted_lidar_to_vertex_mean_m=float(lidar_error.mean()) if lidar_available else None,
                           fitted_lidar_to_vertex_median_m=float(lidar_error.median()) if lidar_available else None,
                           per_frame_joint_mean_m=joint_error.mean(1).cpu().tolist(),
                           lidar_points_per_frame=lidar_counts,
                           joint_only_frames=[int(frame) for frame, eligible in zip(frame_ids, eligible_clouds, strict=True)
                                              if not eligible])
    fitted = [dict(frame_index=int(frame), persons=[dict(id=0, poses=local.tolist(),
                   shapes=beta, Rh=root.tolist(), Th=th.tolist())])
              for frame, local, root, th in zip(frame_ids, params, roots, translations, strict=True)]
    return fitted, diagnostics


def generate(model, checkpoint, normalization, geometry, fitted, indices, device, steps, seed):
    config = model.config
    times = np.array([frame['frame_index'] for frame in fitted]) / FPS
    raw, centers, valid, _, _ = smpl_features(fitted, times, radar_position=RADAR_POSITION)
    encoded = geometry.encode(fitted, times, radar_position=RADAR_POSITION, radar_direction=RADAR_FORWARD)
    if not valid.all() or not encoded['geometry_valid'].all() or not encoded['surface_velocity_valid'][indices].all():
        raise ValueError('SMPL fit contains invalid motion context')
    standardized = standardize_features(raw, normalization)
    half = config.window // 2
    frames = np.stack([standardized[i - half:i + half + 1] for i in indices])
    conditions = {'center': centers[indices],
                  'joint_features': standardize_geometry(np.stack([
                      encoded['joint_features'][i - half:i + half + 1] for i in indices]), normalization),
                  'surface_features': standardize_geometry(encoded['surface_features'][indices], normalization)}
    if config.context_frames:
        conditions.update(context_features=standardized[1:], context_center=centers[1:])
    physics = checkpoint['physics']
    grid = SamplingGrid(SamplingGridConfig(**(physics['grid'] | {'origin_csv_m': RADAR_POSITION})))
    regions = assign_faces_to_regions(geometry.template_vertices, geometry.faces, geometry.face_indices)
    region_features, global_features = [], []
    for i in indices:
        mesh = geometry.world_mesh(fitted[i])
        vertices = mesh['vertices'][:, [1, 2, 0]] * np.array([-1, 1, -1])
        evidence = visibility_evidence(vertices, mesh['faces'], RADAR_POSITION, grid,
            supersample=physics['sampling']['supersample'], face_region=regions['face_region'],
            anchor_faces=geometry.face_indices, occlusion_tolerance_m=physics['sampling']['occlusion_tolerance_m'])
        if not evidence['valid']:
            raise ValueError(f'No visible mesh at frame {fitted[i]["frame_index"]}')
        region_features.append(evidence['region_features'])
        global_features.append(evidence['global_features'])
    for prefix, values in (('region', region_features), ('global', global_features)):
        pn = physics['normalization']
        conditions[f'physics_{prefix}_features'] = (np.stack(values) - np.asarray(pn[prefix + '_mean'])) / np.asarray(pn[prefix + '_scale'])

    def batch(value):
        return torch.as_tensor(value, dtype=torch.float32, device=device).unsqueeze(0)

    conditions = {key: batch(value) for key, value in conditions.items()}
    result = model.sample(batch(frames), **conditions, steps=steps, decision='mode',
                          generator=make_generator(device, seed))
    world = result['points'] * normalization['xyz_scale'] + conditions['center'][:, :, None]
    mask = result['mask'][0]
    if not torch.isfinite(world[0][mask]).all():
        raise ValueError('Nonfinite generated points')
    return world[0][mask].cpu().numpy(), result['counts'][0].cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'smpl-model', 'checkpoint', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--sequence', default='E04/S31/A01')
    parser.add_argument('--first-frame', type=int, default=100)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261201)
    parser.add_argument('--joint-steps', type=int, default=80)
    parser.add_argument('--lidar-steps', type=int, default=60)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args(argv)
    sequence = args.root / args.sequence
    if not sequence.resolve().is_relative_to(args.root.resolve() / 'E04') or min(args.joint_steps, args.lidar_steps) < 1:
        parser.error('Choose an E04 sequence and positive fitting steps')
    _outside_source(args.root, args.output)
    device = resolve_device(args.device)
    torch.set_num_threads(4)
    model, checkpoint, normalization = load_model_checkpoint(args.checkpoint, device)
    model.eval()
    if model.config.architecture != 'radar_temporal_v5':
        raise ValueError('Expected a temporal V5 checkpoint')
    config = model.config
    length = config.context_frames or config.window + config.clip_frames - 1
    offset = (length - config.clip_frames) // 2
    frame_ids = np.arange(args.first_frame - offset - 1, args.first_frame - offset + length)
    if frame_ids[0] < 1 or frame_ids[-1] > 297:
        raise ValueError('The requested V5 context extends beyond the MM-Fi sequence')
    geometry = SMPLGeometry(args.smpl_model, surface_points=config.surface_points, surface_velocity=True)
    if geometry.metadata['asset_sha256'] != checkpoint['geometry']['asset_sha256']:
        raise ValueError('SMPL template differs from the V5 checkpoint')
    labels, clouds = load_geometry_inputs(sequence, frame_ids)
    fitted, fit = fit_lidar_smpl(_load_asset(args.smpl_model), frame_ids, labels, clouds, device,
                                 args.joint_steps, args.lidar_steps)
    target_indices = np.arange(offset + 1, offset + 1 + config.clip_frames)
    folder = args.output / args.sequence
    selected = frame_ids[target_indices]
    meta = dict(sequence=args.sequence, source='SMPL fitted to cropped LiDAR and MM-Fi 3D keypoints',
                range_frames=[int(frame_ids[0]), int(frame_ids[-1])], predicted_frame_ids=selected.tolist(),
                fit=fit, radar_origin_m=RADAR_POSITION, radar_forward=RADAR_FORWARD, fps=FPS,
                checkpoint=str(args.checkpoint), checkpoint_step=checkpoint['step'], steps=args.steps, seed=args.seed)
    _json_write(folder / 'smpl_fit.json', dict(meta, frames=fitted))
    print(f'SMPL fit saved: {fit["fitted_joints_mean_m"]:.4f} m joints, '
          f'{fit["fitted_lidar_to_vertex_mean_m"]:.4f} m LiDAR-to-vertex', flush=True)
    points, counts = generate(model, checkpoint, normalization, geometry, fitted, target_indices,
                              device, args.steps, args.seed)
    _save_npz_atomic(folder / 'predictions.npz', frame_indices=selected,
                     generated_points=points, generated_offsets=np.r_[0, counts.cumsum()])
    print(f'V5 predictions saved for frames {selected.tolist()}, point counts {counts.tolist()}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
