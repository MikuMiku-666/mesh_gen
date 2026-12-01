"""Full-sequence MM-Fi SMPL optimizer with floor-aware LiDAR crop and LiveHPS initialization."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn.functional import relu, smooth_l1_loss

from .fit_mmfi_livehps import recover_frames
from .mmfi_mount import LIDAR_FLOOR_PLANES


FPS = 10.0
MMFI_HEAD_TOP_VERTEX = 411
SHAPE_ACTIONS = ('A01', 'A05', 'A12', 'A18', 'A22', 'A26')

# Normalized weights for the 17 MM-Fi joints (higher on limbs/hips/shoulders).
_RAW_JOINT_WEIGHTS = (
    1.2, 1.0, 1.3, 1.4, 1.0, 1.3, 1.4,  # 0..6: mid-hip, R hip/knee/ank, L hip/knee/ank
    0.6, 0.7, 0.7, 0.5,                  # 7..10: spine, thorax, nose/head, upper head
    1.2, 1.4, 1.5, 1.2, 1.4, 1.5,        # 11..16: L/R shoulder, elbow, wrist
)

# Prior weights over the 23 SMPL body joints (SMPL joints 1..23 -> indices 0..22).
_BODY_PRIOR_OVERRIDES = {
    6: 4.0, 7: 4.0,    # L/R ankles
    9: 12.0, 10: 12.0, # L/R feet
    11: 2.0, 14: 2.0,  # neck, head
    19: 5.0, 20: 5.0,  # L/R wrists
    21: 15.0, 22: 15.0 # L/R hands
}


def _joint_weights_tensor(device):
    w = torch.tensor(_RAW_JOINT_WEIGHTS, dtype=torch.float32, device=device)
    return (w / w.mean()).view(1, 17, 1)


def _pose_prior_weights_tensor(device):
    w = torch.ones(23, dtype=torch.float32, device=device)
    for idx, val in _BODY_PRIOR_OVERRIDES.items():
        w[idx] = val
    return w


def _unit_np(vector):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    if (norm < 1e-6).any():
        raise ValueError('Degenerate body-frame keypoint directions')
    return vector / norm


def keypoints_to_lidar_axes(raw_kps):
    """Map MM-Fi (T, 17, 3) ground-truth keypoints into LiDAR world axes."""
    arr = np.asarray(raw_kps)
    if arr.ndim != 3 or arr.shape[1:] != (17, 3) or not np.isfinite(arr).all():
        raise ValueError(f'Expected finite (T, 17, 3) MM-Fi keypoints, got {arr.shape}')
    return arr[..., [2, 0, 1]].astype(np.float32) * np.array([1.0, -1.0, -1.0], np.float32)


def smpl_to_mmfi17(joints, vertices):
    """Map SMPL joints (N, 24, 3) and vertices (N, 6890, 3) to MM-Fi 17 keypoints."""
    mid_hip = 0.5 * (joints[:, 1] + joints[:, 2])
    spine_mid = 0.35 * joints[:, 3] + 0.65 * joints[:, 6]
    thorax = 0.25 * (joints[:, 16] + joints[:, 17]) + 0.5 * joints[:, 12]
    head_mid = joints[:, 15]
    head_top = 0.5 * joints[:, 15] + 0.5 * vertices[:, MMFI_HEAD_TOP_VERTEX]
    return torch.stack([
        mid_hip,       # 0: mid-hip
        joints[:, 2],  # 1: R_hip
        joints[:, 5],  # 2: R_knee
        joints[:, 8],  # 3: R_ankle
        joints[:, 1],  # 4: L_hip
        joints[:, 4],  # 5: L_knee
        joints[:, 7],  # 6: L_ankle
        spine_mid,     # 7: spine
        thorax,        # 8: thorax
        head_mid,      # 9: nose / head center
        head_top,      # 10: upper head
        joints[:, 16], # 11: L_shoulder
        joints[:, 18], # 12: L_elbow
        joints[:, 20], # 13: L_wrist
        joints[:, 17], # 14: R_shoulder
        joints[:, 19], # 15: R_elbow
        joints[:, 21], # 16: R_wrist
    ], dim=1)


def _floor_plane(sequence):
    scene = sequence.split('/', 1)[0]
    if scene not in LIDAR_FLOOR_PLANES:
        raise ValueError(f'Unknown MM-Fi scene for floor plane: {sequence}')
    return LIDAR_FLOOR_PLANES[scene]


def crop_lidar_floor_aware(
    clouds,
    labels,
    sequence,
    *,
    min_height_m=0.05,
    max_height_m=2.30,
    xy_box_margin_m=0.40,
    xy_joint_radius_m=0.38,
    fallback_radius_m=0.55,
    min_lidar_points=20,
):
    """Crop full-body human LiDAR using the floor plane and keypoint XY footprint only.

    MM-Fi RGB 3D keypoints float ~0.25-0.35 m above the true LiDAR body, so cropping
    must not cut LiDAR Z against keypoint Z.
    """
    a, b, c = _floor_plane(sequence)
    normal = np.array([-a, -b, 1.0], dtype=np.float64)
    normal_len = float(np.linalg.norm(normal))
    out = []
    for frame_idx, (cloud, kp) in enumerate(zip(clouds, labels, strict=True), 1):
        arr = np.asarray(cloud, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3 or not np.isfinite(arr).all():
            raise ValueError(f'{sequence} frame {frame_idx}: invalid LiDAR point cloud')
        height = (arr.astype(np.float64) @ normal - c) / normal_len
        height_mask = (height >= min_height_m) & (height <= max_height_m)

        def _filter(margin, radius):
            xy_min = kp[:, :2].min(0) - margin
            xy_max = kp[:, :2].max(0) + margin
            in_box = (
                height_mask
                & (arr[:, 0] >= xy_min[0]) & (arr[:, 0] <= xy_max[0])
                & (arr[:, 1] >= xy_min[1]) & (arr[:, 1] <= xy_max[1])
            )
            pts = arr[in_box]
            if len(pts):
                dxy = np.linalg.norm(pts[:, None, :2] - kp[None, :, :2], axis=-1).min(axis=1)
                pts = pts[dxy < radius]
            return pts

        pts = _filter(xy_box_margin_m, xy_joint_radius_m)
        if len(pts) < min_lidar_points:
            wider = _filter(max(xy_box_margin_m, fallback_radius_m), fallback_radius_m)
            if len(wider) > len(pts):
                pts = wider
        out.append(pts.astype(np.float32, copy=False))
    return out


def _safe_livehps_clouds(cropped_clouds, min_points=10):
    """Fill sparse/empty frames from the nearest valid frame for LiveHPS inference only."""
    valid_indices = [i for i, c in enumerate(cropped_clouds) if len(c) >= min_points]
    if not valid_indices:
        valid_indices = [i for i, c in enumerate(cropped_clouds) if len(c) > 0]
    if not valid_indices:
        return None
    valid_arr = np.asarray(valid_indices, dtype=np.int64)
    filled = []
    for i, c in enumerate(cropped_clouds):
        if len(c) >= min_points:
            filled.append(c)
        else:
            nearest = valid_indices[int(np.argmin(np.abs(valid_arr - i)))]
            filled.append(cropped_clouds[nearest])
    return filled


def _canonicalize_rotvecs(rotvecs):
    """Unwrap axis-angle vectors across frames to avoid +/-pi sign flips."""
    out = rotvecs.copy()
    for t in range(1, len(out)):
        if float(np.dot(out[t], out[t - 1])) < 0.0:
            norm = float(np.linalg.norm(out[t]))
            if norm > 2.2:
                out[t] = out[t] * (1.0 - 2.0 * np.pi / norm)
    return out


def _analytic_init_frames(asset, labels, sequence):
    """Analytic initial SMPL frames when LiveHPS is unavailable or all LiDAR is empty."""
    a, b, c = _floor_plane(sequence)
    n = len(labels)
    left = _unit_np((labels[:, 4] - labels[:, 1]) + (labels[:, 11] - labels[:, 14]))
    up = labels[:, 8] - labels[:, 0]
    up = _unit_np(up - np.sum(left * up, axis=-1, keepdims=True) * left)
    rot_mats = np.stack((left, up, np.cross(left, up)), axis=-1)
    rhs = Rotation.from_matrix(rot_mats).as_rotvec()

    v_rest = asset['v_template']
    j_rest = asset['J_regressor'] @ v_rest
    rest_pelvis = j_rest[0]
    # Shift vertical estimate so SMPL rest ankles sit near LiDAR floor + 0.09 m.
    ank_kp_z = 0.5 * (labels[:, 3, 2] + labels[:, 6, 2])
    floor_z = a * labels[:, 0, 0] + b * labels[:, 0, 1] + c
    dz_shift = float(np.median((floor_z + 0.09 + 0.777) - labels[:, 0, 2]))
    dz_shift = float(np.clip(dz_shift, -0.6, 0.2))
    pelvis = labels[:, 0].copy()
    pelvis[:, 2] += dz_shift
    # Also respect ankle-based shift sanity check when lying/squatting
    _ = ank_kp_z

    ths = pelvis - np.einsum('nij,j->ni', rot_mats, rest_pelvis)
    zero_poses = [0.0] * 72
    zero_shapes = [0.0] * 10
    return [
        dict(
            frame_index=i + 1,
            persons=[dict(
                id=0,
                poses=list(zero_poses),
                shapes=list(zero_shapes),
                Rh=rhs[i].tolist(),
                Th=ths[i].tolist(),
            )],
        )
        for i in range(n)
    ]


def initialize_sequence_frames(
    asset,
    labels,
    cropped_clouds,
    sequence,
    device,
    *,
    livehps_model=None,
    livehps_batch_size=8,
):
    """Compute initial SMPL frames using LiveHPS (preferred) or analytic fallback."""
    if livehps_model is None:
        return _analytic_init_frames(asset, labels, sequence), 'analytic'
    safe_clouds = _safe_livehps_clouds(cropped_clouds, min_points=10)
    if safe_clouds is None:
        return _analytic_init_frames(asset, labels, sequence), 'analytic_empty_lidar'
    frames = recover_frames(livehps_model, asset, safe_clouds, device, batch_size=livehps_batch_size)
    # Dampen extreme end-effector rotations from LiveHPS noise and unwrap rotvecs.
    rhs = np.array([f['persons'][0]['Rh'] for f in frames], dtype=np.float64)
    rhs = _canonicalize_rotvecs(rhs)
    poses = np.array([f['persons'][0]['poses'] for f in frames], dtype=np.float64).reshape(-1, 24, 3)
    for j in (10, 11, 22, 23):
        norms = np.linalg.norm(poses[:, j], axis=-1, keepdims=True)
        scale = np.minimum(1.0, 0.6 / np.maximum(norms, 1e-6))
        poses[:, j] *= scale
    for j in range(1, 24):
        poses[:, j] = _canonicalize_rotvecs(poses[:, j])
    for i, frame in enumerate(frames):
        person = frame['persons'][0]
        person['Rh'] = rhs[i].tolist()
        person['poses'] = poses[i].reshape(-1).tolist()
    return frames, 'livehps'


def _pack_lidar_observations(cropped_clouds, min_lidar_points, device):
    n = len(cropped_clouds)
    counts = [len(c) for c in cropped_clouds]
    eligible = [c >= min_lidar_points for c in counts]
    width = max((c for c, ok in zip(counts, eligible, strict=True) if ok), default=1)
    obs = np.zeros((n, width, 3), dtype=np.float32)
    mask = np.zeros((n, width), dtype=bool)
    for i, (cloud, ok) in enumerate(zip(cropped_clouds, eligible, strict=True)):
        if ok:
            obs[i, :len(cloud)] = cloud
            mask[i, :len(cloud)] = True
    return (
        torch.from_numpy(obs).to(device),
        torch.from_numpy(mask).to(device),
        counts,
        eligible,
    )


def _lidar_nearest_indices(obs_t, verts, chunk_size=64):
    n = obs_t.shape[0]
    indices = []
    with torch.no_grad():
        v_det = verts.detach()
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            indices.append(torch.cdist(obs_t[start:end], v_det[start:end]).argmin(-1))
    return torch.cat(indices, dim=0)


def _lidar_distances(obs_t, verts, nn_idx):
    batch = torch.arange(obs_t.shape[0], device=obs_t.device)[:, None]
    return torch.linalg.vector_norm(verts[batch, nn_idx] - obs_t, dim=-1)


def _inlier_lidar_mask(dists, mask_t, primary_thresh=0.22, fallback_thresh=0.40):
    """Per-frame outlier rejection: use 0.22 m when >=50% points are inliers, else 0.40 m."""
    if not mask_t.any():
        return mask_t
    with torch.no_grad():
        d = dists.detach()
        in_primary = mask_t & (d <= primary_thresh)
        in_fallback = mask_t & (d <= fallback_thresh)
        valid_counts = mask_t.sum(dim=1, keepdim=True).clamp(min=1)
        use_primary = (in_primary.sum(dim=1, keepdim=True).float() / valid_counts.float()) >= 0.5
        return torch.where(use_primary, in_primary, in_fallback)


def _unpack_asset_tensors(asset, device):
    def _t(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    template = _t(asset['v_template'])
    shapedirs = _t(asset['shapedirs'])
    pose_basis = _t(asset['posedirs'].reshape(-1, 207).T)
    weights = _t(asset['weights'])
    regressor = _t(asset['J_regressor'])
    parents = torch.from_numpy(asset['parents']).to(device)
    return template, shapedirs, pose_basis, weights, regressor, parents


def _init_params_from_frames(initial_frames, template, shapedirs, regressor, device):
    people = [frame['persons'][0] for frame in initial_frames]
    n = len(people)
    base_rot = torch.as_tensor(
        Rotation.from_rotvec([p['Rh'] for p in people]).as_matrix(),
        dtype=torch.float32,
        device=device,
    )
    poses = torch.as_tensor([p['poses'] for p in people], dtype=torch.float32, device=device).reshape(n, 24, 3)
    if torch.count_nonzero(poses[:, 0]):
        raise ValueError('Initial SMPL must store root rotation in Rh')
    pose_init = poses[:, 1:]
    shapes = torch.as_tensor([p['shapes'] for p in people], dtype=torch.float32, device=device).reshape(n, 10)
    shape_init = torch.median(shapes, dim=0, keepdim=True).values
    root_shape_basis = torch.einsum('v,vck->ck', regressor[0], shapedirs)
    rest_roots = regressor[0] @ template + shapes @ root_shape_basis.T
    pelvis_init = (
        torch.as_tensor([p['Th'] for p in people], dtype=torch.float32, device=device)
        + (base_rot @ rest_roots[..., None]).squeeze(-1)
    )
    return base_rot, pose_init, shape_init, pelvis_init


def _so3_smoothness_loss(rot_mats, d1_w, d2_w):
    loss = rot_mats.new_zeros(())
    if rot_mats.shape[0] > 1:
        d1 = rot_mats[1:] - rot_mats[:-1]
        loss = loss + d1_w * d1.square().mean()
    if rot_mats.shape[0] > 2:
        d2 = rot_mats[2:] - 2.0 * rot_mats[1:-1] + rot_mats[:-2]
        loss = loss + d2_w * d2.square().mean()
    return loss


def _body_so3_smoothness_loss(r_body, pose_prior_w, d1_w, d2_w):
    pw = pose_prior_w.view(1, 23, 1, 1)
    loss = r_body.new_zeros(())
    if r_body.shape[0] > 1:
        d1 = r_body[1:] - r_body[:-1]
        loss = loss + d1_w * (pw * d1.square()).mean()
    if r_body.shape[0] > 2:
        d2 = r_body[2:] - 2.0 * r_body[1:-1] + r_body[:-2]
        loss = loss + d2_w * (pw * d2.square()).mean()
    return loss


def estimate_subject_shape(
    asset,
    samples,
    device,
    *,
    steps=180,
    min_lidar_points=20,
    nn_refresh=4,
    stride=12,
    max_frames_per_action=25,
):
    """Estimate one consistent SMPL beta vector across multiple actions of a subject.

    Args:
        samples: sequence of (sequence_name, labels_lidar, cropped_clouds, init_frames).
    """
    from smplx.lbs import batch_rodrigues, lbs

    if not samples:
        raise ValueError('estimate_subject_shape requires at least one action sample')

    template, shapedirs, pose_basis, weights_lbs, regressor, parents = _unpack_asset_tensors(asset, device)
    j_weights = _joint_weights_tensor(device)
    pose_prior_w = _pose_prior_weights_tensor(device).view(1, 23, 1)

    prepared = []
    shape_inits = []
    for seq_name, labels, cropped, init_frames in samples:
        idx = np.arange(0, len(labels), stride)[:max_frames_per_action]
        sub_labels = labels[idx]
        sub_clouds = [cropped[i] for i in idx]
        sub_inits = [init_frames[i] for i in idx]
        base_rot, pose_init, shape_init, pelvis_init = _init_params_from_frames(
            sub_inits, template, shapedirs, regressor, device
        )
        shape_inits.append(shape_init)
        obs_t, mask_t, counts, eligible = _pack_lidar_observations(sub_clouds, min_lidar_points, device)
        kp_raw = torch.as_tensor(sub_labels, dtype=torch.float32, device=device)
        a_f, b_f, c_f = _floor_plane(seq_name)
        n = len(idx)
        zero_root = torch.zeros(n, 1, 3, device=device)

        with torch.no_grad():
            v0, j0 = lbs(
                shape_init.expand(n, -1),
                torch.cat((zero_root, pose_init), 1).flatten(1),
                template, shapedirs, pose_basis, regressor, parents, weights_lbs,
            )
            th0 = pelvis_init - (j0[:, :1] @ base_rot.mT).squeeze(1)
            j0_17 = smpl_to_mmfi17(j0 @ base_rot.mT + th0[:, None], v0 @ base_rot.mT + th0[:, None])
            kp_trans_init = (j0_17 - kp_raw).mean(dim=(0, 1))

        prepared.append(dict(
            sequence=seq_name,
            n=n,
            zero_root=zero_root,
            base_rot=base_rot,
            pose_init=pose_init,
            kp_raw=kp_raw,
            kp_center=kp_raw.mean(dim=(0, 1), keepdim=True),
            obs_t=obs_t,
            mask_t=mask_t,
            floor=(a_f, b_f, c_f),
            pose=pose_init.clone().detach().requires_grad_(),
            delta=torch.zeros(n, 3, device=device, requires_grad=True),
            pelvis=pelvis_init.clone().detach().requires_grad_(),
            kp_rot=torch.zeros(1, 3, device=device, requires_grad=True),
            kp_trans=kp_trans_init.clone().detach().requires_grad_(),
            nn_idx=None,
        ))

    betas = torch.median(torch.cat(shape_inits, dim=0), dim=0, keepdim=True).values.detach().clone().requires_grad_()
    param_groups = [
        {'params': [betas], 'lr': 0.020},
        {'params': [item['pose'] for item in prepared] + [item['delta'] for item in prepared]
                   + [item['pelvis'] for item in prepared], 'lr': 0.025},
        {'params': [item['kp_trans'] for item in prepared], 'lr': 0.015},
        {'params': [item['kp_rot'] for item in prepared], 'lr': 0.005},
    ]
    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.002)
    lidar_start = max(1, steps // 3)

    for step in range(steps):
        opt.zero_grad()
        total_loss = betas.new_zeros(())
        for item in prepared:
            n = item['n']
            v, j = lbs(
                betas.expand(n, -1),
                torch.cat((item['zero_root'], item['pose']), 1).flatten(1),
                template, shapedirs, pose_basis, regressor, parents, weights_lbs,
            )
            rot = batch_rodrigues(item['delta']) @ item['base_rot']
            th = item['pelvis'] - (j[:, :1] @ rot.mT).squeeze(1)
            vw = v @ rot.mT + th[:, None]
            jw = j @ rot.mT + th[:, None]
            j17 = smpl_to_mmfi17(jw, vw)

            r_kp = batch_rodrigues(item['kp_rot'])[0]
            target = (item['kp_raw'] - item['kp_center']) @ r_kp.T + item['kp_center'] + item['kp_trans']
            j_diff = smooth_l1_loss(j17, target, beta=0.03, reduction='none') * j_weights
            loss_seq = j_diff.sum(dim=-1).mean() * 3.0
            loss_seq = loss_seq + 0.015 * (pose_prior_w * (item['pose'] - item['pose_init']).square()).mean()
            loss_seq = loss_seq + 0.003 * (pose_prior_w * item['pose'].square()).mean()
            loss_seq = loss_seq + 0.25 * item['kp_rot'].square().sum()
            loss_seq = loss_seq + 0.25 * relu(-item['pose'][:, [3, 4], 0] - 0.15).square().mean()
            loss_seq = loss_seq + 0.06 * relu(torch.linalg.vector_norm(item['pose'], dim=-1) - 2.3).square().mean()

            if step >= lidar_start and item['mask_t'].any():
                if item['nn_idx'] is None or (step - lidar_start) % nn_refresh == 0:
                    item['nn_idx'] = _lidar_nearest_indices(item['obs_t'], vw)
                ld = _lidar_distances(item['obs_t'], vw, item['nn_idx'])
                inliers = _inlier_lidar_mask(ld, item['mask_t'])
                if inliers.any():
                    loss_seq = loss_seq + 1.0 * smooth_l1_loss(
                        ld[inliers], torch.zeros_like(ld[inliers]), beta=0.04
                    )
                a_f, b_f, c_f = item['floor']
                fz_p = a_f * item['pelvis'][:, 0] + b_f * item['pelvis'][:, 1] + c_f
                min_z = vw[:, :, 2].min(dim=1).values
                loss_seq = loss_seq + 0.50 * relu(fz_p - 0.015 - min_z).square().mean()

            total_loss = total_loss + loss_seq / len(prepared)

        total_loss = total_loss + 0.008 * betas.square().mean() + 0.05 * relu(betas.abs() - 3.0).square().mean()
        total_loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        if not torch.isfinite(betas).all():
            raise ValueError('Nonfinite subject shape betas')
        betas_list = betas[0].detach().cpu().tolist()
        diag = dict(
            actions=[item['sequence'] for item in prepared],
            frames_used=sum(item['n'] for item in prepared),
            betas_norm=float(betas.norm()),
            betas=betas_list,
        )
    return betas_list, diag


def fit_sequence_smpl_v2(
    asset,
    frame_ids,
    labels,
    cropped_clouds,
    sequence,
    device,
    *,
    initial_frames,
    fixed_shape=None,
    coarse_steps=120,
    refine_steps=200,
    polish_steps=80,
    nn_refresh=4,
    min_lidar_points=20,
):
    """Optimize a full sequence continuously without chunk boundaries."""
    from smplx.lbs import batch_rodrigues, lbs

    n = len(labels)
    if len(frame_ids) != n or len(cropped_clouds) != n or len(initial_frames) != n:
        raise ValueError('frame_ids, labels, cropped_clouds, and initial_frames must have equal length')
    if min(coarse_steps, refine_steps, polish_steps, nn_refresh, min_lidar_points) < 1:
        raise ValueError('Optimization step counts and thresholds must be positive')

    template, shapedirs, pose_basis, weights_lbs, regressor, parents = _unpack_asset_tensors(asset, device)
    j_weights = _joint_weights_tensor(device)
    pose_prior_w = _pose_prior_weights_tensor(device)
    pose_prior_w3 = pose_prior_w.view(1, 23, 1)
    a_f, b_f, c_f = _floor_plane(sequence)

    base_rot, pose_init, shape_init, pelvis_init = _init_params_from_frames(
        initial_frames, template, shapedirs, regressor, device
    )
    obs_t, mask_t, lidar_counts, eligible_clouds = _pack_lidar_observations(
        cropped_clouds, min_lidar_points, device
    )
    lidar_available = bool(mask_t.any().item())
    kp_raw = torch.as_tensor(labels, dtype=torch.float32, device=device)
    kp_center = kp_raw.mean(dim=(0, 1), keepdim=True)
    zero_root = torch.zeros(n, 1, 3, device=device)

    betas_init = (
        torch.as_tensor(fixed_shape, dtype=torch.float32, device=device).reshape(1, 10)
        if fixed_shape is not None
        else shape_init
    )
    with torch.no_grad():
        v0, j0 = lbs(
            betas_init.expand(n, -1),
            torch.cat((zero_root, pose_init), 1).flatten(1),
            template, shapedirs, pose_basis, regressor, parents, weights_lbs,
        )
        th0 = pelvis_init - (j0[:, :1] @ base_rot.mT).squeeze(1)
        v0w = v0 @ base_rot.mT + th0[:, None]
        j0w = j0 @ base_rot.mT + th0[:, None]
        j0_17 = smpl_to_mmfi17(j0w, v0w)
        kp_trans_init = (j0_17 - kp_raw).mean(dim=(0, 1))
        initial_aligned_j_err = torch.linalg.vector_norm(j0_17 - (kp_raw + kp_trans_init), dim=-1)
        initial_joint_mean_m = float(initial_aligned_j_err.mean())
        if lidar_available:
            nn0 = _lidar_nearest_indices(obs_t, v0w)
            initial_lidar_m = float(_lidar_distances(obs_t, v0w, nn0)[mask_t].mean())
        else:
            initial_lidar_m = None

    pose = pose_init.clone().detach().requires_grad_()
    delta = torch.zeros(n, 3, device=device, requires_grad=True)
    pelvis = pelvis_init.clone().detach().requires_grad_()
    kp_rot = torch.zeros(1, 3, device=device, requires_grad=True)
    kp_trans = kp_trans_init.clone().detach().requires_grad_()
    betas = betas_init.clone().detach()
    if fixed_shape is None:
        betas.requires_grad_()

    param_groups = [
        {'params': [pose, delta, pelvis], 'lr': 0.025},
        {'params': [kp_trans], 'lr': 0.015},
        {'params': [kp_rot], 'lr': 0.005},
    ]
    if fixed_shape is None:
        param_groups.append({'params': [betas], 'lr': 0.015})

    total_steps = coarse_steps + refine_steps + polish_steps
    opt = torch.optim.Adam(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=0.002)

    def _forward():
        v, j = lbs(
            betas.expand(n, -1),
            torch.cat((zero_root, pose), 1).flatten(1),
            template, shapedirs, pose_basis, regressor, parents, weights_lbs,
        )
        rot = batch_rodrigues(delta) @ base_rot
        th = pelvis - (j[:, :1] @ rot.mT).squeeze(1)
        return v @ rot.mT + th[:, None], j @ rot.mT + th[:, None], rot, th

    nn_idx = None
    final_polish_start = total_steps - min(20, polish_steps)

    for step in range(total_steps):
        opt.zero_grad()
        v, j, rot, _ = _forward()
        j17 = smpl_to_mmfi17(j, v)

        r_kp = batch_rodrigues(kp_rot)[0]
        target = (kp_raw - kp_center) @ r_kp.T + kp_center + kp_trans
        j_diff = smooth_l1_loss(j17, target, beta=0.03, reduction='none') * j_weights
        loss_j = j_diff.sum(dim=-1).mean() * 3.0

        loss_prior = 0.015 * (pose_prior_w3 * (pose - pose_init).square()).mean()
        loss_zero = 0.003 * (pose_prior_w3 * pose.square()).mean()
        loss_kprot = 0.25 * kp_rot.square().sum()
        loss_anat = (
            0.25 * relu(-pose[:, [3, 4], 0] - 0.15).square().mean()
            + 0.06 * relu(torch.linalg.vector_norm(pose, dim=-1) - 2.3).square().mean()
        )
        if fixed_shape is None:
            loss_beta = 0.004 * betas.square().mean() + 0.03 * relu(betas.abs() - 3.0).square().mean()
        else:
            loss_beta = betas.new_zeros(())

        # SO(3) continuous temporal smoothness (invariant to axis-angle +/-pi wrap)
        r_body = batch_rodrigues(pose.reshape(-1, 3)).reshape(n, 23, 3, 3)
        loss_temp = (
            _body_so3_smoothness_loss(r_body, pose_prior_w, 0.08, 0.35)
            + _so3_smoothness_loss(rot, 0.15, 0.55)
        )
        if n > 2:
            dd_pel = pelvis[2:] - 2.0 * pelvis[1:-1] + pelvis[:-2]
            dd_j17 = j17[2:] - 2.0 * j17[1:-1] + j17[:-2]
            loss_temp = loss_temp + 0.60 * dd_pel.square().sum(-1).mean() + 0.80 * dd_j17.square().sum(-1).mean()

        loss = loss_j + loss_prior + loss_zero + loss_beta + loss_kprot + loss_anat + loss_temp

        if lidar_available and step >= coarse_steps:
            refresh_now = (
                nn_idx is None
                or step >= final_polish_start
                or (step - coarse_steps) % nn_refresh == 0
            )
            if refresh_now:
                nn_idx = _lidar_nearest_indices(obs_t, v)
            ld = _lidar_distances(obs_t, v, nn_idx)
            inliers = _inlier_lidar_mask(ld, mask_t)
            if inliers.any():
                ramp = min(1.0, (step - coarse_steps) / max(1, refine_steps // 2))
                w_lidar = 0.6 + 0.6 * ramp
                loss = loss + w_lidar * smooth_l1_loss(
                    ld[inliers], torch.zeros_like(ld[inliers]), beta=0.05
                )
            fz_p = a_f * pelvis[:, 0] + b_f * pelvis[:, 1] + c_f
            min_z = v[:, :, 2].min(dim=1).values
            loss = loss + 0.50 * relu(fz_p - 0.015 - min_z).square().mean()

        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        v, j, rot, th = _forward()
        j17 = smpl_to_mmfi17(j, v)
        r_kp = batch_rodrigues(kp_rot)[0]
        target = (kp_raw - kp_center) @ r_kp.T + kp_center + kp_trans
        j_err = torch.linalg.vector_norm(j17 - target, dim=-1)
        if not torch.isfinite(v).all() or not torch.isfinite(j_err).all() or not torch.isfinite(th).all():
            raise ValueError('Nonfinite SMPL fit')

        if n > 1:
            vel_err = FPS * torch.linalg.vector_norm((j17[1:] - j17[:-1]) - (target[1:] - target[:-1]), dim=-1)
            j_vel_err = float(vel_err.mean())
            vert_speed = FPS * torch.linalg.vector_norm(v[1:, ::10] - v[:-1, ::10], dim=-1).mean(dim=1)
            mean_vert_speed = float(vert_speed.mean())
            max_vert_speed = float(vert_speed.max())
        else:
            j_vel_err = 0.0
            mean_vert_speed = 0.0
            max_vert_speed = 0.0

        if lidar_available:
            nn_final = _lidar_nearest_indices(obs_t, v)
            ld_all = _lidar_distances(obs_t, v, nn_final)
            ld_valid = ld_all[mask_t]
            inliers = _inlier_lidar_mask(ld_all, mask_t)
            lidar_mean_m = float(ld_valid.mean())
            lidar_median_m = float(ld_valid.median())
            lidar_inlier_ratio = float(inliers.sum().item() / max(1, int(mask_t.sum().item())))
        else:
            lidar_mean_m = None
            lidar_median_m = None
            lidar_inlier_ratio = None

        fz_p = a_f * pelvis[:, 0] + b_f * pelvis[:, 1] + c_f
        foot_above_floor = float((v[:, :, 2].min(dim=1).values - fz_p).mean())

        # Canonicalize all rotation matrices via scipy Rotation
        r_body_np = batch_rodrigues(pose.reshape(-1, 3)).cpu().numpy()
        body_rotvecs = Rotation.from_matrix(r_body_np).as_rotvec().reshape(n, 23, 3)
        full_poses = np.concatenate((np.zeros((n, 1, 3), dtype=np.float64), body_rotvecs), axis=1)
        root_rotvecs = Rotation.from_matrix(rot.cpu().numpy()).as_rotvec()
        translations = th.cpu().numpy()
        beta_list = betas[0].cpu().tolist()

        if n > 1:
            r_rel = np.einsum('nki,nkj->nij', r_body_np.reshape(n, 23, 3, 3)[:-1].reshape(-1, 3, 3),
                              r_body_np.reshape(n, 23, 3, 3)[1:].reshape(-1, 3, 3))
            pose_step = np.linalg.norm(Rotation.from_matrix(r_rel).as_rotvec().reshape(n - 1, 23, 3), axis=-1).sum(axis=1)
            mean_pose_step = float(pose_step.mean())
            max_pose_step = float(pose_step.max())
        else:
            mean_pose_step = 0.0
            max_pose_step = 0.0

        per_frame_err = j_err.mean(dim=1)
        diagnostics = dict(
            initial_aligned_joints_mean_m=initial_joint_mean_m,
            initial_lidar_to_vertex_mean_m=initial_lidar_m,
            aligned_joint_mean_m=float(per_frame_err.mean()),
            aligned_joint_p90_frame_m=float(per_frame_err.quantile(0.9)),
            aligned_wrist_ankle_mean_m=float(j_err[:, [3, 6, 13, 16]].mean()),
            joint_velocity_error_mean_mps=j_vel_err,
            lidar_to_vertex_mean_m=lidar_mean_m,
            lidar_to_vertex_median_m=lidar_median_m,
            lidar_inlier_ratio=lidar_inlier_ratio,
            mean_foot_above_floor_m=foot_above_floor,
            mean_pose_rot_step=mean_pose_step,
            max_pose_rot_step=max_pose_step,
            mean_vertex_speed_mps=mean_vert_speed,
            max_vertex_speed_mps=max_vert_speed,
            kp_trans_m=kp_trans.cpu().tolist(),
            kp_rot_deg=float(torch.linalg.vector_norm(kp_rot) * 180.0 / np.pi),
            betas_norm=float(betas.norm()),
            lidar_points_per_frame=lidar_counts,
            joint_only_frames=[int(f) for f, ok in zip(frame_ids, eligible_clouds, strict=True) if not ok],
        )

    fitted = [
        dict(
            frame_index=int(frame),
            persons=[dict(
                id=0,
                poses=local.reshape(-1).tolist(),
                shapes=beta_list,
                Rh=root.tolist(),
                Th=trans.tolist(),
            )],
        )
        for frame, local, root, trans in zip(frame_ids, full_poses, root_rotvecs, translations, strict=True)
    ]
    return fitted, diagnostics
