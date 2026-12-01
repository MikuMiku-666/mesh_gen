"""Pilot the existing SMPL → RD detector → angle logits on a packed MM-Fi clip."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import smpl_features, standardize_features, standardize_geometry
from .evaluate_mmfi_v5 import crop_geometry_inputs, fit_lidar_smpl
from .evaluate_rd_angle import load_detector
from .evaluate_v5 import summarize
from .geometry import SMPLGeometry, _load_asset
from .metrics import evaluate_cloud_pair
from .mmfi_mount import RADAR_NATIVE_TO_LOCAL, mount_for_sequence
from .pack_mmfi_lidar import LIDAR_FILE, read_sequence
from .physics_visibility import assign_faces_to_regions, visibility_evidence
from .prepare import _json_write, _outside_source
from .prepare_mmfi import PackedRadar, RADAR_FILE
from .rd_angle_data import collate_angles, pack_query_cells
from .rd_angle_model import RadarRDAngleModel, RDAngleConfig
from .rd_init import (RD_DOPPLER_BINS, RD_FEATURE_NAMES, RD_RANGE_BINS, RD_ZERO_DOPPLER,
                      backproject_gt_rd, compute_frame_rd_init, compute_vertex_velocity, file_sha256, scatter_rd_init)
from .fmcw import RANGE_STEP, VELOCITY_STEP
from .sample import _save_npz_atomic
from .sampling_grid import SamplingGrid, SamplingGridConfig
from .train import load_checkpoint_file, resolve_device


ORIGIN = np.zeros(3)
FLOOR_NORMAL = np.array([0., 1., 0.])
FPS = 10.
MMFI_DOPPLER_COLUMN = 4


def conditioning(geometry, fitted, ids, config, training, rd_index, floor):
    times = np.asarray([frame['frame_index'] for frame in fitted]) / FPS
    values, centers, valid, _, _ = smpl_features(fitted, times, radar_position=ORIGIN)
    encoded = geometry.encode(fitted, times, radar_position=ORIGIN)
    if not valid.all() or not encoded['geometry_valid'].all() or not encoded['surface_velocity_valid'][ids].all():
        raise ValueError('Invalid SMPL context for RD conditioning')
    norm = training['normalization']
    half = config.window // 2
    windows = [slice(i - half, i + half + 1) for i in ids]
    motion = standardize_features(values, norm)
    data = dict(features=np.stack([motion[w] for w in windows]), center=centers[ids],
                joint_features=standardize_geometry(np.stack([encoded['joint_features'][w] for w in windows]), norm),
                surface_features=standardize_geometry(encoded['surface_features'][ids], norm),
                radar_origin=ORIGIN, radar_height_m=np.asarray(-floor), radar_ground_image=2. * floor * FLOOR_NORMAL)
    if config.context_frames:
        data['context_features'] = motion[1:]
    physics = training['physics']
    grid = SamplingGrid(SamplingGridConfig(**(physics['grid'] | {'origin_csv_m': ORIGIN.tolist()})))
    regions = assign_faces_to_regions(geometry.template_vertices, geometry.faces, geometry.face_indices)
    raycast = rd_index['raycast'] | {'floor_z': floor, 'ground_plane_normal': FLOOR_NORMAL}
    vertices = {i: geometry.world_mesh(fitted[i])['vertices'] for i in range(ids[0] - 1, ids[-1] + 2)}
    frame_rd, phys_region, phys_global = [], [], []
    anchors, cells = [], []
    for i in ids:
        mesh = vertices[i]
        velocity, spread = compute_vertex_velocity(mesh, (times[i] - times[i - 1], vertices[i - 1]),
                                                    (times[i + 1] - times[i], vertices[i + 1]))
        rd = compute_frame_rd_init(mesh, geometry.faces, velocity, spread, centers[i], ORIGIN, **raycast)
        dense = np.zeros((len(RD_FEATURE_NAMES), RD_RANGE_BINS, RD_DOPPLER_BINS), dtype=np.float32)
        scatter_rd_init(rd['cells'], rd['features'], out=dense)
        frame_rd.append(dense)
        cells.append(torch.from_numpy(rd['cells'].astype(np.int64)))
        anchors.append(torch.from_numpy(rd['anchors'].astype(np.float32)))
        evidence = visibility_evidence(mesh, geometry.faces, ORIGIN, grid,
            supersample=physics['sampling']['supersample'], face_region=regions['face_region'],
            anchor_faces=geometry.face_indices, occlusion_tolerance_m=physics['sampling']['occlusion_tolerance_m'],
            raster_backend=rd_index['raster_backend_used'])
        if not evidence['valid']:
            raise ValueError(f'No visible SMPL surface in frame {fitted[i]["frame_index"]}')
        phys_region.append(evidence['region_features'])
        phys_global.append(evidence['global_features'])
    data['rd_init'] = np.stack(frame_rd)
    for prefix, array in (('region', phys_region), ('global', phys_global)):
        normalize = physics['normalization']
        data[f'physics_{prefix}_features'] = ((np.stack(array) - np.asarray(normalize[prefix + '_mean']))
                                               / np.asarray(normalize[prefix + '_scale']))
    return {key: torch.as_tensor(value, dtype=torch.float32) for key, value in data.items()} | {
        'rd_init_cells': cells, 'rd_init_anchors': anchors}


def gt_projection(points):
    # The released binary stores intensity in column 4 and velocity in column 5.
    attributes = points[:, [0, 1, 2, MMFI_DOPPLER_COLUMN]]
    projection = backproject_gt_rd(attributes, ORIGIN)
    delta = attributes[:, :3]
    r = np.rint(np.linalg.norm(delta, axis=1) / RANGE_STEP).astype(int)
    v = np.rint(attributes[:, 3] / VELOCITY_STEP + RD_ZERO_DOPPLER).astype(int)
    valid = (r > 0) & (r < RD_RANGE_BINS) & (v >= 0) & (v < RD_DOPPLER_BINS) & (delta[:, 2] < 0)
    ids = r[valid] * RD_DOPPLER_BINS + v[valid]
    cells, first = np.unique(ids, return_index=True)
    return cells, attributes[valid][first], ids, attributes[valid, :3], projection


def run(args):
    _outside_source(args.root, args.output)
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    trained = load_checkpoint_file(args.logits)
    identity = trained['identity']
    if identity['model']['mode'] != 'logits' or identity['detector'] != file_sha256(args.detector):
        raise ValueError('Provide the Logits checkpoint and its original detector')
    detector, config, _ = load_detector(args.detector, device)
    if 'detector_model' in trained:
        detector.load_state_dict(trained['detector_model'])
    model = RadarRDAngleModel(RDAngleConfig(**identity['model'])).to(device).eval()
    model.load_state_dict(trained['model'])
    training = json.loads(args.training_index.read_text(encoding='utf-8'))
    rd_index = json.loads(args.rd_index.read_text(encoding='utf-8'))
    geometry = SMPLGeometry(args.smpl_model, surface_points=training['geometry']['surface_points'], surface_velocity=True)
    if not (geometry.metadata['asset_sha256'] == training['geometry']['asset_sha256'] == rd_index['smpl_asset_sha256']):
        raise ValueError('SMPL template and original RD checkpoint assets differ')
    length = config.context_frames or config.window + config.clip_frames - 1
    offset = (length - config.clip_frames) // 2
    frame_ids = np.arange(args.first_frame - offset - 1, args.first_frame - offset + length + 1)
    if frame_ids[0] < 1 or frame_ids[-1] > 297:
        raise ValueError('Requested frame is outside the available clip context')
    selected = np.arange(offset + 1, offset + 1 + config.clip_frames)
    lidar, labels = read_sequence(args.root / LIDAR_FILE, args.sequence)
    raw_lidar = [lidar[i - 1] for i in frame_ids]
    joints, cropped = crop_geometry_inputs(labels[frame_ids - 1], raw_lidar, frame_ids)
    mount = mount_for_sequence(args.sequence)
    floor = -mount.radar_height_m
    fitted, fit = fit_lidar_smpl(_load_asset(args.smpl_model), frame_ids, joints, cropped, device, 80, 60)
    _json_write(args.output / 'smpl_fit.json', dict(sequence=args.sequence, fit=fit, frames=fitted))
    print(f'SMPL fit done, joint MAE {fit["fitted_joints_mean_m"]:.4f} m; floor {floor:.3f} m', flush=True)
    mounted = [mount.mount_frame(frame) for frame in fitted]
    with torch.inference_mode():
        item = conditioning(geometry, mounted[:-1], selected, config, training, rd_index, floor)
        measured = []
        with PackedRadar(args.root / RADAR_FILE) as packed:
            for frame in frame_ids[selected]:
                raw = packed.frame(args.sequence, int(frame)).copy()
                raw[:, :3] = raw[:, :3] @ RADAR_NATIVE_TO_LOCAL.T
                measured.append(raw)
        targets = [gt_projection(points) for points in measured]
        item['sequence'] = args.sequence
        item['gt_ids'] = [torch.from_numpy(row[0]) for row in targets]
        item['gt_xyzv'] = [torch.from_numpy(row[1].astype(np.float32)) for row in targets]
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                 for key, value in collate_angles([item]).items()}
        # The detector's learned origin feature encodes mounting height. Geometry
        # and the angle decoder use the actual origin in local radar coordinates.
        detector_origin = torch.tensor([[0., 0., -floor]], device=device)
        rd = detector.predict_rd(batch | {'radar_origin': detector_origin}, threshold=identity['threshold'], return_features=True)
        oracle = model(batch, rd, batch['gt_ids'])
        decoded = model(batch, rd, pack_query_cells(rd['binary_mask']))
    rows, predictions, oracle_error = [], [], []
    for i, (frame, real, target) in enumerate(zip(frame_ids[selected], measured, targets, strict=True)):
        cells, _, all_ids, all_xyz, projection = target
        if len(cells):
            available = oracle['xyz'][0, i, oracle['mask'][0, i]].cpu().numpy()
            oracle_error.extend(np.linalg.norm(available[np.searchsorted(cells, all_ids)] - all_xyz, axis=1))
        points = decoded['xyz'][0, i, decoded['mask'][0, i]].cpu().numpy() @ RADAR_NATIVE_TO_LOCAL
        reference = real[:, :3] @ RADAR_NATIVE_TO_LOCAL
        predictions.append(points)
        row = evaluate_cloud_pair(points, reference, ORIGIN, (1., 0., 0.))
        rows.append(row | dict(sequence=args.sequence, frame=int(frame), reference_points=len(real),
                               generated_points=len(points), front_in_grid_points=len(all_ids), unique_rd_cells=len(cells),
                               same_cell_extra_points=len(all_ids) - len(cells),
                               outside_rd_points=projection['out_of_bounds_points']))
    native_ids = frame_ids[selected]
    _save_npz_atomic(args.output / 'predictions.npz', generated_points=np.concatenate(predictions),
        generated_offsets=np.r_[0, np.cumsum([len(frame) for frame in predictions])], frame_indices=native_ids)
    summary = summarize(rows, metric_keys=('reference_points', 'generated_points', 'f1_5cm', 'f1_10cm', 'f1_20cm',
                                           'centroid_l2_m', 'chamfer_m', 'voxel_mass_tv_10cm'))
    report = dict(sequence=args.sequence, frames=native_ids.tolist(), checkpoint_step=trained['step'],
        threshold=identity['threshold'],
        mount=dict(lidar_to_local_rotation=mount.lidar_to_radar.tolist(),
            radar_origin_in_lidar_m=mount.radar_origin_in_lidar_m.tolist(),
            public_radar_to_local_rotation=RADAR_NATIVE_TO_LOCAL.tolist(),
            radar_height_m=mount.radar_height_m, radar_local_floor_y_m=floor,
            assumption='level radar facing the subject area; published radar XYZ treated as radar-native',
            intersensor_extrinsics_verified=False), cohort='zero-shot matched raw radar sweeps at 10 Hz',
        rd_source='SMPL first-hit and existing learned RD detector; oracle uses projected measured points',
        velocities='MM-Fi binary column 5 (one-based); no verified sign calibration',
        oracle_xyz_median_m=float(np.median(oracle_error)) if oracle_error else None,
        oracle_comparisons=len(oracle_error), fit=fit, summary=summary, per_frame=rows)
    _json_write(args.output / 'report.json', report)
    print(json.dumps(dict(frames=native_ids.tolist(), oracle_xyz_median_m=report['oracle_xyz_median_m'],
        summary={k: v['mean'] for k, v in summary['overall'].items()},
        extra_points_in_shared_rd_cells=sum(row['same_cell_extra_points'] for row in rows))), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'output', 'smpl-model', 'detector', 'logits', 'training-index', 'rd-index'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--sequence', default='E04/S31/A01')
    parser.add_argument('--first-frame', type=int, default=100)
    parser.add_argument('--device', default='cuda:0')
    run(parser.parse_args(argv))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
