"""Convert official mmBody sequences to the existing single-person V4 input format."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from .geometry import _digest_file, _load_asset
from .prepare import _json_write, _outside_source
from tools.prepare_physics_cache import _cache_lock


# Official mmBody axes are horizontal, depth, height. V4 uses -Z forward.
MMBODY_TO_V4 = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
RADAR_ORIGIN = [0.0, 0.0, 0.0]
WINDOW = 15
RADAR_FILE = 'radar.csv'
SEQUENCE_PATTERN = re.compile(r'sequence_(\d+)')
FRAME_PATTERN = re.compile(r'frame_(\d+)')


def _numbered_paths(root, pattern, suffix):
    paths = {}
    for path in sorted(root.glob(f'*{suffix}')):
        match = pattern.fullmatch(path.stem if suffix else path.name)
        if match is None or (not suffix and not path.is_dir()):
            continue
        number = int(match[1])
        if number in paths:
            raise ValueError(f'{root}: duplicate numeric ID {number}')
        paths[number] = path
    return dict(sorted(paths.items()))


def _sequences(root, val_sequences):
    train = _numbered_paths(root / 'train', SEQUENCE_PATTERN, '')
    test_root = root / 'test'
    test = sorted(test_root.glob('*/sequence_*')) + sorted(test_root.glob('sequence_*'))
    test = [path for path in test if path.is_dir() and SEQUENCE_PATTERN.fullmatch(path.name)]
    if not 1 <= val_sequences < len(train) or not test:
        raise ValueError(f'{root}: expected train/sequence_N and test/<scene>/sequence_N, '
                         'with at least one official training sequence after the validation holdout')
    paths = list(train.values())
    return {'train': paths[:-val_sequences], 'val': paths[-val_sequences:], 'test': test}


def _paired_frames(sequence):
    mesh = _numbered_paths(sequence / 'mesh', FRAME_PATTERN, '.npz')
    radar = _numbered_paths(sequence / 'radar', FRAME_PATTERN, '.npy')
    ids = sorted(mesh.keys() & radar.keys())
    if not any(last - first == WINDOW - 1 for first, last in zip(ids, ids[WINDOW - 1:])):
        raise ValueError(f'{sequence}: no {WINDOW} consecutive aligned mesh/radar frame IDs')
    return [(index, mesh[index], radar[index]) for index in ids], len(mesh) - len(ids), len(radar) - len(ids)


def _read_frame(mesh_path, radar_path, crop_margin):
    with np.load(mesh_path, allow_pickle=False) as mesh:
        key = 'vertices' if 'vertices' in mesh else 'verts'
        vertices = np.asarray(mesh[key], dtype=np.float32)
        joints = np.asarray(mesh['joints'], dtype=np.float32)
    if vertices.shape[-1:] != (3,) or joints.shape[-1:] != (3,):
        raise ValueError(f'{mesh_path}: expected XYZ vertex and joint arrays')
    vertices = vertices.reshape(-1, 3)
    joints = joints.reshape(-1, 3)[:22]
    radar = np.load(radar_path, allow_pickle=False)
    if (not len(vertices) or len(joints) != 22 or not np.isfinite(vertices).all()
            or not np.isfinite(joints).all()):
        raise ValueError(f'{mesh_path}: invalid mmBody vertices or body joints')
    if radar.ndim != 2 or radar.shape[1] < 5:
        raise ValueError(f'{radar_path}: expected XYZ and radial velocity columns')
    # The fifth mmBody channel is signed Doppler; the fourth is not used by V4.
    radar = radar[:, [0, 1, 2, 4]].astype(np.float32, copy=True)
    if not np.isfinite(radar).all():
        raise ValueError(f'{radar_path}: nonfinite XYZ or radial velocity')
    xyz = radar[:, :3]
    inside = ((xyz >= joints.min(axis=0) - crop_margin)
              & (xyz <= joints.max(axis=0) + crop_margin)).all(axis=1)
    radar = radar[inside]
    radar[:, :3] = radar[:, :3] @ MMBODY_TO_V4.T
    return vertices @ MMBODY_TO_V4.T, radar


def _smpl_person(root_rotation, body_rotations, betas, rest_pelvis, pelvis, identity):
    # SMPL rotates about the rest pelvis. V4's Rh rotates about the model origin.
    th = pelvis - root_rotation @ rest_pelvis
    poses = np.zeros((24, 3), dtype=np.float64)
    poses[1:] = Rotation.from_matrix(body_rotations).as_rotvec()
    return dict(id=identity, poses=poses.ravel().tolist(), shapes=betas.tolist(),
                Rh=Rotation.from_matrix(root_rotation).as_rotvec().tolist(), Th=th.tolist())


def _build_fitter(repo, smpl_model, correspondence, device):
    # Reuse the official fitting code. Keep it an optional conversion dependency.
    sys.path.insert(0, str(repo))
    import torch
    from omegaconf import OmegaConf
    from smplx import SMPLLayer
    from smplx.utils import Struct
    from transfer_model.transfer_model import run_fitting
    from transfer_model.utils import read_deformation_transfer

    asset = _load_asset(smpl_model)
    tree = np.stack((asset['parents'], np.arange(24)))
    data = Struct(v_template=asset['v_template'], shapedirs=asset['shapedirs'],
                  posedirs=asset['posedirs'], J_regressor=asset['J_regressor'],
                  weights=asset['weights'], f=asset['faces'], kintree_table=tree)
    pelvis_template = asset['J_regressor'][0] @ asset['v_template']
    pelvis_shape = np.einsum('v,vck->ck', asset['J_regressor'][0], asset['shapedirs'])
    model = SMPLLayer(str(smpl_model), data_struct=data, num_betas=10, gender='neutral').to(device)
    config = OmegaConf.load(repo / 'config_files/smplx2smpl.yaml')
    config.interactive = False
    transfer = read_deformation_transfer(str(correspondence), device=torch.device(device))
    if transfer.shape[0] != len(asset['v_template']):
        raise ValueError('SMPL-X → SMPL correspondence does not match the target SMPL asset')

    def fit(vertices, identity):
        vertices = torch.from_numpy(np.stack(vertices)).to(device)
        if vertices.shape[1] != transfer.shape[1]:
            raise ValueError(f'mmBody mesh has {vertices.shape[1]} vertices; transfer expects {transfer.shape[1]}')
        # The official vertex-only deformation transfer uses the matrix, not source faces.
        result = run_fitting(config, dict(vertices=vertices, faces=None), model, transfer)
        n = len(vertices)
        orient, pose, betas, joints = (
            result[key].detach().cpu().numpy()
            for key in ('global_orient', 'body_pose', 'betas', 'joints'))
        orient, pose = orient.reshape(n, 3, 3), pose.reshape(n, 23, 3, 3)
        if not all(np.isfinite(array).all() for array in (orient, pose, betas, joints)):
            raise ValueError('SMPL-X → SMPL fit produced nonfinite parameters')
        rest_pelvis = pelvis_template + betas @ pelvis_shape.T
        return [_smpl_person(orient[i], pose[i], betas[i], rest_pelvis[i], joints[i, 0], identity)
                for i in range(n)]

    return fit


def _source_stamp(pairs):
    digest = hashlib.sha256()
    for _, mesh, radar in pairs:
        for path in (mesh, radar):
            info = path.stat()
            digest.update(f'{path.parent.name}/{path.name}:{info.st_size}:{info.st_mtime_ns}\n'.encode())
    return digest.hexdigest()


def _fit_batch(batch, fit, identity, crop_margin):
    vertices, radars = zip(*(_read_frame(mesh, radar, crop_margin) for _, mesh, radar in batch))
    if np.median([mesh[:, 2].mean() for mesh in vertices]) >= 0:
        raise ValueError(f'{batch[0][1]}: converted mesh is behind the -Z radar; check source axes')
    return fit(vertices, identity), radars


def _convert_sequence(pairs, output, fit, *, identity, batch_size, fps, crop_margin):
    frames = []
    radar_path = output / RADAR_FILE
    temporary_radar = radar_path.with_suffix('.csv.tmp')
    radar_path.parent.mkdir(parents=True, exist_ok=True)
    with temporary_radar.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        for start in tqdm(range(0, len(pairs), batch_size), desc=output.name, unit='batch'):
            batch = pairs[start:start + batch_size]
            people, radars = _fit_batch(batch, fit, identity, crop_margin)
            for (index, _, _), person, radar in zip(batch, people, radars, strict=True):
                frames.append(dict(frame_index=index, persons=[person]))
                writer.writerow([index / fps, *radar.T.ravel()])
    _json_write(output / 'smpl/smpl.json', dict(frames=frames))
    temporary_radar.replace(radar_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('dataset_mmbody'))
    parser.add_argument('--output', type=Path, default=Path('dataset_mmbody_v4'))
    parser.add_argument('--smpl-model', type=Path, default=Path('assets/smpl/SMPL_NEUTRAL.pkl'))
    parser.add_argument('--smplx-repo', type=Path, default=Path('assets/smplx_transfer/smplx'))
    parser.add_argument('--correspondence', type=Path,
                        default=Path('assets/smplx_transfer/smplx2smpl_deftrafo_setup.pkl'))
    parser.add_argument('--fps', type=float, default=14.0, help='Fallback frame rate for the official aligned frame IDs')
    parser.add_argument('--crop-margin', type=float, default=0.5, help='Meters around the official body-joint box')
    parser.add_argument('--val-sequences', type=int, default=2, help='Hold out the last N numbered official train sequences')
    parser.add_argument('--batch-size', type=int, default=8, help='Frames per SMPL fitting batch')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--check-only', action='store_true',
                        help='Fit one batch from the first training sequence without writing outputs')
    args = parser.parse_args(argv)
    if not np.isfinite(args.fps) or args.fps <= 0 or args.batch_size < 1:
        parser.error('--fps and --batch-size must be positive')
    if not np.isfinite(args.crop_margin) or args.crop_margin < 0:
        parser.error('--crop-margin must be finite and nonnegative')

    root, output, repo = args.root.resolve(), args.output.resolve(), args.smplx_repo.resolve()
    _outside_source(root, output)
    _outside_source(output, root)
    sequences = _sequences(root, args.val_sequences)
    smpl_model, correspondence = args.smpl_model.resolve(), args.correspondence.resolve()
    if args.check_only:
        pairs, _, _ = _paired_frames(sequences['train'][0])
        fit = _build_fitter(repo, smpl_model, correspondence, args.device)
        people, radars = _fit_batch(pairs[:args.batch_size], fit, 1, args.crop_margin)
        print(f'Checked {len(people)} fits in {sequences["train"][0]}; '
              f'cropped radar points per frame: {[len(radar) for radar in radars]}', flush=True)
        return
    config = dict(version=1, source_root=str(root), fps=args.fps, crop_margin_m=args.crop_margin,
                  fit_batch_size=args.batch_size, source_to_v4=MMBODY_TO_V4.tolist(),
                  smpl_sha256=_digest_file(smpl_model),
                  correspondence_sha256=_digest_file(correspondence),
                  fit_config_sha256=_digest_file(repo / 'config_files/smplx2smpl.yaml'),
                  fit_code_sha256=_digest_file(repo / 'transfer_model/transfer_model.py'))
    manifest = dict(dataset='mmBody', window=WINDOW, radar_file=RADAR_FILE,
                    radar_position_m=RADAR_ORIGIN, alignment='official aligned frame IDs; nominal FPS',
                    world_axes='mmBody radar frame rotated to X lateral, Y height, -Z forward; origin (0, 0, 0)',
                    split_protocol='official test; last numbered official train sequences for validation',
                    conversion=config, splits={key: [] for key in sequences}, sequences={})
    fitter = None
    with _cache_lock(output):
        identity = 0
        for split, paths in sequences.items():
            for path in paths:
                identity += 1
                relative = path.relative_to(root).as_posix()
                name = 'mmbody_people1_' + relative.replace('/', '_')
                if name in manifest['sequences']:
                    raise ValueError(f'Duplicate converted sequence name for {relative}')
                pairs, missing_radar, missing_mesh = _paired_frames(path)
                item = dict(source=relative, frames=len(pairs), identity=identity,
                            mesh_without_radar=missing_radar, radar_without_mesh=missing_mesh,
                            source_stamp=_source_stamp(pairs))
                target = output / name
                marker = target / 'conversion.json'
                record = dict(config=config, sequence=item)
                if marker.exists():
                    if json.loads(marker.read_text(encoding='utf-8')) != record:
                        raise ValueError(f'{target}: source/config changed; use a new --output')
                    if not (target / RADAR_FILE).is_file() or not (target / 'smpl/smpl.json').is_file():
                        raise ValueError(f'{target}: completed conversion is missing a file; use a new --output')
                else:
                    if fitter is None:
                        fitter = _build_fitter(repo, smpl_model, correspondence, args.device)
                    _convert_sequence(pairs, target, fitter, identity=identity, batch_size=args.batch_size,
                                      fps=args.fps, crop_margin=args.crop_margin)
                    _json_write(marker, record)
                manifest['splits'][split].append(name)
                manifest['sequences'][name] = item
                print(f'{split}: {relative}, {len(pairs)} matched frames '
                      f'({missing_radar} mesh-only, {missing_mesh} radar-only)', flush=True)
        _json_write(output / 'split.json', manifest)
    print('mmBody split:', output / 'split.json', flush=True)


if __name__ == '__main__':
    main()
