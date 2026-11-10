"""Convert official mmBody sequences to the existing single-person V4 input format."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle
import re
import sys
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from .geometry import MMBODY_PROJECTED_FEATURE_VERSION, PROJECTED_GEOMETRY_FILE, _digest_file, _load_asset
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


def _read_frame(mesh_path, radar_path, crop_margin, *, projected=False):
    with np.load(mesh_path, allow_pickle=False) as mesh:
        key = 'vertices' if 'vertices' in mesh else 'verts'
        vertices = np.asarray(mesh[key], dtype=np.float32)
        joints = np.asarray(mesh['joints'], dtype=np.float32)
        if projected:
            pose = np.asarray(mesh['pose'], dtype=np.float64).reshape(-1)
            shape = np.asarray(mesh['shape'], dtype=np.float32).reshape(-1)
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
    annotation = None
    if projected:
        if (pose.shape != (69,) or shape.shape != (16,)
                or not np.isfinite(pose).all() or not np.isfinite(shape).all()):
            raise ValueError(f'{mesh_path}: expected finite native mmBody pose (69) and shape (16)')
        annotation = (joints @ MMBODY_TO_V4.T, pose, shape)
    return vertices @ MMBODY_TO_V4.T, radar, annotation


def _smpl_person(root_rotation, body_rotations, betas, rest_pelvis, pelvis, identity):
    # SMPL rotates about the rest pelvis. V4's Rh rotates about the model origin.
    th = pelvis - root_rotation @ rest_pelvis
    poses = np.zeros((24, 3), dtype=np.float64)
    poses[1:] = Rotation.from_matrix(body_rotations).as_rotvec()
    return dict(id=identity, poses=poses.ravel().tolist(), shapes=betas.tolist(),
                Rh=Rotation.from_matrix(root_rotation).as_rotvec().tolist(), Th=th.tolist())


def _build_fitter(repo, smpl_model, correspondence, device, *, iterations=None, report_error=False):
    # Reuse the official fitting code. Keep it an optional conversion dependency.
    sys.path.insert(0, str(repo))
    import torch
    from omegaconf import OmegaConf
    from smplx import SMPLLayer
    from smplx.utils import Struct
    from transfer_model.transfer_model import run_fitting
    from transfer_model.utils import apply_deformation_transfer, read_deformation_transfer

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
    if iterations is not None:
        config.optim.maxiters = iterations
    transfer = read_deformation_transfer(str(correspondence), device=torch.device(device))
    if transfer.shape[0] != len(asset['v_template']):
        raise ValueError('SMPL-X → SMPL correspondence does not match the target SMPL asset')

    def fit(vertices, identity):
        vertices = torch.from_numpy(np.stack(vertices)).to(device)
        if vertices.shape[1] != transfer.shape[1]:
            raise ValueError(f'mmBody mesh has {vertices.shape[1]} vertices; transfer expects {transfer.shape[1]}')
        # The official vertex-only deformation transfer uses the matrix, not source faces.
        result = run_fitting(config, dict(vertices=vertices, faces=None), model, transfer)
        if report_error:
            with torch.no_grad():
                target = apply_deformation_transfer(transfer, vertices, None)
                delta = (result['vertices'] - target).cpu().numpy()
            error_mm = np.linalg.norm(delta, axis=-1) * 1000
            print(f'Fit to projected vertices: mean {error_mm.mean():.2f} mm, '
                  f'p95 {np.percentile(error_mm, 95):.2f} mm', flush=True)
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


def _build_projector(smpl_model, correspondence):
    asset = _load_asset(smpl_model)
    with correspondence.open('rb') as stream:
        setup = pickle.load(stream, encoding='latin1')
    # The official vertex-only transfer drops the normal-coefficient block.
    transfer = sparse.csr_matrix(setup['mtx'] if 'mtx' in setup else setup['matrix'],
                                 dtype=np.float32)
    if transfer.shape[0] != len(asset['v_template']) or transfer.shape[1] != 2 * 10475:
        raise ValueError('Expected the official vertex/normal SMPL-X → SMPL correspondence')
    transfer = transfer[:, :10475].tocsr()
    if not np.isfinite(transfer.data).all():
        raise ValueError('SMPL-X → SMPL correspondence contains nonfinite values')

    def project(vertices, annotations, identity):
        people, geometry = [], []
        for mesh, (joints, pose, shape) in zip(vertices, annotations, strict=True):
            if mesh.shape != (transfer.shape[1], 3):
                raise ValueError(f'Expected {transfer.shape[1]} SMPL-X vertices, got {len(mesh)}')
            mapped = transfer @ mesh
            hand_anchors = asset['J_regressor'][22:] @ mapped
            if not np.isfinite(mapped).all() or not np.isfinite(hand_anchors).all():
                raise ValueError('SMPL-X → SMPL projection produced nonfinite geometry')
            geometry.append(np.concatenate((mapped, joints, hand_anchors)))
            local_pose = np.zeros((24, 3), dtype=np.float64)
            local_pose[1:22] = pose[6:].reshape(21, 3)
            root = MMBODY_TO_V4 @ Rotation.from_rotvec(pose[3:6]).as_matrix()
            people.append(dict(id=identity, poses=local_pose.ravel().tolist(),
                               shapes=shape[:10].tolist(), Th=joints[0].tolist(),
                               Rh=Rotation.from_matrix(root).as_rotvec().tolist()))
        return people, np.stack(geometry)

    return project, len(asset['v_template']) + 24


def _convert_batch(batch, convert, identity, crop_margin, *, projected):
    vertices, radars, annotations = zip(*(_read_frame(mesh, radar, crop_margin, projected=projected)
                                          for _, mesh, radar in batch))
    if np.median([mesh[:, 2].mean() for mesh in vertices]) >= 0:
        raise ValueError(f'{batch[0][1]}: converted mesh is behind the -Z radar; check source axes')
    if projected:
        people, geometry = convert(vertices, annotations, identity)
        return people, radars, geometry
    return convert(vertices, identity), radars, None


def _converted_batches(pairs, convert, identity, crop_margin, *, batch_size, projected, device=None):
    if device is not None:
        import torch

    start = 0
    while start < len(pairs):
        batch = pairs[start:start + batch_size]
        try:
            converted = _convert_batch(batch, convert, identity, crop_margin, projected=projected)
        except RuntimeError as error:
            if device is None or len(batch) == 1:
                raise
            oom_messages = ('cuda out of memory', 'ppu out of memory', 'cuda error: out of memory')
            if not (isinstance(error, torch.cuda.OutOfMemoryError)
                    or any(message in str(error).lower() for message in oom_messages)):
                raise
        else:
            yield batch, converted
            start += len(batch)
            continue
        # Leave the exception scope before releasing memory held by its traceback.
        torch.cuda.empty_cache()
        batch_size = len(batch) // 2
        print(f'[{device}] Batch of {len(batch)} frames ran out of memory; '
              f'retrying with {batch_size} frames per batch', flush=True)


def _convert_sequence(pairs, output, convert, *, identity, batch_size, fps, crop_margin,
                      geometry_rows, asset_sha256, device=None):
    frames = []
    batch_sizes = []
    radar_path = output / RADAR_FILE
    temporary_radar = radar_path.with_suffix('.csv.tmp')
    radar_path.parent.mkdir(parents=True, exist_ok=True)
    smpl_path = output / 'smpl/smpl.json'
    projected = geometry_rows is not None
    if projected:
        smpl_path.parent.mkdir(parents=True, exist_ok=True)
        geometry_path = smpl_path.with_name(PROJECTED_GEOMETRY_FILE)
        temporary_geometry = geometry_path.with_suffix('.npy.tmp')
        sidecar = np.lib.format.open_memmap(temporary_geometry, mode='w+', dtype=np.float32,
                                           shape=(len(pairs), geometry_rows, 3))
    batches = _converted_batches(pairs, convert, identity, crop_margin, batch_size=batch_size,
                                 projected=projected, device=device)
    with (temporary_radar.open('w', newline='', encoding='utf-8') as stream,
          tqdm(total=len(pairs), desc=output.name, unit='frame', disable=device is not None) as progress):
        writer = csv.writer(stream)
        for batch, (people, radars, geometry) in batches:
            batch_sizes.append(len(batch))
            if projected:
                start = len(frames)
                sidecar[start:start + len(batch)] = geometry
            for (index, _, _), person, radar in zip(batch, people, radars, strict=True):
                frame = dict(frame_index=index, persons=[person])
                if projected:
                    frame['projected_geometry'] = True
                frames.append(frame)
                writer.writerow([index / fps, *radar.T.ravel()])
            progress.update(len(batch))
    document = dict(frames=frames)
    if projected:
        sidecar.flush()
        del sidecar
        temporary_geometry.replace(geometry_path)
        document.update(feature_version=MMBODY_PROJECTED_FEATURE_VERSION,
                        projected_geometry=dict(sha256=_digest_file(geometry_path),
                                                asset_sha256=asset_sha256))
    _json_write(smpl_path, document)
    temporary_radar.replace(radar_path)
    return batch_sizes


def _write_sequence(task, args, convert, geometry_rows, device=None):
    pairs, target, record = task
    sizes = _convert_sequence(pairs, target, convert, identity=record['sequence']['identity'],
                              batch_size=args.batch_size, fps=args.fps, crop_margin=args.crop_margin,
                              geometry_rows=geometry_rows, asset_sha256=record['config']['smpl_sha256'],
                              device=device)
    if device is not None:
        record = dict(record, fit_batches=sizes)
    _json_write(target / 'conversion.json', record)
    return sizes


def _check_frames(pairs, source, args, convert, *, device=None):
    counts, sizes = [], []
    batches = _converted_batches(pairs, convert, 1, args.crop_margin, batch_size=args.batch_size,
                                 projected=args.method == 'project', device=device)
    for batch, (_, radars, _) in batches:
        sizes.append(len(batch))
        counts.extend(len(radar) for radar in radars)
    point_counts = counts if len(counts) <= 16 else f'min {min(counts)}, max {max(counts)}'
    prefix = f'[{device}] ' if device is not None else ''
    print(f'{prefix}Checked {len(counts)} frames ({args.method}) in {source}; '
          f'cropped radar points per frame: {point_counts}', flush=True)
    return sizes


_FIT_WORKER = None


def _init_fit_worker(args, repo, smpl_model, correspondence, device):
    global _FIT_WORKER
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(torch.device(device))
    fit = _build_fitter(repo, smpl_model, correspondence, device,
                        iterations=args.fit_iterations, report_error=args.check_only)
    _FIT_WORKER = args, fit, device


def _run_fit_task(task):
    import torch

    args, fit, device = _FIT_WORKER
    pairs, source, _ = task
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    print(f'[{device}] Starting {source.name}: {len(pairs)} frames, '
          f'up to {args.batch_size} frames per batch', flush=True)
    if args.check_only:
        sizes = _check_frames(pairs, source, args, fit, device=device)
    else:
        sizes = _write_sequence(task, args, fit, None, device=device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f'[{device}] Finished {source.name}: {len(pairs)} frames in {elapsed:.2f}s '
          f'({len(pairs) / elapsed:.2f} frames/s), largest batch {max(sizes)}, '
          f'peak allocated {peak:.2f} GiB', flush=True)
    if len(sizes) > 1:
        # Carry an OOM-reduced limit forward only within this worker.
        args.batch_size = max(sizes)


def _fit_parallel(tasks, args, repo, smpl_model, correspondence):
    tasks = iter(tasks)
    context = multiprocessing.get_context('spawn')
    with ExitStack() as stack:
        running = {}
        for index, task in zip(args.fit_devices, tasks):
            pool = stack.enter_context(ProcessPoolExecutor(
                max_workers=1, mp_context=context, initializer=_init_fit_worker,
                initargs=(args, repo, smpl_model, correspondence, f'cuda:{index}')))
            running[pool.submit(_run_fit_task, task)] = pool
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                pool = running.pop(future)
                future.result()
                task = next(tasks, None)
                if task is not None:
                    running[pool.submit(_run_fit_task, task)] = pool


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('dataset_mmbody'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--method', choices=('project', 'fit'), default='project')
    parser.add_argument('--smpl-model', type=Path, default=Path('assets/smpl/SMPL_NEUTRAL.pkl'))
    parser.add_argument('--smplx-repo', type=Path, default=Path('assets/smplx_transfer/smplx'))
    parser.add_argument('--correspondence', type=Path,
                        default=Path('assets/smplx_transfer/smplx2smpl_deftrafo_setup.pkl'))
    parser.add_argument('--fps', type=float, default=14.0, help='Fallback frame rate for the official aligned frame IDs')
    parser.add_argument('--crop-margin', type=float, default=0.5, help='Meters around the official body-joint box')
    parser.add_argument('--val-sequences', type=int, default=2, help='Hold out the last N numbered official train sequences')
    parser.add_argument('--batch-size', type=int, default=8, help='Frames per conversion batch')
    parser.add_argument('--fit-iterations', type=int,
                        help='Override the iteration limit for each stage of --method fit')
    parser.add_argument('--fit-devices', type=int, nargs='+', metavar='GPU',
                        help='Run one fitting worker per CUDA device index; batch size is per worker')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--check-only', action='store_true',
                        help='Check up to one requested batch per worker without writing outputs')
    args = parser.parse_args(argv)
    if not np.isfinite(args.fps) or args.fps <= 0 or args.batch_size < 1:
        parser.error('--fps and --batch-size must be positive')
    if not np.isfinite(args.crop_margin) or args.crop_margin < 0:
        parser.error('--crop-margin must be finite and nonnegative')

    projected = args.method == 'project'
    if args.fit_iterations is not None and (projected or args.fit_iterations < 1):
        parser.error('--fit-iterations must be positive and requires --method fit')
    if args.fit_devices and (projected or min(args.fit_devices) < 0
                             or len(set(args.fit_devices)) != len(args.fit_devices)):
        parser.error('--fit-devices requires --method fit and distinct nonnegative CUDA device indices')
    default_output = Path('dataset_mmbody_v4_projected' if projected else 'dataset_mmbody_v4')
    if args.fit_iterations is not None:
        default_output = default_output.with_name(f'{default_output.name}_fit{args.fit_iterations}')
    root, output, repo = args.root.resolve(), (args.output or default_output).resolve(), args.smplx_repo.resolve()
    _outside_source(root, output)
    _outside_source(output, root)
    sequences = _sequences(root, args.val_sequences)
    smpl_model, correspondence = args.smpl_model.resolve(), args.correspondence.resolve()

    def build_converter():
        if projected:
            return _build_projector(smpl_model, correspondence)
        return _build_fitter(repo, smpl_model, correspondence, args.device,
                             iterations=args.fit_iterations, report_error=args.check_only), None

    if args.check_only:
        paths = sequences['train']
        if args.fit_devices:
            if len(paths) < len(args.fit_devices):
                parser.error('Parallel --check-only requires one training sequence per GPU')
            tasks = [(_paired_frames(path)[0][:args.batch_size], path, None)
                     for path in paths[:len(args.fit_devices)]]
            _fit_parallel(tasks, args, repo, smpl_model, correspondence)
        else:
            pairs, _, _ = _paired_frames(paths[0])
            convert, _ = build_converter()
            _check_frames(pairs[:args.batch_size], paths[0], args, convert)
        return
    config = dict(version=1, source_root=str(root), fps=args.fps, crop_margin_m=args.crop_margin,
                  source_to_v4=MMBODY_TO_V4.tolist(),
                  smpl_sha256=_digest_file(smpl_model),
                  correspondence_sha256=_digest_file(correspondence))
    if projected:
        config.update(version=2, method=args.method)
    else:
        config.update(fit_batch_size=args.batch_size,
                      fit_config_sha256=_digest_file(repo / 'config_files/smplx2smpl.yaml'),
                      fit_code_sha256=_digest_file(repo / 'transfer_model/transfer_model.py'))
        if args.fit_iterations is not None:
            config['fit_iterations'] = args.fit_iterations
        if args.fit_devices:
            config['fit_adaptive_batches'] = True
    manifest = dict(dataset='mmBody', window=WINDOW, radar_file=RADAR_FILE,
                    radar_position_m=RADAR_ORIGIN, alignment='official aligned frame IDs; nominal FPS',
                    world_axes='mmBody radar frame rotated to X lateral, Y height, -Z forward; origin (0, 0, 0)',
                    split_protocol='official test; last numbered official train sequences for validation',
                    conversion=config, splits={key: [] for key in sequences}, sequences={})
    if projected:
        manifest['feature_version'] = MMBODY_PROJECTED_FEATURE_VERSION
    convert = None
    pending = []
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
                    stored = json.loads(marker.read_text(encoding='utf-8'))
                    sizes = stored.pop('fit_batches', None)
                    if stored != record:
                        raise ValueError(f'{target}: source/config changed; use a new --output')
                    if args.fit_devices and (not sizes or sum(sizes) != len(pairs)
                                             or min(sizes) < 1 or max(sizes) > args.batch_size):
                        raise ValueError(f'{target}: completed conversion has invalid fit batch sizes')
                    required = [target / RADAR_FILE, target / 'smpl/smpl.json']
                    if projected:
                        required.append(target / 'smpl' / PROJECTED_GEOMETRY_FILE)
                    if not all(file.is_file() for file in required):
                        raise ValueError(f'{target}: completed conversion is missing a file; use a new --output')
                    status = 'reused'
                elif args.fit_devices:
                    pending.append((pairs, target, record))
                    status = 'queued'
                else:
                    if convert is None:
                        convert, geometry_rows = build_converter()
                    _write_sequence((pairs, target, record), args, convert, geometry_rows)
                    status = 'converted'
                manifest['splits'][split].append(name)
                manifest['sequences'][name] = item
                print(f'{split}: {relative}, {len(pairs)} matched frames, {status} '
                      f'({missing_radar} mesh-only, {missing_mesh} radar-only)', flush=True)
        if pending:
            # Schedule longer sequences first, without changing their manifest order or identity.
            pending.sort(key=lambda task: len(task[0]), reverse=True)
            _fit_parallel(pending, args, repo, smpl_model, correspondence)
        _json_write(output / 'split.json', manifest)
    print('mmBody split:', output / 'split.json', flush=True)


if __name__ == '__main__':
    main()
