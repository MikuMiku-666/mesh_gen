#!/usr/bin/env python3
"""Generate a train/val XYZ pool for mixed velocity training (no V labels)."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radar_diffusion.data import RadarFrameDataset, collate_frames, relative_to_world, world_to_relative
from radar_diffusion.evaluation_protocol import condition_seed, stratified_indices
from radar_diffusion.grid_occupancy import OccupancyBank
from radar_diffusion.sampling_grid import SamplingGrid, grid_profile
from radar_diffusion.train import load_model_checkpoint, make_generator, model_geometry_kwargs
from radar_diffusion.velocity import file_digest
from radar_diffusion.velocity_distributed import init_runtime, close_runtime, rank0_call
from radar_diffusion.velocity_generated import source_fingerprint
from tools.export_v6_synthetic import atomic_json
from tools.visualize_generation import _validate_checkpoint_cache


def plan_shards(args, datasets):
    tasks = []
    for split, dataset in datasets.items():
        selected = sorted(stratified_indices(dataset, getattr(args, f'max_{split}_conditions'), args.cohort_seed))
        if not selected:
            raise ValueError(f'No {split} conditions selected')
        grouped = defaultdict(list)
        for index in selected:
            sequence_id = int(np.searchsorted(dataset.cumulative, index, side='right'))
            grouped[dataset.names[sequence_id]].append(index)
        tasks.extend(dict(key=f'{split}/{sequence}', split=split, sequence=sequence, indices=indices)
                     for sequence, indices in grouped.items())
    return tasks


def assign_shards(tasks, world_size):
    """Greedy whole-sequence balancing; assignments never change a sample seed."""
    if world_size < 1:
        raise ValueError('World size must be positive')
    loads, owners = [0] * world_size, {}
    for task in sorted(tasks, key=lambda task: (-len(task['indices']), task['key'])):
        rank = min(range(world_size), key=lambda rank: (loads[rank], rank))
        owners[task['key']] = rank
        loads[rank] += len(task['indices'])
    return owners


def identity_digest(identity):
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode('utf-8')).hexdigest()


def validate_shard(root, task, record, draws):
    """Check finished shards before reuse and again before publishing complete."""
    expected = f"shards/{task['split']}/{task['sequence']}.npz"
    if (record.get('file') != expected or record.get('split') != task['split']
            or record.get('sequence') != task['sequence'] or record.get('indices') != task['indices']
            or len(record.get('frame_ids', [])) != len(task['indices'])):
        raise ValueError(f"Completed shard cohort differs: {task['key']}")
    path = root / expected
    if not path.is_file() or file_digest(path) != record['sha256']:
        raise ValueError(f"Completed shard changed: {task['key']}")
    with np.load(path, allow_pickle=False) as archive:
        points, offsets, frame_ids = archive['points'], archive['offsets'], archive['frame_ids']
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or offsets.ndim != 1 or not np.issubdtype(offsets.dtype, np.integer)
                or len(offsets) != len(task['indices']) * draws + 1 or offsets[0] != 0
                or offsets[-1] != len(points) or (np.diff(offsets) < 0).any()
                or frame_ids.tolist() != record['frame_ids'] or record['points'] != len(points)):
            raise ValueError(f"Completed shard arrays differ: {task['key']}")
    return record


def recover_shards(root, state, tasks, draws):
    """Per-sequence completion records survive changes in the number of ranks."""
    expected = {task['key'] for task in tasks}
    if set(state['shards']) - expected:
        raise ValueError('Pool contains shards outside the requested cohort')
    recovered = {}
    signature = identity_digest(state['identity'])
    for task in tasks:
        sidecar = root / 'completed' / task['split'] / f"{task['sequence']}.json"
        record = state['shards'].get(task['key'])
        if sidecar.exists():
            completed = json.loads(sidecar.read_text(encoding='utf-8'))
            if completed.get('identity_sha256') != signature:
                raise ValueError(f"Completed shard identity differs: {task['key']}")
            if record is not None and record != completed['record']:
                raise ValueError(f"Index and completed shard disagree: {task['key']}")
            record = completed['record']
        if record is not None:
            recovered[task['key']] = validate_shard(root, task, record, draws)
    return recovered


def initialize_pool(args, identity, tasks):
    index_path = args.output / 'index.json'
    if index_path.exists():
        state = json.loads(index_path.read_text(encoding='utf-8'))
        if (not args.resume or state.get('format') != 'velocity_generated_pool_v1'
                or state.get('identity') != identity):
            raise ValueError('Existing pool: use identical --resume settings or a new output')
    else:
        if args.output.exists() and any(args.output.iterdir()):
            raise FileExistsError('Output is nonempty without a pool index')
        state = dict(format='velocity_generated_pool_v1', identity=identity, complete=False, shards={})
    state['shards'] = recover_shards(args.output, state, tasks, args.draws)
    if state.get('complete') and len(state['shards']) != len(tasks):
        raise ValueError('Completed pool is missing expected shards')
    atomic_json(index_path, state)
    return state


def finalize_pool(args, state, tasks):
    state = dict(state)
    state['shards'] = recover_shards(args.output, state, tasks, args.draws)
    if set(state['shards']) != {task['key'] for task in tasks}:
        raise ValueError('Generation incomplete; refusing to publish a complete pool')
    state['complete'] = True
    atomic_json(args.output / 'index.json', state)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--xyz-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--occupancy-bank', type=Path, required=True)
    p.add_argument('--max-train-conditions', type=int, default=8192, help='0: all train conditions')
    p.add_argument('--max-val-conditions', type=int, default=512, help='0: all validation conditions')
    p.add_argument('--draws', type=int, default=3)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--solver', choices=('ddim', 'dpmpp_2m'), default='ddim')
    p.add_argument('--batch-size', type=int, default=32, help='Generation conditions per rank')
    p.add_argument('--seed', type=int, default=20261112)
    p.add_argument('--cohort-seed', type=int, default=20261107)
    p.add_argument('--grid-profile', choices=('training-audit', 'debug-current'), default='training-audit')
    p.add_argument('--origin', type=float, nargs=3, default=[0., 0., 2.404])
    p.add_argument('--max-move-m', type=float, default=.12)
    p.add_argument('--device', default='auto')
    p.add_argument('--dist-backend', default='auto')
    p.add_argument('--dist-timeout-minutes', type=int, default=360)
    p.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(argv)
    if (min(args.draws, args.steps, args.batch_size) < 1 or args.max_train_conditions < 0
            or args.max_val_conditions < 0 or args.dist_timeout_minutes < 1
            or not np.isfinite(args.max_move_m) or args.max_move_m <= 0):
        p.error('Invalid sample counts or movement limit')
    runtime = init_runtime(args)
    try:
        return run(args, runtime)
    finally:
        close_runtime()


def run(args, runtime):
    device, rank, world_size = runtime['device'], runtime['rank'], runtime['world_size']
    model, checkpoint, norm = load_model_checkpoint(args.xyz_checkpoint, device)
    model.requires_grad_(False).eval()
    if model.config.surface_dim != 22:
        raise ValueError('Requires a surface-velocity V3/V4 conditioner')
    datasets = {split: RadarFrameDataset(args.cache, split) for split in ('train', 'val')}
    _validate_checkpoint_cache(model, checkpoint, norm, datasets['train'].index)
    train_names, val_names = (set(datasets[split].names) for split in ('train', 'val'))
    if train_names & val_names:
        raise ValueError('Reference train/val overlap')
    grid = SamplingGrid(grid_profile(args.grid_profile, tuple(args.origin)))
    bank = OccupancyBank.load(args.occupancy_bank)
    bank.check_grid(grid)
    fitted = {row['sequence'] for row in bank.metadata['accepted_frames']}
    if fitted - train_names or fitted & val_names:
        raise ValueError('Occupancy bank must be fitted only on this cache train split')
    identity = dict(cache_index_sha256=file_digest(args.cache / 'index.json'),
                    xyz_checkpoint_sha256=file_digest(args.xyz_checkpoint),
                    occupancy_bank_sha256=file_digest(args.occupancy_bank), grid=asdict(grid.config),
                    max_move_m=args.max_move_m, draws=args.draws, steps=args.steps, solver=args.solver,
                    batch_size=args.batch_size, seed=args.seed, cohort_seed=args.cohort_seed,
                    max_train_conditions=args.max_train_conditions, max_val_conditions=args.max_val_conditions,
                    coordinates='relative_after_world_occupancy_resampling', count_mode='pred')
    repo = Path(__file__).resolve().parents[1]
    sources = {path.relative_to(repo).as_posix(): path for path in (repo / 'radar_diffusion').rglob('*.py')}
    sources['tools/prepare_velocity_generated.py'] = Path(__file__)
    sources['tools/visualize_generation.py'] = repo / 'tools/visualize_generation.py'
    identity['source_sha256'] = source_fingerprint(sources)
    # JSON-normalize tuples so resume compares the serialized representation.
    identity = json.loads(json.dumps(identity))
    tasks = plan_shards(args, datasets)
    owners = assign_shards(tasks, world_size)
    state = rank0_call(lambda: initialize_pool(args, identity, tasks), runtime)
    signature = identity_digest(identity)
    completed_here = []
    print(f'Generation rank {rank}/{world_size}: device={device}, '
          f'sequences={sum(owner == rank for owner in owners.values())}', flush=True)
    for split, dataset in datasets.items():
        selected = sorted(stratified_indices(dataset, getattr(args, f'max_{split}_conditions'), args.cohort_seed))
        if not selected:
            raise ValueError(f'No {split} conditions selected')
        grouped = defaultdict(list)
        # Map flat dataset indices to sequences without decoding all sequences.
        for index in selected:
            sequence_id = int(np.searchsorted(dataset.cumulative, index, side='right'))
            grouped[dataset.names[sequence_id]].append(index)
        for sequence, indices in grouped.items():
            key = f'{split}/{sequence}'
            if owners[key] != rank:
                continue
            path = args.output / 'shards' / split / f'{sequence}.npz'
            if key in state['shards']:
                print(f'[rank {rank}] Reusing {key}', flush=True)
                continue
            # Store row-major [condition, draw], independently of sampling batches.
            clouds = [[None] * args.draws for _ in indices]
            frame_ids = []
            for draw in range(args.draws):
                for start in tqdm(range(0, len(indices), args.batch_size), desc=f'rank {rank} {key} draw {draw}'):
                    items = [dataset[i] for i in indices[start:start + args.batch_size]]
                    if draw == 0:
                        frame_ids.extend(item['frame_index'] for item in items)
                    batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                             for k, v in collate_frames(items).items()}
                    generator = make_generator(device, condition_seed(args.seed,
                        f"{split}:{sequence}:{items[0]['frame_index']}:cloud", draw))
                    with torch.no_grad():
                        result = model.sample(batch['features'], steps=args.steps, solver=args.solver,
                                              generator=generator, **model_geometry_kwargs(batch))
                    for i, item in enumerate(items):
                        points = result['points'][i][result['mask'][i]].cpu().numpy()
                        if len(points) != int(result['counts'][i]) or not np.isfinite(points).all():
                            raise ValueError('Invalid diffusion sample')
                        center = item['center'].numpy()
                        world = relative_to_world(points, center, norm['xyz_scale'])
                        snapped = bank.resample(grid, world, max_move_m=args.max_move_m,
                            seed=condition_seed(args.seed, f"{split}:{sequence}:{item['frame_index']}:grid", draw))['points']
                        relative = world_to_relative(snapped, center, norm['xyz_scale']).astype(np.float32)
                        if not np.isfinite(relative).all() or len(relative) != len(points):
                            raise ValueError('Invalid occupancy output')
                        clouds[start + i][draw] = relative
            flattened = [cloud for row in clouds for cloud in row]
            offsets = np.concatenate(([0], np.cumsum([len(cloud) for cloud in flattened])))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
            with temporary.open('wb') as handle:
                np.savez_compressed(handle, points=np.concatenate(flattened), offsets=offsets,
                                    frame_ids=np.asarray(frame_ids, dtype=np.int64))
            os.replace(temporary, path)
            record = dict(file=path.relative_to(args.output).as_posix(), split=split,
                sequence=sequence, indices=indices, frame_ids=frame_ids, sha256=file_digest(path),
                points=int(offsets[-1]))
            # Only the owner writes this shard/sidecar. No worker edits the shared index.
            atomic_json(args.output / 'completed' / split / f'{sequence}.json',
                        dict(identity_sha256=signature, record=record))
            completed_here.append(key)
            atomic_json(args.output / 'progress' / f'rank_{rank}.json',
                        dict(rank=rank, world_size=world_size, identity_sha256=signature,
                             completed_this_run=completed_here))
            print(f'[rank {rank}] Completed {key}: {len(indices)} conditions x {args.draws} draws', flush=True)
    if runtime['distributed']:
        torch.distributed.barrier()
    rank0_call(lambda: finalize_pool(args, state, tasks), runtime)
    if rank == 0:
        print(f'Completed generated pool: {args.output / "index.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
