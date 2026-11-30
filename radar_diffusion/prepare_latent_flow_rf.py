"""Export split-aligned CFAR Top-128 inputs for latent-flow training."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal
import filecmp
from itertools import islice, zip_longest
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tqdm import tqdm

from .latent_flow import RF_POINTS


def _plan(root, sequence, calibration, seed, gain):
    source = root / sequence
    smpl = source / 'smpl' / 'smpl.json'
    timestamps = source / 'pointcloud' / 'pcdata_aligned.csv'
    if not smpl.is_file() or not timestamps.is_file():
        raise ValueError(f'Missing SMPL or timestamps for {sequence}')
    options = dict(seed=seed, gain=gain)
    for name, n in [('origin', 3), ('rotation_deg', 3), ('sensor_origin', 3), ('crop', 6)]:
        if name not in calibration and name in ('sensor_origin', 'crop'):
            continue
        values = calibration.get(name)
        if not isinstance(values, list) or len(values) != n or not all(math.isfinite(x) for x in values):
            raise ValueError(f'{sequence} needs a finite {name} with {n} values')
        options[name] = values
    if 'motion_fps' in calibration:
        fps = calibration['motion_fps']
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'Invalid motion_fps for {sequence}')
        options['motion_fps'] = fps
    return smpl, timestamps, options


def _identity(plan, model, frames):
    smpl, timestamps, options = plan
    return dict(smpl=str(smpl), timestamps=str(timestamps), model=str(model), frames=frames,
                options=options, rd_top_k=RF_POINTS)


def _reuse(target, prior, plan, model, frames):
    marker = prior / 'export.json'
    if not marker.is_file() or not all((prior / f).is_file() for f in ('points.csv', 'frames.jsonl', 'config.json')):
        return False
    smpl, timestamps, _ = plan
    previous = json.loads(marker.read_text(encoding='utf-8'))
    wanted = _identity(plan, model, frames)
    if any(previous.get(key) != wanted[key] for key in ('frames', 'options', 'rd_top_k')):
        return False
    for key, path in [('smpl', smpl), ('model', model)]:
        source = Path(previous[key])
        if not source.is_file() or (not source.samefile(path) and not filecmp.cmp(source, path, shallow=False)):
            return False
    # The simulator uses only the timestamp column, and the old export records it verbatim.
    with timestamps.open(encoding='utf-8-sig', newline='') as capture, (prior / 'frames.jsonl').open(encoding='utf-8') as records:
        current_times = (Decimal(row[0].strip()) for row in csv.reader(capture) if row)
        if frames is not None:
            current_times = islice(current_times, frames)
        exported_times = (Decimal(json.loads(line)['timestamp']) for line in records)
        if any(current != exported for current, exported in zip_longest(current_times, exported_times)):
            return False
    if target.exists() or target.is_symlink():
        return target.is_symlink() and target.resolve() == prior.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(prior.resolve(), target_is_directory=True)
    return True


def _export(target, plan, model, frames):
    smpl, timestamps, options = plan
    identity = _identity(plan, model, frames)
    if target.exists():
        marker = target / 'export.json'
        if (marker.is_file() and json.loads(marker.read_text(encoding='utf-8')) == identity
                and all((target / f).is_file() for f in ('points.csv', 'frames.jsonl', 'config.json'))):
            return
        raise ValueError(f'Use a new RF output root for changed or incomplete exports: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', '-m', 'radar_diffusion.fmcw_cli', '--smpl', str(smpl),
               '--timestamps', str(timestamps), '--model', str(model), '--scattering', 'rf-genesis',
               '--no-rda-aggregate', '--rd-top-k', str(RF_POINTS)]
    for key, value in options.items():
        command.append('--' + key.replace('_', '-'))
        command.extend(map(str, value if isinstance(value, list) else [value]))
    if frames is not None:
        command.extend(['--frames', str(frames)])
    with TemporaryDirectory(prefix=f'.{target.name}.', dir=target.parent) as temp:
        out = Path(temp) / 'export'
        env = os.environ | {'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
        subprocess.run([*command, '--output', str(out)], env=env, check=True)
        (out / 'export.json').write_text(json.dumps(identity, indent=2), encoding='utf-8')
        out.rename(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'data-root', 'calibrations', 'smpl-model', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--reuse-root', type=Path, help='reuse compatible complete simulator exports from this root')
    parser.add_argument('--split', nargs='+', choices=('train', 'val', 'test'), default=['train', 'val'])
    parser.add_argument('--sequence', action='append', help='repeat to export specific full sequence keys')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--frames', type=int, help='limit each sequence to its first frames for smoke testing')
    parser.add_argument('--gain', type=float, default=1e8)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if (args.workers < 1 or args.frames is not None and args.frames < 1
            or not math.isfinite(args.gain) or args.gain <= 0 or args.seed < 0):
        parser.error('Workers, frame limit and gain must be positive and seed must be nonnegative')
    model = args.smpl_model.resolve()
    if not model.is_file():
        parser.error('SMPL model does not exist')
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    calibration = json.loads(args.calibrations.read_text(encoding='utf-8'))
    available = sorted({name for split in args.split for name in index['splits'][split]})
    sequences = sorted(set(args.sequence)) if args.sequence else available
    if set(sequences) - set(available):
        parser.error('All sequence keys must belong to the selected splits')
    missing = [s for s in sequences if s not in calibration]
    if missing:
        parser.error(f'Missing calibration for {len(missing)} sequence(s): {", ".join(missing[:5])}')
    root = args.data_root.resolve()
    output = args.output.resolve()
    tasks = [(name, _plan(root, name, calibration[name], args.seed, args.gain)) for name in sequences]
    reuse = args.reuse_root.resolve() if args.reuse_root else None
    if reuse is not None and (not reuse.is_dir() or reuse == output):
        parser.error('Reuse root must be an existing directory distinct from the output root')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if reuse is not None:
            checks = pool.map(lambda task: _reuse(output / task[0], reuse / task[0], task[1], model, args.frames), tasks)
            reused = list(tqdm(checks, total=len(tasks), unit='sequence', desc='Checking reusable XYZV'))
            print(f'Reusing {sum(reused)} sequences; preparing {len(tasks) - sum(reused)} remaining', flush=True)
            tasks = [task for task, found in zip(tasks, reused) if not found]
        jobs = pool.map(lambda task: _export(output / task[0], task[1], model, args.frames), tasks)
        for _ in tqdm(jobs, total=len(tasks), unit='sequence', desc='Simulated radar XYZV'):
            pass


if __name__ == '__main__':
    main()
