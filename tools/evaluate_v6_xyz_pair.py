"""Evaluate paired exports with one frozen V6-XYZ and summarize common endpoints."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


INPUTS = ('real', 'v4', 'v5')


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def v6_worker(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--smplx-import-root', type=Path)
    parser.add_argument('--cuda-memory-fraction', type=float)
    options, args = parser.parse_known_args(argv)
    sys.path.insert(0, str(Path.cwd()))
    import torch
    if options.smplx_import_root:
        sys.path.insert(0, str(options.smplx_import_root))
    import eval_smpl

    torch.set_num_threads(2)
    if options.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(options.cuda_memory_fraction, 0)
    checkpoint_path = eval_smpl.parse_args(args).checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    saved = checkpoint['config']
    if saved.get('model_version') != 'v6' or saved.get('in_channels') != 3:
        raise ValueError('expected a frozen, three-channel V6-XYZ checkpoint')
    del checkpoint

    add_temporal_metrics = eval_smpl.add_temporal_metrics

    def save_pelvis(rows, predicted, target, *, prefix=''):
        add_temporal_metrics(rows, predicted, target, prefix=prefix)
        if not prefix:
            for row, pred, gt in zip(rows, predicted[:,0,:], target[:,0,:]):
                for axis, x, y in zip('xyz', pred, gt):
                    row[f'predicted_pelvis_{axis}_m'] = float(x)
                    row[f'gt_pelvis_{axis}_m'] = float(y)

    eval_smpl.add_temporal_metrics = save_pelvis
    return eval_smpl.main(args)


def pelvis_rows(path):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row['sequence'], int(row['frame'])
            if key in result:
                raise ValueError(f'duplicate V6 endpoint {key} in {path}')
            xyz = np.asarray([[float(row[f'{kind}_pelvis_{axis}_m']) for axis in 'xyz']
                              for kind in ('predicted', 'gt')])
            if not np.isfinite(xyz).all():
                raise ValueError(f'invalid pelvis at {key} in {path}')
            if abs(np.linalg.norm(xyz[0]-xyz[1])*1000-float(row['pelvis_error_mm'])) > .002:
                raise ValueError(f'pelvis coordinates disagree with the V6 metric at {key}')
            result[key] = xyz
    return result


def pelvis_comparison(evaluation, output, exported):
    datasets = {name:pelvis_rows(evaluation/name/'per_frame.csv') for name in INPUTS}
    common = sorted(set.intersection(*(set(rows) for rows in datasets.values())))
    if not common:
        raise ValueError('no common V6 endpoints')
    keys = set(common)
    pairs = []
    for sequence, frame in common:
        key = sequence, frame
        gt = datasets['real'][key][1]
        for version in ('v4', 'v5'):
            np.testing.assert_allclose(datasets[version][key][1], gt, atol=1e-5, rtol=0)
        previous = sequence, frame-1
        earlier = sequence, frame-2
        if previous not in keys:
            continue
        true_step = gt-datasets['real'][previous][1]
        original_frame = exported['sequences'][sequence]['original_start']+frame
        row = dict(sequence=sequence, previous_original_frame=original_frame-1,
                   original_frame=original_frame, gt_step_mm=float(np.linalg.norm(true_step)*1000))
        for version, data in datasets.items():
            delta = data[key]-data[previous]
            step_error = delta[0]-true_step
            row[f'{version}_step_mm'] = float(np.linalg.norm(delta[0])*1000)
            row[f'{version}_step_error_mm'] = float(np.linalg.norm(step_error)*1000)
            row[f'{version}_second_difference_error_mm'] = None
            if earlier in keys:
                previous_delta = data[previous]-data[earlier]
                reference_delta = datasets['real'][previous][1]-datasets['real'][earlier][1]
                previous_error = previous_delta[0]-reference_delta
                row[f'{version}_second_difference_error_mm'] = float(np.linalg.norm(step_error-previous_error)*1000)
        pairs.append(row)
    columns = tuple(pairs[0])[3:] if pairs else ()

    def summary(rows):
        result = {}
        for column in columns:
            values = [row[column] for row in rows if row[column] is not None]
            if values:
                result[column] = dict(n=len(values), mean=float(np.mean(values)), p95=float(np.quantile(values,.95)))
        return result

    result = dict(common_frames=len(common), consecutive_pairs=len(pairs), near_static_threshold_mm=10,
                  temporal=summary(pairs), near_static=summary([row for row in pairs if row['gt_step_mm']<=10]))
    (output/'pelvis_temporal.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if pairs:
        with (output/'pelvis_steps.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('export-root', 'mm-smpl-root', 'v6-checkpoint'):
        parser.add_argument('--'+option, type=lambda path: Path(path).resolve(), required=True)
    parser.add_argument('--smpl-model', type=lambda path: Path(path).resolve())
    parser.add_argument('--smplx-import-root', type=lambda path: Path(path).resolve())
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--batch-size', type=int, default=6)
    parser.add_argument('--cuda-memory-fraction', type=float)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or (args.cuda_memory_fraction is not None
                             and (args.device != 'cuda' or not 0 < args.cuda_memory_fraction <= 1)):
        parser.error('invalid batch size or CUDA memory fraction')
    root = args.export_root
    generation = root/'generation.json'
    exported = json.loads(generation.read_text(encoding='utf-8'))
    names = set(exported['identity']['names'])
    if exported['identity']['format'] != 'v6_xyz_paired_export_v1' or names != set(exported['sequences']):
        raise ValueError('the paired export is incomplete')
    manifest = root/'split.json'
    evaluated = set(json.loads(manifest.read_text(encoding='utf-8'))['groups']['test'])
    if names != evaluated:
        raise ValueError('the V6 evaluation manifest does not match the exported sequences')
    for name, record in exported['sequences'].items():
        for version in INPUTS:
            base = root/version/name
            paths = (base/'pointcloud'/'pcdata_aligned.csv', base/'smpl'/'smpl.json')
            if [digest(path) for path in paths] != record['input_hashes'][version]:
                raise ValueError(f'{name}: {version} input changed after export')

    evaluation = root/'evaluation'
    model = args.smpl_model or args.mm_smpl_root/'smplx'/'smpl'/'SMPL_NEUTRAL.npz'
    identity_path = evaluation/'identity.json'
    identity = dict(generation=digest(generation), manifest=digest(manifest), checkpoint=digest(args.v6_checkpoint),
                    smpl_model=digest(model), evaluator=digest(args.mm_smpl_root/'eval_smpl.py'),
                    device=args.device, batch_size=args.batch_size, precision='fp32')
    if identity_path.exists():
        if not args.resume or json.loads(identity_path.read_text(encoding='utf-8')) != identity:
            raise ValueError('evaluation identity mismatch or --resume omitted; use a new export root')
    else:
        if evaluation.exists() and any(evaluation.iterdir()):
            raise ValueError('evaluation directory is occupied')
        evaluation.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(json.dumps(identity, indent=2)+'\n', encoding='utf-8')
    worker = [sys.executable, '-B', '-u', '-X', 'utf8', str(Path(__file__).resolve()), '_v6_worker']
    if args.smplx_import_root:
        worker += ['--smplx-import-root', str(args.smplx_import_root)]
    if args.cuda_memory_fraction is not None:
        worker += ['--cuda-memory-fraction', str(args.cuda_memory_fraction)]
    common = ['--version','v6','--checkpoint',str(args.v6_checkpoint),'--split-manifest',str(manifest),
              '--smpl-model',str(model),'--device',args.device,'--precision','fp32',
              '--batch-size',str(args.batch_size),'--no-device-prefetch']
    for name in INPUTS:
        folder = evaluation/name
        complete = folder/'paired_complete.json'
        if complete.exists():
            payload = json.loads(complete.read_text(encoding='utf-8'))
            if any(digest(folder/key) != value for key, value in payload.items()):
                raise ValueError(f'{name}: results changed after V6 evaluation')
            continue
        cache = root/'unused_fps_cache'/name
        if cache.exists() and any(cache.iterdir()):
            raise ValueError(f'{cache}: expected an empty FPS cache')
        if digest(args.v6_checkpoint) != identity['checkpoint']:
            raise ValueError('the V6 checkpoint changed before inference')
        print(f'Evaluating {name} with V6-XYZ', flush=True)
        subprocess.run(worker+common+['--data-root',str(root/name),'--cache-root',str(cache),'--out-dir',str(folder)],
                       cwd=args.mm_smpl_root, check=True)
        if digest(args.v6_checkpoint) != identity['checkpoint']:
            raise ValueError('the V6 checkpoint changed during inference')
        files = ('per_frame.csv', 'coverage.csv', 'summary.json')
        complete.write_text(json.dumps({name:digest(folder/name) for name in files},indent=2)+'\n',encoding='utf-8')

    from tools.compare_v6_synthetic_eval import main as compare
    output = root/'comparison'
    compare(['--gt-dir',str(evaluation/'real'),'--set',f'v4={evaluation/"v4"}',
             '--set',f'v5={evaluation/"v5"}','--output-dir',str(output)])
    pelvis_comparison(evaluation, output, exported)
    return 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['_v6_worker']:
        raise SystemExit(v6_worker(sys.argv[2:]))
    raise SystemExit(main())
