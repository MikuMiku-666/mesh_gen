"""Compare official XYZ and XYZV backends on the same held-out V4 clouds."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

from tools.compare_v6_synthetic_eval import METRICS, load_frames, mean, summarize
from tools.evaluate_v6_xyz_pair import digest


SEEDS = (20261112, 20261113, 20261114)
TASKS = {
    'xyz': 'v6_xyz_ptv2_official_g6_8_10_w51_b32',
    'xyzv': 'v6_ptv2_official_enc3_g6_8_10_w51_b32',
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def checkpoint_info(root, checkpoints):
    import torch

    info = {}
    for name, channels in (('xyz', 3), ('xyzv', 4)):
        path = checkpoints[name]
        checksum = digest(path)
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        config = checkpoint['config']
        epoch = int(checkpoint['epoch'])
        if (config['model_version'] != 'v6' or config['in_channels'] != channels
                or config['v6_ptv2_config']['backend'] != 'official'
                or epoch <= config['v3_skeleton_epochs']):
            raise ValueError(f'{path}: expected a {channels}-channel official V6 with trained IK')
        info[name] = dict(path=str(path), sha256=checksum, epoch=epoch,
                          split=(root / config['split_manifest']).resolve(), config=config)
        del checkpoint
    xyz, xyzv = (info[name] for name in TASKS)
    for key in ('v6_ptv2_config', 'smpl_model_file', 'clip_len', 'val_clip_stride',
                'fps_aug_seed', 'max_points', 'center_align', 'center_method', 'use_amp'):
        if xyz['config'][key] != xyzv['config'][key]:
            raise ValueError(f'Checkpoint settings differ for {key}')
    return info


def inputs_for_cohort(export, cache_index, checkpoint_splits, real):
    xyz_split, xyzv_split = checkpoint_splits
    xyz, xyzv = (read_json(path) for path in checkpoint_splits)
    cached = read_json(cache_index)
    names = sorted(set(xyz['groups']['test']) & set(xyzv['groups']['test']) & set(cached['splits']['test']))
    if not names:
        raise ValueError('The two V6 test splits and the V4 test split have no common sequences')

    manifest = dict(xyzv, groups={'train': [], 'val': [], 'test': names},
                    actions={name: xyzv['actions'][name] for name in names})
    inputs = {'real': real}
    exports = {}
    split_digests = {digest(xyz_split), digest(xyzv_split)}
    cache_digest = digest(cache_index)
    for seed in SEEDS:
        label = f'pred_s{seed}'
        folder = export / label
        metadata = read_json(folder / 'export_meta.json')
        identity = metadata['identity']
        if (identity['format'] != 'v6_synthetic_export_v2' or identity['seed'] != seed
                or identity['count_mode'] != 'pred' or identity['velocity_output'] != 'mean'
                or not identity.get('velocity_checkpoint_sha256')
                or identity['source_split_sha256'] not in split_digests
                or identity['cache_index_sha256'] != cache_digest):
            raise ValueError(f'{folder}: expected a matching held-out V4 export with model-predicted V')
        records = {row['sequence']: row for row in metadata['sequences']}
        for name in names:
            row = records.get(name)
            if row is None or row['split'] != 'test':
                raise ValueError(f'{folder}: missing test export for {name}')
            for base, csv_hash in ((folder, row['csv_sha256']), (real, row['source_csv_sha256'])):
                if digest(base / name / 'pointcloud' / 'pcdata_aligned.csv') != csv_hash:
                    raise ValueError(f'{base / name}: point cloud changed since export')
                if digest(base / name / 'smpl' / 'smpl.json') != row['smpl_sha256']:
                    raise ValueError(f'{base / name}: SMPL labels changed since export')
        exports[label] = {key: value for key, value in identity.items() if key not in ('set', 'seed')}
        inputs[label] = folder
    if any(identity != next(iter(exports.values())) for identity in exports.values()):
        raise ValueError('V4 export settings differ across seeds')
    return manifest, inputs, next(iter(exports.values()))


def read_evaluation(directory, names, checkpoint, velocity_mode, fps_source):
    metadata = read_json(directory / 'summary.json')['metadata']
    if (metadata['checkpoint'] != str(checkpoint['path']) or metadata['checkpoint_epoch'] != checkpoint['epoch']
            or metadata['input_velocity_mode'] != velocity_mode or sorted(metadata['test_members']) != names
            or metadata['amp_effective'] != checkpoint['config']['use_amp']):
        raise ValueError(f'{directory}: evaluation used unexpected weights, velocity mode, split or precision')
    with (directory / 'coverage.csv').open(encoding='utf-8-sig', newline='') as handle:
        coverage = list(csv.DictReader(handle))
    if (sorted(row['sequence'] for row in coverage) != names
            or any(row['fps_source'] != fps_source or int(row['evaluated_frames']) <= 0 for row in coverage)):
        raise ValueError(f'{directory}: invalid FPS source or test coverage')
    frames = load_frames(directory)
    for row in coverage:
        if sum(key[0] == row['sequence'] for key in frames) != int(row['evaluated_frames']):
            raise ValueError(f'{directory}: coverage and per-frame rows disagree')
    return frames


def write_comparison(out, names, checkpoints, results, export_identity):
    evaluated_frames = {name: {label: len(rows) for label, rows in model.items()}
                        for name, model in results.items()}
    common = set.intersection(*(set(rows) for model in results.values() for rows in model.values()))
    if {key[0] for key in common} != set(names):
        raise ValueError('At least one test sequence has no shared evaluation endpoint')
    metrics = {field: {key for key in common if all(field in rows[key]
               for model in results.values() for rows in model.values())} for field, _ in METRICS}
    if {key[0] for key in metrics['mpjpe_mm']} != set(names):
        raise ValueError('At least one test sequence has no shared finite MPJPE')
    for model in results.values():
        for name, rows in model.items():
            model[name] = {key: {field: value for field, value in rows[key].items()
                                 if field not in metrics or key in metrics[field]} for key in common}

    seed_reports = {}
    lines = ['# Official V6 XYZ vs XYZV on V4 test clouds', '',
             f'Test cohort contains {len(names)} sequences and {len(common)} endpoints shared by all runs.',
             f'Checkpoint epochs are {checkpoints["xyz"]["epoch"]} (XYZ) and '
             f'{checkpoints["xyzv"]["epoch"]} (XYZV).', '',
             'Δ is V4 error minus the real-input error for the same model. '
             'Δ difference is XYZV Δ minus XYZ Δ. Each metric uses endpoints finite in every run.', '',
             '| Seed | Metric | XYZ real | XYZ V4 | XYZ Δ | XYZV real | XYZV V4 | XYZV Δ | Δ difference |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    macro_gaps = {'xyz': [], 'xyzv': []}
    for seed in SEEDS:
        label = f'pred_s{seed}'
        reports = {name: summarize(model['real'], model[label], common_keys=common)
                   for name, model in results.items()}
        seed_reports[label] = {name: dict(summary=summary, per_sequence=per_sequence)
                               for name, (summary, per_sequence) in reports.items()}
        for field, title in METRICS:
            xyz, xyzv = (reports[name][0] for name in TASKS)
            xyz_gap, xyzv_gap = xyz[f'delta_{field}'], xyzv[f'delta_{field}']
            gap_difference = xyzv_gap - xyz_gap if xyz_gap is not None and xyzv_gap is not None else None
            cells = (xyz[f'gt_{field}'], xyz[f'run_{field}'], xyz_gap,
                     xyzv[f'gt_{field}'], xyzv[f'run_{field}'], xyzv_gap, gap_difference)
            lines.append(f'| {seed} | {title} | ' + ' | '.join(
                'n/a' if value is None else f'{value:.2f}' for value in cells) + ' |')
        for name, (summary, _) in reports.items():
            macro_gaps[name].append(summary['sequence_macro_run_mpjpe_mm']
                                    - summary['sequence_macro_gt_mpjpe_mm'])

    macro = {name: mean(values) for name, values in macro_gaps.items()}
    macro['gap_difference'] = macro['xyzv'] - macro['xyz']
    lines += ['', 'Sequence-macro MPJPE Δ (mm), averaged over the three seeds. '
                  f'XYZ {macro["xyz"]:+.2f}, XYZV {macro["xyzv"]:+.2f}, '
                  f'XYZV minus XYZ {macro["gap_difference"]:+.2f}.', '',
              'The XYZ gap reflects sensitivity to the generated geometry, point counts and temporal input. '
              'The gap difference also depends on the separately trained backends and their checkpoint epochs.']
    report = dict(sequences=names, evaluated_frames=evaluated_frames, common_frames=len(common),
                  finite_frames={field: len(keys) for field, keys in metrics.items()},
                  checkpoints={name: dict(path=str(item['path']), epoch=item['epoch'], sha256=item['sha256'])
                               for name, item in checkpoints.items()},
                  export=export_identity, sequence_macro_mpjpe_delta_mm=macro, seeds=seed_reports)
    (out / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mm-smpl-root', type=Path, default=Path('../mm-smpl'))
    parser.add_argument('--export-root', type=Path, default=Path('runs/v6_synth_v4cosine_v2'))
    parser.add_argument('--v4-cache-index', type=Path,
                        default=Path('data_cache/single_person_v4_visibility_training/index.json'))
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    root = args.mm_smpl_root.resolve()
    paths = {name: root / 'checkpoints' / 'smplv6' / task / 'best.pt' for name, task in TASKS.items()}
    checkpoints = checkpoint_info(root, paths)
    real = root / checkpoints['xyzv']['config']['data_root']
    manifest, inputs, export_identity = inputs_for_cohort(
        args.export_root.resolve(), args.v4_cache_index,
        tuple(checkpoints[name]['split'] for name in TASKS), real)
    names = manifest['groups']['test']
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    split = out / 'split.json'
    split.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'Common test cohort ({len(names)}): {", ".join(names)}', flush=True)

    results = {name: {} for name in TASKS}
    for label, data in inputs.items():
        cache = (root / checkpoints['xyzv']['config']['fps_cache_root']
                 if label == 'real' else out / 'unused_fps_cache' / label)
        for name, path in paths.items():
            mode = 'absent_xyz_only' if name == 'xyz' else 'original'
            fps_source = 'cache_variant_0' if label == 'real' else 'in_memory_fallback'
            directory = out / name / label
            print(f'Evaluating {name} on {label}', flush=True)
            command = [sys.executable, '-u', 'eval_smpl.py', '--version', 'v6', '--checkpoint', str(path),
                       '--split-manifest', str(split), '--data-root', str(data), '--cache-root', str(cache),
                       '--out-dir', str(directory), '--device', 'cuda', '--precision', 'training',
                       '--batch-size', str(args.batch_size), '--no-device-prefetch']
            if label == 'real':
                command.append('--require-cache')
            subprocess.run(command, cwd=root, check=True)
            results[name][label] = read_evaluation(directory, names, checkpoints[name], mode, fps_source)
        xyz, xyzv = (results[name][label] for name in TASKS)
        if xyz.keys() != xyzv.keys() or any(xyz[key]['valid_points'] != xyzv[key]['valid_points'] for key in xyz):
            raise ValueError(f'{label}: the backends used different endpoints or FPS point counts')
    for name, path in paths.items():
        if digest(path) != checkpoints[name]['sha256']:
            raise ValueError(f'{path}: weights changed during evaluation')
    write_comparison(out, names, checkpoints, results, export_identity)
    print(out / 'comparison.md', flush=True)


if __name__ == '__main__':
    main()
