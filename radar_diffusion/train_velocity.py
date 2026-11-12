"""Train or evaluate a measured-V branch with a frozen V3 conditioner."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data import RadarFrameDataset, collate_frames
from .evaluation_protocol import stratified_indices
from .train import load_model_checkpoint, model_geometry_kwargs, resolve_device, seed_everything
from .velocity import VelocityBranch, VelocityConfig, file_digest, load_velocity_branch
from tools.visualize_generation import _validate_checkpoint_cache


def atomic_save(payload, path):
    temporary = path.with_suffix('.tmp')
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_training_resume(output, resume):
    """Reuse empty directories and resume completed epochs without deleting files."""
    if not output.exists():
        return resume
    if not output.is_dir():
        raise FileExistsError(f'Training output is not a directory: {output}')
    last = output / 'last.pt'
    if resume:
        if any(output.iterdir()) and last.resolve() != Path(resume).resolve():
            raise FileExistsError(f'Output contains existing results; resume {last} or use a new directory')
        return resume
    if last.is_file():
        print(f'Automatically resuming existing velocity checkpoint: {last}', flush=True)
        return str(last)
    if any(output.iterdir()):
        raise FileExistsError(f'Output is nonempty but has no last.pt: {output}; '
                              'keep these files and use a new output directory')
    print(f'Reusing empty output directory: {output}', flush=True)
    return None


def run_epoch(base, branch, loader, device, optimizer=None, *, show_progress=False,
              description='Velocity'):
    branch.train(optimizer is not None)
    totals = dict(nll=0., mean_mae=0., matched_mean_mae=0., unmatched_mean_mae=0.,
                  prior_mae=0., prior_points=0,
                  sign_hits=0, sign_points=0, points=0, frames=0, empty_frames=0)
    with tqdm(loader, desc=description, unit='batch', dynamic_ncols=True,
              mininterval=.5, disable=not show_progress) as progress:
        for batch in progress:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            mask = batch['mask']
            totals['frames'] += len(mask)
            totals['empty_frames'] += int((~mask.any(-1)).sum())
            if not bool(mask.any()):
                if show_progress:
                    progress.set_postfix(frames=totals['frames'], empty=totals['empty_frames'], refresh=False)
                continue
            with torch.no_grad():
                condition = base._prepare_condition(batch['features'], **model_geometry_kwargs(batch))
            with torch.set_grad_enabled(optimizer is not None):
                params = branch(batch['points'], condition, batch['surface_features'])
                nll = branch.nll(params, batch['velocity'])
                # Each nonempty frame has equal weight regardless of its point count.
                active = mask.any(-1)
                loss = ((nll * mask).sum(-1) / mask.sum(-1).clamp_min(1))[active].mean()
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite velocity loss')
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(branch.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
            with torch.no_grad():
                mean = branch.mean(params)
                totals['nll'] += float(nll[mask].sum())
                totals['mean_mae'] += float((mean - batch['velocity']).abs()[mask].sum())
                matched = mask & params['prior_valid']
                totals['matched_mean_mae'] += float((mean - batch['velocity']).abs()[matched].sum())
                totals['unmatched_mean_mae'] += float((mean - batch['velocity']).abs()[mask & ~matched].sum())
                prior = params['prior'] * branch.config.velocity_scale
                totals['prior_mae'] += float((prior - batch['velocity']).abs()[matched].sum())
                totals['prior_points'] += int(matched.sum())
                moving = mask & (batch['velocity'].abs() > .2 * branch.config.csv_units_per_mps)
                totals['sign_hits'] += int(((mean.sign() == batch['velocity'].sign()) & moving).sum())
                totals['sign_points'] += int(moving.sum())
                totals['points'] += int(mask.sum())
                if show_progress:
                    progress.set_postfix(loss=f'{float(loss):.4f}',
                        nll=f"{totals['nll']/totals['points']:.4f}",
                        mae=f"{totals['mean_mae']/totals['points']:.4f}", refresh=False)
    return dict(**totals,
        nll_per_point=totals['nll'] / totals['points'] if totals['points'] else None,
        conditional_mean_mae=totals['mean_mae'] / totals['points'] if totals['points'] else None,
        conditional_mean_mae_matched=totals['matched_mean_mae'] / totals['prior_points'] if totals['prior_points'] else None,
        conditional_mean_mae_unmatched=totals['unmatched_mean_mae'] / (totals['points']-totals['prior_points'])
            if totals['points'] > totals['prior_points'] else None,
        geometric_prior_mae_matched=totals['prior_mae'] / totals['prior_points'] if totals['prior_points'] else None,
        moving_sign_accuracy=totals['sign_hits'] / totals['sign_points'] if totals['sign_points'] else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--xyz-checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume', help='Trusted velocity branch checkpoint; otherwise auto-resume output/last.pt')
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--components', type=int, default=3)
    parser.add_argument('--velocity-scale', type=float, default=1.)
    parser.add_argument('--csv-units-per-mps', type=float, default=1.,
                        help='CSV units representing 1 m/s; converts only the geometric prior, not labels')
    parser.add_argument('--velocity-positive', choices=('away', 'toward'), required=True,
                        help='Convention of the measured CSV V; labels are retained as recorded')
    parser.add_argument('--max-train-examples', type=int, default=0)
    parser.add_argument('--max-eval-examples', type=int, default=512)
    parser.add_argument('--seed', type=int, default=20261107)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--no-progress', action='store_true',
                        help='Disable terminal training/validation progress bars')
    parser.add_argument('--preload-data', action='store_true',
                        help='Keep decoded train/validation sequences in CPU memory')
    args = parser.parse_args(argv)
    if (args.epochs < 1 or args.batch_size < 1 or args.components < 1
            or args.max_train_examples < 0 or args.max_eval_examples < 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or not math.isfinite(args.velocity_scale) or args.velocity_scale <= 0
            or not math.isfinite(args.csv_units_per_mps) or args.csv_units_per_mps <= 0):
        parser.error('Invalid training limits or velocity scale')
    if args.evaluate_only and not args.resume:
        parser.error('--evaluate-only requires --resume')
    if args.split == 'test' and not args.evaluate_only:
        parser.error('Training model selection uses validation; test is evaluation-only')
    output = Path(args.output)
    if not args.evaluate_only:
        args.resume = resolve_training_resume(output, args.resume)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    print(f'Loading frozen XYZ checkpoint on {device}: {args.xyz_checkpoint}', flush=True)
    base, xyz_payload, norm = load_model_checkpoint(args.xyz_checkpoint, device)
    if getattr(base.config, 'architecture', None) not in ('radar_density_v3', 'radar_visibility_v4') or base.config.surface_dim != 22:
        parser.error('A V3/V4 XYZ checkpoint with 22D surface velocity is required')
    base.requires_grad_(False)
    validation = RadarFrameDataset(args.cache, args.split, include_velocity=True)
    _validate_checkpoint_cache(base, xyz_payload, norm, validation.index)
    signature = file_digest(Path(args.cache) / 'index.json')
    xyz_digest = file_digest(args.xyz_checkpoint)
    config = VelocityConfig(base.config.width, float(norm['xyz_scale']), components=args.components,
                            heads=base.config.heads, velocity_scale=args.velocity_scale,
                            csv_units_per_mps=args.csv_units_per_mps, positive_direction=args.velocity_positive)
    saved = None
    if args.resume:
        branch, saved = load_velocity_branch(args.resume, args.xyz_checkpoint, device)
        if saved['velocity_config'] != asdict(config) or saved['cache_index_sha256'] != signature:
            raise ValueError('Resume velocity configuration or cache differs')
        if not args.evaluate_only:
            for key in ('batch_size', 'learning_rate', 'max_train_examples', 'max_eval_examples', 'seed'):
                if saved['arguments'][key] != vars(args)[key]:
                    raise ValueError(f'Resume setting differs: {key}')
    else:
        branch = VelocityBranch(config).to(device)
    selected = stratified_indices(validation, args.max_eval_examples, args.seed)
    if not selected:
        raise ValueError('Evaluation split has no conditions')
    eval_loader = DataLoader(Subset(validation, selected), batch_size=args.batch_size, collate_fn=collate_frames)
    if args.evaluate_only:
        if output.exists():
            raise FileExistsError(output)
        report = run_epoch(base, branch, eval_loader, device, show_progress=not args.no_progress,
                           description=f'Velocity {args.split} [{device}]')
        report.update(split=args.split, velocity_config=asdict(config),
                      cache_index_sha256=signature, xyz_checkpoint_sha256=xyz_digest,
                      velocity_checkpoint_sha256=file_digest(args.resume), seed=args.seed,
                      max_eval_examples=args.max_eval_examples,
                      scope='measured V at real XYZ; conditional-mean MAE and likelihood; no XYZ generation')
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report), flush=True)
        return 0
    training = RadarFrameDataset(args.cache, 'train', include_velocity=True)
    indices = stratified_indices(training, args.max_train_examples, args.seed)
    if not indices:
        raise ValueError('Training split has no conditions')
    if set(training.names) & set(validation.names):
        raise ValueError('Training and validation sequences overlap')
    if args.preload_data:
        for label, dataset in (('train', training), ('val', validation)):
            size = dataset.preload()
            print(f'Preloaded {label}: {size / 1024**3:.2f} GiB', flush=True)
    rng = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(Subset(training, indices), batch_size=args.batch_size, shuffle=True,
                              generator=rng, collate_fn=collate_frames)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=args.learning_rate)
    first, best = 0, math.inf
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['loader_rng'])
        first, best = saved['epoch'], saved['best_nll']
        if args.epochs <= first:
            raise ValueError('--epochs must exceed the number of already completed epochs')
    output.mkdir(parents=True, exist_ok=True)
    print(f'Velocity training [{device}] | train frames={len(indices)}, val frames={len(selected)}, '
          f'batch size={args.batch_size}, epochs={first + 1}..{args.epochs}', flush=True)
    for epoch in range(first, args.epochs):
        train_report = run_epoch(base, branch, train_loader, device, optimizer,
            show_progress=not args.no_progress, description=f'Velocity train {epoch+1}/{args.epochs} [{device}]')
        if not train_report['points']:
            raise ValueError('Training cohort contains only empty clouds')
        val_report = run_epoch(base, branch, eval_loader, device,
            show_progress=not args.no_progress, description=f'Velocity val {epoch+1}/{args.epochs} [{device}]')
        score = val_report['nll_per_point']
        if score is None:
            raise ValueError('Validation cohort contains only empty clouds')
        improved = score < best
        best = min(best, score)
        payload = dict(format='conditional_velocity_v1', velocity_config=asdict(config),
            velocity_state_dict=branch.state_dict(), xyz_checkpoint_sha256=xyz_digest,
            cache_index_sha256=signature, epoch=epoch+1, best_nll=best,
            optimizer=optimizer.state_dict(), loader_rng=rng.get_state(), arguments=vars(args),
            normalization=norm, alignment_status=xyz_payload.get('alignment_status', 'unknown'),
            partial=bool(xyz_payload.get('partial') or training.index.get('partial') or args.max_train_examples),
            train=train_report, validation=val_report)
        atomic_save(payload, output / 'last.pt')
        if improved:
            atomic_save(payload, output / 'best.pt')
        event = dict(epoch=epoch+1, train=train_report, validation=val_report)
        with (output / 'metrics.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(event) + '\n')
        print(json.dumps(event), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
