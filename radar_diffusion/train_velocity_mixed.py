"""Fine-tune measured-V distributions on paired real and cached generated XYZ."""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data import RadarFrameDataset, collate_frames
from .evaluation_protocol import stratified_indices
from .train import load_model_checkpoint, model_geometry_kwargs, seed_everything
from .train_velocity import atomic_save, resolve_training_resume, run_epoch
from .velocity import VelocityBranch, VelocityConfig, file_digest, load_velocity_branch
from .velocity_generated import (MixedVelocityDataset, collate_mixed_velocity, mixed_frame_loss,
                                 neighborhood_velocity_loss, source_fingerprint)
from .velocity_distributed import (init_runtime, close_runtime, rank0_call, sum_totals,
                                    ExactGlobalBatchSampler, PaddedMixedDataset)
from tools.visualize_generation import _validate_checkpoint_cache


class _VelocityForward(torch.nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch

    def forward(self, points, condition, surface):
        return self.branch(points, condition, surface)


def run_mixed_epoch(base, branch, loader, device, args, optimizer=None, *, train_module=None, runtime=None):
    base.eval()
    branch.train(optimizer is not None)
    totals = dict(frames=0, active_frames=0, mixed_loss_sum=0., gt_points=0,
                  gt_nll_sum=0., gt_absolute_error_sum=0., generated_points=0,
                  supported_generated_points=0, generated_frames=0, generated_nll_frame_sum=0.,
                  generated_expected_absolute_error_sum=0., nearest_distance_sum_m=0.,
                  reference_nonempty_generated_points=0, neighbor_links=0)
    for raw in tqdm(loader, desc='Mixed velocity train' if optimizer else 'Mixed velocity val',
                    disable=args.no_progress or bool(runtime and runtime['rank'] != 0), unit='batch'):
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in raw.items()}
        with torch.no_grad():
            condition = base._prepare_condition(batch['features'], **model_geometry_kwargs(batch))
        with torch.set_grad_enabled(optimizer is not None):
            # DDP owns exactly one forward graph, with both supervision sources.
            module = train_module if optimizer is not None and train_module is not None else branch
            size = batch['points'].shape[1]
            parameters = module(torch.cat((batch['points'], batch['generated_points']), dim=1),
                                condition, batch['surface_features'])
            gt_parameters = {k: v[:, :size] for k, v in parameters.items()}
            gt_nll = branch.nll(gt_parameters, batch['velocity'])
            gen_parameters = {k: v[:, size:] for k, v in parameters.items()}
            generated = neighborhood_velocity_loss(branch, gen_parameters, batch['generated_points'],
                batch['generated_mask'], batch['points'], batch['mask'], batch['velocity'],
                xyz_scale=branch.config.xyz_scale, k=args.knn_k, radius_m=args.knn_radius_m,
                sigma_m=args.knn_sigma_m)
            loss, per_frame, active = mixed_frame_loss(gt_nll, batch['mask'], generated, args.gt_weight)
            # Even a rank with only an empty/dummy frame must reduce all gradients.
            graph_zero = sum(parameters[k].sum() * 0 for k in ('logits', 'means', 'scales'))
            loss = loss + graph_zero
            finite = torch.isfinite(loss).to(torch.int32)
            global_active = active.sum().to(device=device, dtype=torch.float64)
            if optimizer is not None and runtime and runtime['distributed']:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                dist.all_reduce(global_active)
                # DDP averages rank gradients; this gives the exact global
                # frame mean when ranks have unequal numbers of usable frames.
                loss = per_frame[active].sum() * runtime['world_size'] / global_active.clamp_min(1) + graph_zero
            if not bool(finite):
                raise RuntimeError('Nonfinite mixed velocity loss')
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(branch.parameters(), 1., error_if_nonfinite=True)
                if bool(global_active > 0):
                    optimizer.step()
        with torch.no_grad():
            counts = generated['counts']
            usable = counts > 0
            totals['frames'] += int(batch.get('sample_valid', torch.ones_like(active)).sum())
            totals['active_frames'] += int(active.sum())
            totals['mixed_loss_sum'] += float(per_frame[active].sum())
            totals['gt_points'] += int(batch['mask'].sum())
            totals['gt_nll_sum'] += float(gt_nll[batch['mask']].sum())
            totals['gt_absolute_error_sum'] += float((branch.mean(gt_parameters) - batch['velocity']).abs()[batch['mask']].sum())
            totals['generated_points'] += generated['generated_points']
            totals['supported_generated_points'] += int(counts.sum())
            totals['generated_frames'] += int(usable.sum())
            totals['generated_nll_frame_sum'] += float((generated['loss_sums'] / counts.clamp_min(1))[usable].sum())
            totals['generated_expected_absolute_error_sum'] += generated['expected_absolute_error_sum']
            for key in ('nearest_distance_sum_m', 'reference_nonempty_generated_points', 'neighbor_links'):
                totals[key] += generated[key]
    totals = sum_totals(totals, device, runtime)
    def ratio(a, b):
        return totals[a] / totals[b] if totals[b] else None
    return dict(**totals,
        mixed_frame_nll=ratio('mixed_loss_sum', 'active_frames'),
        gt_nll_per_point=ratio('gt_nll_sum', 'gt_points'),
        gt_mae=ratio('gt_absolute_error_sum', 'gt_points'),
        generated_frame_nll=ratio('generated_nll_frame_sum', 'generated_frames'),
        generated_expected_mae=ratio('generated_expected_absolute_error_sum', 'supported_generated_points'),
        generated_supervision_coverage=ratio('supported_generated_points', 'generated_points'),
        nearest_distance_mean_m=ratio('nearest_distance_sum_m', 'reference_nonempty_generated_points'),
        interpretation='Generated NLL/expected MAE use kNN pseudo-target distributions, not true pointwise V labels')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--generated-cache', type=Path, required=True)
    p.add_argument('--xyz-checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--init-checkpoint', type=Path, help='Warm-start weights only; use a new output root')
    p.add_argument('--resume', type=Path, help='Resume mixed last.pt, including optimizer and epoch')
    p.add_argument('--evaluate-only', action='store_true', help='Evaluate --init-checkpoint or --resume; no training')
    p.add_argument('--preload-data', action='store_true')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, help='GLOBAL batch; default: 32 per rank')
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--components', type=int, default=3)
    p.add_argument('--velocity-positive', choices=('away', 'toward'), default='away')
    p.add_argument('--velocity-scale', type=float, default=1.)
    p.add_argument('--csv-units-per-mps', type=float, default=1.)
    p.add_argument('--gt-weight', type=float, default=.5)
    p.add_argument('--knn-k', type=int, default=4)
    p.add_argument('--knn-radius-m', type=float, default=.20)
    p.add_argument('--knn-sigma-m', type=float, default=.10)
    p.add_argument('--min-generated-coverage', type=float, default=.5,
                   help='Fail instead of selecting a model on mostly unsupported generated points')
    p.add_argument('--seed', type=int, default=20261107)
    p.add_argument('--device', default='auto')
    p.add_argument('--dist-backend', default='auto')
    p.add_argument('--dist-timeout-minutes', type=int, default=360)
    p.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int)
    p.add_argument('--no-progress', action='store_true')
    args = p.parse_args(argv)
    if (min(args.epochs, args.batch_size if args.batch_size is not None else 32, args.components, args.knn_k) < 1
            or not all(math.isfinite(x) and x > 0 for x in (args.learning_rate, args.velocity_scale,
                args.csv_units_per_mps, args.knn_radius_m, args.knn_sigma_m))
            or not 0 < args.gt_weight < 1 or not 0 <= args.min_generated_coverage <= 1):
        p.error('Invalid mixed training parameters')
    if args.resume and args.init_checkpoint:
        p.error('--resume and --init-checkpoint are mutually exclusive')
    if args.evaluate_only and not (args.resume or args.init_checkpoint):
        p.error('Evaluation requires a velocity checkpoint')
    if args.dist_timeout_minutes < 1:
        p.error('Distributed timeout must be positive')
    runtime = init_runtime(args)
    try:
        if args.batch_size is None:
            args.batch_size = 32 * runtime['world_size']
        return _train(args, runtime)
    finally:
        close_runtime()


def _train(args, runtime):
    rank, world_size, device = runtime['rank'], runtime['world_size'], runtime['device']
    if args.batch_size < world_size or args.batch_size % world_size:
        raise ValueError('--batch-size is GLOBAL and must be divisible by world size')
    if not args.evaluate_only:
        args.resume = rank0_call(lambda: resolve_training_resume(args.output, args.resume), runtime)
        if args.resume and args.init_checkpoint:
            raise ValueError('Existing output auto-resumes; omit --init-checkpoint or use a new output')
    else:
        def check_output():
            if args.output.exists():
                raise FileExistsError(args.output)
        rank0_call(check_output, runtime)
    seed_everything(args.seed)
    base, xyz_payload, norm = load_model_checkpoint(args.xyz_checkpoint, device)
    base.requires_grad_(False).eval()
    if base.config.surface_dim != 22:
        raise ValueError('Requires a surface-velocity conditioner')
    references = {s: RadarFrameDataset(args.cache, s, include_velocity=True) for s in ('train', 'val')}
    _validate_checkpoint_cache(base, xyz_payload, norm, references['train'].index)
    if set(references['train'].names) & set(references['val'].names):
        raise ValueError('Reference train/val overlap')
    datasets = {s: MixedVelocityDataset(ref, args.generated_cache, s, all_draws=(s == 'val'), seed=args.seed)
                for s, ref in references.items()}
    pool = datasets['train'].index
    xyz_sha = file_digest(args.xyz_checkpoint)
    if pool['identity']['xyz_checkpoint_sha256'] != xyz_sha:
        raise ValueError('Generated pool uses a different XYZ checkpoint')
    signature = file_digest(args.cache / 'index.json')
    config = VelocityConfig(base.config.width, float(norm['xyz_scale']), components=args.components,
        heads=base.config.heads, positive_direction=args.velocity_positive,
        velocity_scale=args.velocity_scale, csv_units_per_mps=args.csv_units_per_mps)
    checkpoint_path = args.resume or args.init_checkpoint
    saved = None
    init_partial = False
    if checkpoint_path:
        branch, payload = load_velocity_branch(checkpoint_path, args.xyz_checkpoint, device)
        if payload['velocity_config'] != asdict(config) or payload['cache_index_sha256'] != signature:
            raise ValueError('Velocity initialization/resume config or reference cache differs')
        if args.resume:
            saved = payload
        init_partial = bool(payload.get('partial'))
    else:
        branch = VelocityBranch(config).to(device)
    identity = dict(version='mixed_velocity_knn_v2_global_batch', world_size=world_size,
        generated_cache_sha256=file_digest(args.generated_cache / 'index.json'),
        cache_index_sha256=signature, xyz_checkpoint_sha256=xyz_sha,
        **{k: getattr(args, k) for k in ('gt_weight', 'knn_k', 'knn_radius_m', 'knn_sigma_m',
            'min_generated_coverage', 'batch_size', 'learning_rate', 'seed')})
    package = Path(__file__).resolve().parent
    identity['source_sha256'] = source_fingerprint({name: package / name for name in
        ('train_velocity_mixed.py', 'velocity_generated.py', 'velocity_distributed.py', 'velocity.py', 'data.py', 'train_velocity.py')})
    if saved and saved.get('mixed_training') != identity:
        raise ValueError('Mixed resume identity differs; use weights-only initialization in a new output')
    if args.preload_data:
        for split in ('train', 'val'):
            size = references[split].preload() + datasets[split].preload()
            print(f'[rank {rank}] Preloaded {split} reference + generated: {size / 1024**3:.2f} GiB', flush=True)
    rng = torch.Generator().manual_seed(args.seed)
    train_sampler = ExactGlobalBatchSampler(len(datasets['train']), args.batch_size, rank, world_size, args.seed)
    loaders = dict(train=DataLoader(PaddedMixedDataset(datasets['train']), batch_sampler=train_sampler,
        generator=rng, collate_fn=collate_mixed_velocity),
        val=DataLoader(Subset(datasets['val'], list(range(rank, len(datasets['val']), world_size))),
        batch_size=args.batch_size // world_size, collate_fn=collate_mixed_velocity,
        generator=torch.Generator().manual_seed(args.seed)))
    # Keep an unchanged real-point validation cohort alongside the pseudo-target report.
    ids = stratified_indices(references['val'], pool['identity']['max_val_conditions'], pool['identity']['cohort_seed'])
    real_loader = DataLoader(Subset(references['val'], ids), batch_size=args.batch_size, collate_fn=collate_frames,
                             generator=torch.Generator().manual_seed(args.seed))
    if rank == 0:
        print(f'Mixed training: world_size={world_size}, global batch={args.batch_size}, '
              f'batch/rank={args.batch_size // world_size}; {len(datasets["train"])} conditions, '
              f'{datasets["train"].draws} stored draws; validation: {len(datasets["val"])} condition/draw pairs', flush=True)
    if args.evaluate_only:
        report = dict(mixed_training=identity,
            mixed_validation=run_mixed_epoch(base, branch, loaders['val'], device, args, runtime=runtime),
            validation=rank0_call(lambda: run_epoch(base, branch, real_loader, device), runtime),
            checkpoint_sha256=file_digest(checkpoint_path))
        def write_report():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
            print(json.dumps(report), flush=True)
        rank0_call(write_report, runtime)
        return 0
    optimizer = torch.optim.AdamW(branch.parameters(), lr=args.learning_rate)
    first, best = 0, math.inf
    if saved:
        optimizer.load_state_dict(saved['optimizer'])
        rng.set_state(saved['loader_rng'])
        first, best = saved['epoch'], saved['best_nll']
        if args.epochs <= first:
            raise ValueError('--epochs must exceed completed mixed epochs')
    train_module = _VelocityForward(branch)
    if runtime['distributed']:
        train_module = DistributedDataParallel(train_module,
            device_ids=[runtime['local_rank']] if device.type == 'cuda' else None, broadcast_buffers=False)
    rank0_call(lambda: args.output.mkdir(parents=True, exist_ok=True), runtime)
    for epoch in range(first, args.epochs):
        datasets['train'].epoch = epoch
        train_sampler.epoch = epoch
        train = run_mixed_epoch(base, branch, loaders['train'], device, args, optimizer,
                                train_module=train_module, runtime=runtime)
        val = run_mixed_epoch(base, branch, loaders['val'], device, args, runtime=runtime)
        real = rank0_call(lambda: run_epoch(base, branch, real_loader, device), runtime)
        if not train['supported_generated_points'] or not val['supported_generated_points']:
            raise ValueError(f'No generated supervision support: train={train["supported_generated_points"]}, '
                             f'val={val["supported_generated_points"]}; inspect pool/radius/GT coverage')
        if val['generated_supervision_coverage'] < args.min_generated_coverage:
            raise ValueError(f'Generated validation coverage={val["generated_supervision_coverage"]:.4f} '
                             f'< minimum={args.min_generated_coverage}; inspect radius/pool before continuing')
        score = val['mixed_frame_nll']
        if score is None or not math.isfinite(score):
            raise ValueError('No finite mixed validation score')
        improved = score < best
        best = min(best, score)
        payload = dict(format='conditional_velocity_v1', velocity_config=asdict(config),
            velocity_state_dict=branch.state_dict(), xyz_checkpoint_sha256=xyz_sha,
            cache_index_sha256=signature, epoch=epoch + 1, best_nll=best,
            optimizer=optimizer.state_dict(), loader_rng=rng.get_state(), arguments=vars(args),
            normalization=norm, alignment_status=xyz_payload.get('alignment_status', 'unknown'),
            partial=bool(init_partial or xyz_payload.get('partial') or references['train'].index.get('partial')
                         or len(datasets['train'].records) < len(references['train'])),
            train=train, validation=real, mixed_validation=val, mixed_training=identity,
            selection_metric='mixed_validation.mixed_frame_nll',
            init_checkpoint_sha256=file_digest(args.init_checkpoint) if args.init_checkpoint else
                (saved.get('init_checkpoint_sha256') if saved else None))
        event = dict(epoch=epoch + 1, train=train, validation=real, mixed_validation=val,
                     improved=improved, best_mixed_nll=best)
        def save_epoch():
            atomic_save(payload, args.output / 'last.pt')
            if improved:
                atomic_save(payload, args.output / 'best.pt')
            with (args.output / 'metrics.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, allow_nan=False) + '\n')
            print(json.dumps(event), flush=True)
        rank0_call(save_epoch, runtime)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
