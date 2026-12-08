"""Train a Stage A radar codec on V5 clips."""

import argparse
from dataclasses import asdict
import json
import math
import os
from math import isfinite
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from .count_tiers import format_budget_aug, parse_budget_aug
from .data_v5 import collate_clips
from .evaluate_v5 import cohort_indices, to_device
from .evaluate_vqvae2 import PROTOCOL, codec_dataset, evaluate_reconstruction
from .sampling import FullEpochBatchSampler
from .train import (_atomic_torch_save, _init_distributed, _restore_rng, _rng_snapshot,
                    _write_json_line, cache_manifest, load_checkpoint_file, resolve_device, seed_everything)
from .vqvae2 import LATENT_MODES, LIMB_REGION_LAYOUTS, RadarVQVAE2, RadarVQVAEConfig
from .vqvae2_lr import CodecLRScheduler, LEGACY_LR_DEFAULTS, LR_DEFAULTS, validate_lr_settings


RUN_DEFAULTS = dict(seed=1234, voxel_m=.1, stride=1, preload=True, memory_sequences=8,
                    num_workers=0, batch_size=2, lr=2e-4, validation_clips=128, validation_seed=20261116) | LR_DEFAULTS


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument('--epochs', type=int)
    duration.add_argument('--steps', type=int, help='total batches consumed, including before resume')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dist-backend', choices=('auto', 'nccl', 'gloo'), default='auto')
    parser.add_argument('--dist-timeout-minutes', type=int, default=360)
    parser.add_argument('--local-rank', '--local_rank', type=int)
    parser.add_argument('--preload-data', dest='preload', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--clip-stride', dest='stride', type=int)
    parser.add_argument('--resample-voxel-m', dest='voxel_m', type=float)
    parser.add_argument('--batch-size', type=int,
                        help='Per-rank batch size (new runs: 2 by default, 8 with regional queries)')
    for setting in ('seed', 'memory_sequences', 'num_workers', 'lr', 'validation_clips',
                    'validation_seed', 'warmup_steps', 'min_lr', 'lr_plateau_patience',
                    'lr_plateau_factor', 'lr_plateau_threshold'):
        parser.add_argument('--' + setting.replace('_', '-'), type=type(RUN_DEFAULTS[setting]))
    parser.add_argument('--lr-schedule', choices=('constant', 'cosine'),
                        help='New runs: cosine; resume keeps the saved policy')
    parser.add_argument('--lr-plateau', action=argparse.BooleanOptionalAction, default=None,
                        help='Also reduce LR on validation reconstruction plateaus (new runs: off)')
    parser.add_argument('--latent-mode', choices=LATENT_MODES,
                        help='New runs: vq; resume keeps the saved mode')
    parser.add_argument('--vector-dim', type=int,
                        help='Features per frame in continuous_vector mode (default: 1024)')
    for name in ('clip_frames', 'context_frames', 'width', 'heads', 'point_width', 'point_groups',
                 'neighbours', 'top_slots', 'bottom_slots', 'coarse_points', 'latent_dim', 'top_codes',
                 'bottom_codes', 'dead_code_steps'):
        parser.add_argument('--' + name.replace('_', '-'), type=int)
    parser.add_argument('--point-depths', type=int, nargs=3)
    parser.add_argument('--grid-sizes-m', type=float, nargs=3)
    parser.add_argument('--count-levels', type=int, nargs='+')
    parser.add_argument('--tier-boundaries', type=float, nargs='+')
    parser.add_argument('--bottom-stage', type=int, choices=(1, 2))
    parser.add_argument('--top-context', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--limb-region-queries', action=argparse.BooleanOptionalAction, default=None,
                        help='Use SMPL region queries (default: 8 whole limb bones, 1 head region, 23 free queries)')
    parser.add_argument('--limb-region-layout', choices=LIMB_REGION_LAYOUTS,
                        help='New runs: whole9_v2; resume preserves the saved layout')
    parser.add_argument('--coarse-weight', type=float,
                        help='Squared Chamfer weight for contributing coarse centers vs all valid GT points; new runs: 0.1, 0 disables')
    parser.add_argument('--doppler-weight', type=float,
                        help='Weight of the Doppler head NLL; a positive value enables XYZV training')
    parser.add_argument('--doppler-step-mps', type=float,
                        help='Doppler bin step in m/s (default: Radar 1 step, about 0.06053)')
    parser.add_argument('--budget-aug', type=str, default=None,
                        help="Training-only lower-budget variants 'from:to[:fraction],...', "
                             "e.g. '256:128:0.5,256:64:0.1,128:64:0.25,64:32:0.25'")
    for name in ('code_decay', 'commitment_weight', 'centroid_weight', 'density_weight', 'local_radius_m',
                 'density_bandwidth_m', 'limb_region_radius_m', 'limb_region_weight'):
        parser.add_argument('--' + name.replace('_', '-'), type=float)
    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--log-every', type=int, default=50,
                        help='Update the progress metrics and train.jsonl every N steps')
    parser.add_argument('--milestone-validation-every', type=int, default=0,
                        help='Run a large validation every N steps and archive its checkpoint (0 disables)')
    parser.add_argument('--milestone-validation-epochs', type=float, default=0.,
                        help='Run the large validation every N epochs instead of every N steps')
    parser.add_argument('--milestone-validation-fraction', type=float, default=1.,
                        help='Fraction of the validation split used by the large validation')
    parser.add_argument('--stop-after-plateau', type=int, default=0,
                        help='Stop after this many consecutive large validations without improvement (0 disables)')
    parser.add_argument('--plateau-metric', choices=('reconstruction', 'f1'), default='reconstruction',
                        help='Large-validation metric that defines improvement for --stop-after-plateau')
    parser.add_argument('--plateau-min-delta', type=float, default=0.,
                        help='Minimum large-validation improvement that counts as progress')
    args = parser.parse_args(argv)
    if min(args.epochs or args.steps or 0, args.eval_every, args.save_every, args.log_every,
           args.dist_timeout_minutes) < 1 or args.epochs == 0 or args.steps == 0:
        parser.error('training duration, intervals and distributed timeout must be positive')
    if (args.stop_after_plateau < 0 or args.milestone_validation_every < 0
            or args.milestone_validation_epochs < 0 or args.plateau_min_delta < 0
            or not 0 < args.milestone_validation_fraction <= 1):
        parser.error('plateau and milestone options must be non-negative with a fraction in (0, 1]')
    return args


def _milestone_score(report, metric):
    if metric == 'reconstruction':
        return report['losses']['reconstruction']
    return report['spatial']['reconstruction_vs_canonical']['sequence_macro'].get('f1_10cm', {}).get('mean')


def _configuration(args, index, previous):
    overrides = {name: value for name in RadarVQVAEConfig.__dataclass_fields__
                 if (value := getattr(args, name, None)) is not None}
    if previous:
        base = asdict(RadarVQVAEConfig.from_checkpoint(previous['identity']['model']))
        options = LEGACY_LR_DEFAULTS | previous['identity']['data']
    else:
        base = dict(feature_dim=index['feature_dim'], window=index['window'],
                    xyz_scale=index['normalization']['xyz_scale'])
        options = RUN_DEFAULTS
    config = RadarVQVAEConfig(**(base | overrides))
    if previous is None and config.limb_region_queries:
        options = options | {'batch_size': 8}
    settings = options | {name: value for name in RUN_DEFAULTS if (value := getattr(args, name)) is not None}
    spec = settings.get('budget_aug') if args.budget_aug is None else args.budget_aug
    settings['budget_aug'] = format_budget_aug(parse_budget_aug(spec, config.count_levels))
    if (min(settings['stride'], settings['memory_sequences'], settings['batch_size'],
            settings['validation_clips']) < 1 or settings['num_workers'] < 0
            or not isfinite(settings['lr']) or settings['lr'] <= 0):
        raise ValueError('invalid loader, validation or optimizer settings')
    validate_lr_settings(settings)
    return config, settings


def _check_output(output, resume, rank):
    conflict = False
    if rank == 0 and output.exists() and any(output.iterdir()):
        conflict = resume is None or resume.resolve() != (output / 'last.pt').resolve()
    if dist.is_initialized():
        values = [conflict]
        dist.broadcast_object_list(values, src=0)
        conflict = values[0]
    if conflict:
        raise ValueError('choose a new output directory, or resume its last.pt')
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)


def train(args, distributed):
    rank = distributed['rank'] if distributed else 0
    world = distributed['world_size'] if distributed else 1
    device = distributed['device'] if distributed else resolve_device(args.device)
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if (index.get('partial') or not index.get('geometry') or not index.get('physics')
            or set(index['splits']['train']) & set(index['splits']['val'])):
        raise ValueError('a complete V5-compatible geometry/visibility cache with disjoint train/val is required')
    previous = load_checkpoint_file(args.resume) if args.resume else None
    if previous and previous.get('protocol') != PROTOCOL:
        raise ValueError('resume requires a stage A radar VQ-VAE 2 checkpoint')
    config, data = _configuration(args, index, previous)
    if (not data['preload'] and len(index['splits']['train']) > data['memory_sequences']
            and (args.epochs is not None or args.steps > 100)
            and (data['num_workers'] < 4 or data['memory_sequences'] <= 8)):
        raise ValueError('long globally shuffled training requires preload or at least 4 workers and a larger LRU')
    identity = dict(model=asdict(config), data=data, world_size=world,
                    cache_fingerprint=cache_manifest(args.cache, index)['fingerprint'])
    if previous:
        saved_identity = previous['identity']
        # Resolve old regional checkpoints to their original split-bone layout.
        saved_model = asdict(RadarVQVAEConfig.from_checkpoint(saved_identity['model']))
        saved_data = LEGACY_LR_DEFAULTS | saved_identity['data']
        saved_data['budget_aug'] = format_budget_aug(parse_budget_aug(
            saved_data.get('budget_aug'), saved_model['count_levels']))
        if (saved_identity | {'model': saved_model, 'data': saved_data}) != identity:
            raise ValueError('resume requires the same codec, cache, data settings and world size')
        if data['lr_plateau'] and previous.get('lr_validation_interval') != args.eval_every:
            raise ValueError('plateau resume requires the original validation interval')
    _check_output(args.output, args.resume, rank)
    dataset_options = {key: data[key] for key in ('seed', 'voxel_m', 'preload', 'memory_sequences')}
    dataset = codec_dataset(args.cache, 'train', config, stride=data['stride'],
                            budget_aug=data.get('budget_aug'), **dataset_options)
    sampler = FullEpochBatchSampler(len(dataset), data['batch_size'], data['seed'], rank=rank,
                                    world_size=world, distributed=bool(distributed))
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_clips,
        num_workers=data['num_workers'], persistent_workers=data['num_workers'] > 0,
        generator=torch.Generator().manual_seed(data['seed'] + rank))

    seed_everything(data['seed'] + rank)
    codec = RadarVQVAE2(config).to(device)
    optimizer = torch.optim.AdamW(codec.parameters(), lr=data['lr'])
    target = args.steps if args.steps is not None else args.epochs * sampler.batches_per_epoch
    lr_scheduler = CodecLRScheduler(data, target)
    milestone_every = args.milestone_validation_every
    if args.milestone_validation_epochs > 0:
        milestone_every = max(1, round(args.milestone_validation_epochs * sampler.batches_per_epoch))
    step, optimizer_steps = 0, 0
    best_reconstruction, best_f1 = None, None
    if previous:
        codec.load_state_dict(previous['model_state_dict'])
        optimizer.load_state_dict(previous['optimizer_state_dict'])
        sampler.load_state_dict(previous['sampler'])
        step, optimizer_steps = previous['step'], previous['optimizer_steps']
        best_reconstruction, best_f1 = previous['best_reconstruction'], previous['best_f1']
        _restore_rng(previous['rank_rng_states'][rank])
        lr_scheduler.load_state_dict(previous.get('lr_scheduler_state_dict'))
        del previous
    train_model = codec
    if distributed:
        device_ids = [device.index] if device.type == 'cuda' else None
        train_model = DistributedDataParallel(codec, device_ids=device_ids)
    if target <= step:
        raise ValueError('the requested total duration must exceed the checkpoint step')
    lr_scheduler.apply(optimizer, optimizer_steps)

    validation, indices = None, None
    milestone_indices = None
    if rank == 0:
        validation = codec_dataset(args.cache, 'val', config, stride=config.clip_frames,
                                   budget_aug=None, **dataset_options)
        indices = cohort_indices(validation, data['validation_clips'], data['validation_seed'])
        if milestone_every:
            fraction = args.milestone_validation_fraction
            limit = 0 if fraction == 1 else math.ceil(len(validation) * fraction)
            milestone_indices = cohort_indices(validation, limit, data['validation_seed'])
            if not milestone_indices:
                raise ValueError('no clips available for the large validation')
    if distributed:
        count = [len(indices) if rank == 0 else None]
        dist.broadcast_object_list(count, src=0)
    else:
        count = [len(indices)]
    if not count[0]:
        raise ValueError('no continuous validation clips')
    label = {
        'vq': 'VQ-VAE 2',
        'continuous_tokens': 'Continuous tokens',
        'continuous_vector': f'Continuous vector {config.vector_dim}',
    }[config.latent_mode]
    if config.doppler_weight:
        label += ' XYZV'
    if rank == 0:
        budget_counts = dataset.budget_distribution()
        variant_clips = sum(budget != default for budget, default in
                            zip(dataset.sample_budgets, dataset.default_budgets, strict=True))
        info = dict(protocol=PROTOCOL, identity=identity, validation_indices=indices,
                    training_clips=len(dataset), preloaded_bytes_per_rank=dataset.preloaded_bytes,
                    training_budget_counts=budget_counts, training_budget_variant_clips=variant_clips,
                    training_budget_aug=data.get('budget_aug'),
                    lr_schedule_steps=target, lr_validation_interval=args.eval_every)
        (args.output / 'config.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(f'{label} | train clips {len(dataset)} | val clips {len(indices)} | steps {step} -> {target}'
              f' | budgets {budget_counts} | lower-budget variants {variant_clips}', flush=True)

    with tqdm(total=target, initial=step, desc=f'{label} train', unit='step',
              dynamic_ncols=True, mininterval=1., disable=None if rank == 0 else True) as progress:
        plateau_best, plateau_stale, stop_requested = None, 0, False
        while step < target and not stop_requested:
            for raw_batch in loader:
                batch = to_device(raw_batch, device)
                present = int(raw_batch['mask'].any(-1).sum())
                total_present = torch.tensor(present, device=device)
                if distributed:
                    dist.all_reduce(total_present)
                total_present = int(total_present.item())
                losses = None
                if total_present:
                    lr_scheduler.apply(optimizer, optimizer_steps)
                    optimizer.zero_grad(set_to_none=True)
                    output = train_model(batch)
                    losses = output['losses']
                    # DDP averages gradients across ranks. Weight each active frame equally.
                    (losses['loss'] * (present * world / total_present)).backward()
                    torch.nn.utils.clip_grad_norm_(codec.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    codec.update_codebooks(output)
                    optimizer_steps += 1
                sampler.advance()
                step += 1
                if step == 1 or step % args.log_every == 0 or step == target:
                    logged = {}
                    if losses is not None:
                        totals = torch.stack([value.detach() for value in losses.values()]) * present
                        if distributed:
                            dist.reduce(totals, dst=0)
                        if rank == 0:
                            logged = dict(zip(losses, (totals / total_present).tolist(), strict=True))
                    if rank == 0:
                        with (args.output / 'train.jsonl').open('a', encoding='utf-8') as stream:
                            _write_json_line(stream, dict(step=step, optimizer_steps=optimizer_steps,
                                epoch=sampler.epoch, nonempty_frames=total_present,
                                lr=optimizer.param_groups[0]['lr'], **logged))
                        reconstruction = logged.get('reconstruction')
                        coarse = logged.get('coarse_chamfer')
                        postfix = dict(recon=f'{reconstruction:.4f}' if reconstruction is not None else '-',
                                       coarse=f'{coarse:.4f}' if coarse is not None else '-',
                                       lr=f"{optimizer.param_groups[0]['lr']:.2e}")
                        if 'doppler_nll' in logged:
                            postfix['Doppler'] = f"{logged['doppler_nll']:.3f}"
                        progress.set_postfix(postfix, refresh=False)
                progress.update(1)
                evaluate = step % args.eval_every == 0 or step == target
                milestone = bool(milestone_every) and (step == target or step % milestone_every == 0)
                save = evaluate or milestone or step % args.save_every == 0
                names = ['last.pt']
                if evaluate and rank == 0:
                    progress.set_description_str(f'{label} validate')
                    report = evaluate_reconstruction(codec, validation, indices, device, data['batch_size'])
                    progress.set_description_str(f'{label} train', refresh=False)
                    codec.train()
                    report.update(step=step, split='val', cohort_indices=indices, cohort_seed=data['validation_seed'])
                    reduced = lr_scheduler.observe(report['losses']['reconstruction'], optimizer_steps)
                    report.update(lr=optimizer.param_groups[0]['lr'], lr_next=lr_scheduler.rate(optimizer_steps),
                                  lr_plateau_scale=lr_scheduler.scale, lr_reduced_on_plateau=reduced)
                    if reduced:
                        progress.write(f'Validation plateau: next LR {report["lr_next"]:.3e}')
                    with (args.output / 'validation.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, report)
                    reconstruction = report['losses']['reconstruction']
                    spatial = report['spatial']['reconstruction_vs_canonical']['sequence_macro']
                    f1 = spatial.get('f1_10cm', {}).get('mean')
                    if reconstruction is not None and (best_reconstruction is None or reconstruction < best_reconstruction):
                        best_reconstruction = reconstruction
                        names.append('best_reconstruction.pt')
                    if f1 is not None and (best_f1 is None or f1 > best_f1):
                        best_f1 = f1
                        names.append('best_f1.pt')
                if evaluate and distributed and data['lr_plateau']:
                    state = [lr_scheduler.state_dict() if rank == 0 else None]
                    dist.broadcast_object_list(state, src=0)
                    if rank != 0:
                        lr_scheduler.load_state_dict(state[0])
                if save:
                    states = [_rng_snapshot()]
                    if distributed:
                        state = states[0]
                        states = [None] * world if rank == 0 else None
                        dist.gather_object(state, states, dst=0)
                    if rank == 0:
                        payload = dict(protocol=PROTOCOL, identity=identity, step=step, optimizer_steps=optimizer_steps,
                            best_reconstruction=best_reconstruction, best_f1=best_f1,
                            model_state_dict=codec.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                            sampler=sampler.state_dict(), rank_rng_states=states)
                        payload.update(lr_scheduler_state_dict=lr_scheduler.state_dict(),
                                       lr_validation_interval=args.eval_every)
                        for name in reversed(names):
                            _atomic_torch_save(payload, args.output / name)
                    if distributed:
                        dist.barrier()
                if milestone and rank == 0:
                    archive = args.output / 'validation_milestones' / f'{step:06d}.pt'
                    archive.parent.mkdir(exist_ok=True)
                    if not archive.exists():
                        os.link(args.output / 'last.pt', archive)
                    progress.set_description_str(f'{label} large validation')
                    with torch.random.fork_rng(devices=[]):
                        report = evaluate_reconstruction(codec, validation, milestone_indices, device,
                                                         data['batch_size'])
                    progress.set_description_str(f'{label} train', refresh=False)
                    codec.train()
                    report.update(step=step, split='val', cohort_indices=milestone_indices,
                                  cohort_seed=data['validation_seed'],
                                  fraction=args.milestone_validation_fraction, checkpoint=str(archive))
                    with (args.output / 'validation_milestones.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, report)
                    score = _milestone_score(report, args.plateau_metric)
                    if score is not None and (
                        plateau_best is None
                        or (score < plateau_best - args.plateau_min_delta
                            if args.plateau_metric == 'reconstruction'
                            else score > plateau_best + args.plateau_min_delta)
                    ):
                        plateau_best, plateau_stale = score, 0
                    else:
                        plateau_stale += 1
                if step == target:
                    break
                if milestone and args.stop_after_plateau:
                    if rank == 0:
                        stop_requested = plateau_stale >= args.stop_after_plateau
                        if stop_requested:
                            progress.write(
                                f'Plateau stop at step {step}: large-validation {args.plateau_metric} did not '
                                f'improve for {plateau_stale} consecutive large validations'
                            )
                    if distributed:
                        flag = [stop_requested if rank == 0 else None]
                        dist.broadcast_object_list(flag, src=0)
                        stop_requested = bool(flag[0])
                    if stop_requested:
                        break
    return 0


def main(argv=None):
    args = _arguments(argv)
    try:
        return train(args, _init_distributed(args))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    raise SystemExit(main())
