"""Train Stage 1 conditional SMPL-to-RD binary detection network."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from tqdm import tqdm

from .evaluate_rd_detector import PROTOCOL, evaluate_rd_detector, rd_clip_dataset
from .evaluate_v5 import cohort_indices, to_device
from .rd_detector import RadarRDDetector, RadarRDDetectorConfig
from .rd_init import collate_rd_clips
from .sampling import FullEpochBatchSampler
from .train import (
    _atomic_torch_save,
    _init_distributed,
    _restore_rng,
    _rng_snapshot,
    _write_json_line,
    cache_manifest,
    load_checkpoint_file,
    resolve_device,
    seed_everything,
)
from .vqvae2_lr import CodecLRScheduler, LR_DEFAULTS, validate_lr_settings


RUN_DEFAULTS = dict(
    seed=1234,
    stride=1,
    preload=True,
    memory_sequences=16,
    num_workers=0,
    batch_size=8,
    lr=3e-4,
    validation_clips=128,
    validation_seed=20261116,
) | (LR_DEFAULTS | {'min_lr': 1e-5})


def _arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True,
                        help='V5-compatible SMPL/geometry/visibility training cache')
    parser.add_argument('--rd-cache', type=Path, required=True,
                        help='Prepared sparse SMPL/GT RD cache directory')
    parser.add_argument('--output', type=Path, required=True)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument('--epochs', type=int)
    duration.add_argument('--steps', type=int, help='Total batches consumed, including before resume')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--dist-backend', choices=('auto', 'nccl', 'gloo'), default='auto')
    parser.add_argument('--dist-timeout-minutes', type=int, default=360)
    parser.add_argument('--local-rank', '--local_rank', type=int)
    parser.add_argument('--preload-data', dest='preload', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--allow-partial-rd', action='store_true',
                        help='Permit partial RD exports for smoke runs')
    parser.add_argument('--clip-stride', dest='stride', type=int)
    for setting in (
        'seed', 'memory_sequences', 'num_workers', 'batch_size', 'lr',
        'validation_clips', 'validation_seed', 'warmup_steps', 'min_lr',
        'lr_plateau_patience', 'lr_plateau_factor', 'lr_plateau_threshold',
    ):
        parser.add_argument('--' + setting.replace('_', '-'), type=type(RUN_DEFAULTS[setting]))
    parser.add_argument('--lr-schedule', choices=('constant', 'cosine'))
    parser.add_argument('--lr-plateau', action=argparse.BooleanOptionalAction, default=None)

    for name in (
        'clip_frames', 'context_frames', 'cond_width', 'cond_heads',
        'base_channels', 'norm_groups', 'bottleneck_heads', 'doppler_row_attn_heads',
    ):
        parser.add_argument('--' + name.replace('_', '-'), type=int)
    parser.add_argument('--channel-mults', type=int, nargs=4)
    parser.add_argument('--doppler-circular', action=argparse.BooleanOptionalAction, default=None,
                        help='Wrap Doppler convolutions circularly and use periodic cos/sin Doppler coordinates')
    parser.add_argument('--doppler-row-attn', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable 64x64 and 32x32 row-wise 1D circular Doppler self-attention')
    for name in (
        'prior_prob', 'focal_gamma', 'dice_weight', 'count_weight', 'min_pos_norm',
        'bce_norm_constant', 'fast_row_count_weight', 'fast_row_speed_mps', 'fast_row_norm',
        'nominal_radar_z_m',
    ):
        parser.add_argument('--' + name.replace('_', '-'), type=float)

    parser.add_argument('--eval-every', type=int, default=1000)
    parser.add_argument('--full-eval-every', type=int, default=5000,
                        help='Steps between full validation passes used to select best_full checkpoints')
    parser.add_argument('--save-every', type=int, default=1000)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--full-eval-epochs', type=float, default=0.,
                        help='Run the full validation every N epochs instead of every --full-eval-every steps')
    parser.add_argument('--stop-after-plateau', type=int, default=0,
                        help='Stop after this many consecutive full validations without improvement (0 disables)')
    parser.add_argument('--plateau-metric', choices=('loss', 'ap', 'f1'), default='f1',
                        help='Full-validation metric that defines improvement for --stop-after-plateau')
    parser.add_argument('--plateau-min-delta', type=float, default=0.,
                        help='Minimum full-validation improvement that counts as progress')
    args = parser.parse_args(argv)
    if (min(args.epochs or args.steps or 0, args.eval_every, args.full_eval_every, args.save_every,
            args.log_every, args.dist_timeout_minutes) < 1
            or args.epochs == 0 or args.steps == 0):
        parser.error('Training duration, intervals, and distributed timeout must be positive')
    if args.stop_after_plateau < 0 or args.full_eval_epochs < 0:
        parser.error('--stop-after-plateau and --full-eval-epochs must not be negative')
    if args.plateau_min_delta < 0:
        parser.error('--plateau-min-delta must not be negative')
    return args


def _configuration(
    args: argparse.Namespace,
    index: dict,
    previous: dict | None,
    *,
    rd_index: dict | None = None,
) -> tuple[RadarRDDetectorConfig, dict]:
    overrides = {
        name: value
        for name in RadarRDDetectorConfig.__dataclass_fields__
        if (value := getattr(args, name, None)) is not None
    }
    if previous:
        base = asdict(RadarRDDetectorConfig.from_checkpoint(previous['identity']['model']))
        options = RUN_DEFAULTS | previous['identity']['data']
    else:
        base = dict(feature_dim=index['feature_dim'], window=index['window'])
        if rd_index is not None and 'rd_feature_names' in rd_index:
            base['in_rd_channels'] = len(rd_index['rd_feature_names'])
        options = RUN_DEFAULTS
    config = RadarRDDetectorConfig(**(base | overrides))
    settings = options | {
        name: value for name in RUN_DEFAULTS if (value := getattr(args, name, None)) is not None
    }
    if (min(settings['stride'], settings['memory_sequences'], settings['batch_size'],
            settings['validation_clips']) < 1
            or settings['num_workers'] < 0
            or not isfinite(settings['lr']) or settings['lr'] <= 0):
        raise ValueError('Invalid loader, validation, or optimizer settings')
    validate_lr_settings(settings)
    return config, settings


def _check_output(output: Path, resume: Path | None, rank: int) -> None:
    conflict = False
    if rank == 0 and output.exists() and any(output.iterdir()):
        conflict = resume is None or resume.resolve() != (output / 'last.pt').resolve()
    if dist.is_initialized():
        values = [conflict]
        dist.broadcast_object_list(values, src=0)
        conflict = values[0]
    if conflict:
        raise ValueError('Choose a new output directory or resume its last.pt')
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)


def train(args: argparse.Namespace, distributed: dict | None) -> int:
    rank = distributed['rank'] if distributed else 0
    world = distributed['world_size'] if distributed else 1
    device = distributed['device'] if distributed else resolve_device(args.device)

    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if (not args.allow_partial_rd and index.get('partial')) or not index.get('geometry') or not index.get('physics'):
        raise ValueError('A V5-compatible geometry/visibility training cache is required')
    if set(index['splits']['train']) & set(index['splits']['val']):
        raise ValueError('Train and validation splits must be disjoint')

    previous = load_checkpoint_file(args.resume) if args.resume else None
    if previous and previous.get('protocol') != PROTOCOL:
        raise ValueError(f'Resume requires a {PROTOCOL} checkpoint')
    rd_index = json.loads((args.rd_cache / 'index.json').read_text(encoding='utf-8'))
    config, data = _configuration(args, index, previous, rd_index=rd_index)
    if config.in_rd_channels != len(rd_index.get('rd_feature_names', ())):
        raise ValueError(
            f'Detector in_rd_channels ({config.in_rd_channels}) does not match RD cache '
            f'channels ({len(rd_index.get("rd_feature_names", ()))})'
        )

    if (not data['preload']
            and len(index['splits']['train']) > data['memory_sequences']
            and (args.epochs is not None or args.steps > 100)
            and (data['num_workers'] < 4 or data['memory_sequences'] <= 8)):
        raise ValueError(
            'Long globally shuffled training requires --preload-data '
            'or at least 4 workers with a larger --memory-sequences LRU'
        )

    dataset = rd_clip_dataset(
        args.cache,
        args.rd_cache,
        'train',
        config,
        seed=data['seed'],
        stride=data['stride'],
        preload=data['preload'],
        memory_sequences=data['memory_sequences'],
        allow_partial=args.allow_partial_rd,
    )
    val_dataset, val_indices = None, None
    val_identities = None
    if rank == 0:
        val_dataset = rd_clip_dataset(
            args.cache,
            args.rd_cache,
            'val',
            config,
            seed=data['seed'],
            stride=config.clip_frames,
            preload=data['preload'],
            memory_sequences=data['memory_sequences'],
            allow_partial=args.allow_partial_rd,
        )
        val_indices = cohort_indices(val_dataset, min(data['validation_clips'], len(val_dataset)), data['validation_seed'])
        val_identities = val_dataset.identities
    if distributed:
        shared = [(val_indices, val_identities) if rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        val_indices, val_identities = shared[0]
    if not val_indices:
        raise ValueError('No validation clips available')

    cache_fp = cache_manifest(args.cache, index)['fingerprint']
    identity = dict(
        model=asdict(config),
        data=data,
        world_size=world,
        cache_fingerprint=cache_fp,
        rd_signature=dataset.rd_index['preparation_signature'],
        train_rd=dataset.identities,
        val_rd=val_identities,
        validation_indices=val_indices,
    )
    if previous:
        if previous['identity'] != identity:
            raise ValueError('Resume requires identical detector config, caches, data settings, and world size')
        if data['lr_plateau'] and previous.get('lr_validation_interval') != args.eval_every:
            raise ValueError('Plateau resume requires the original --eval-every interval')

    _check_output(args.output, args.resume, rank)

    sampler = FullEpochBatchSampler(
        len(dataset), data['batch_size'], data['seed'],
        rank=rank, world_size=world, distributed=bool(distributed),
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_rd_clips,
        num_workers=data['num_workers'],
        persistent_workers=data['num_workers'] > 0,
        generator=torch.Generator().manual_seed(data['seed'] + rank),
    )

    seed_everything(data['seed'] + rank)
    model = RadarRDDetector(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=data['lr'], weight_decay=1e-4)
    target = args.steps if args.steps is not None else args.epochs * sampler.batches_per_epoch
    lr_scheduler = CodecLRScheduler(data, target)
    full_eval_every = args.full_eval_every
    if args.full_eval_epochs > 0:
        full_eval_every = max(1, round(args.full_eval_epochs * sampler.batches_per_epoch))

    step, optimizer_steps = 0, 0
    best_loss, best_ap, best_f1 = None, None, None
    full_validation_best = {}
    selected_threshold = 0.30
    if previous:
        model.load_state_dict(previous['model_state_dict'])
        optimizer.load_state_dict(previous['optimizer_state_dict'])
        sampler.load_state_dict(previous['sampler'])
        step = previous['step']
        optimizer_steps = previous['optimizer_steps']
        best_loss = previous.get('best_loss')
        best_ap = previous.get('best_ap')
        best_f1 = previous.get('best_f1')
        full_validation_best = previous.get('full_validation_best', {})
        selected_threshold = previous.get('selected_threshold', selected_threshold)
        _restore_rng(previous['rank_rng_states'][rank])
        lr_scheduler.load_state_dict(previous.get('lr_scheduler_state_dict'))
        del previous

    plateau_best = full_validation_best.get(args.plateau_metric)
    plateau_stale = 0
    stop_requested = False

    if target <= step:
        raise ValueError('Requested training duration must exceed resumed step')

    train_model = model
    if distributed:
        device_ids = [device.index] if device.type == 'cuda' else None
        train_model = DistributedDataParallel(model, device_ids=device_ids)
    lr_scheduler.apply(optimizer, optimizer_steps)

    if rank == 0:
        info = dict(
            protocol=PROTOCOL,
            identity=identity,
            training_clips=len(dataset),
            validation_clips=len(val_indices),
            full_validation_clips=len(val_dataset),
            full_eval_interval=full_eval_every,
            preloaded_bytes_per_rank=dataset.preloaded_bytes,
            lr_schedule_steps=target,
            lr_validation_interval=args.eval_every,
        )
        (args.output / 'config.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
        print(
            f'RD Detector | train clips {len(dataset)} | val clips {len(val_indices)} '
            f'| steps {step} -> {target} | preloaded {dataset.preloaded_bytes / (1024**2):.1f} MiB/rank',
            flush=True,
        )

    with tqdm(
        total=target, initial=step, desc='RD detector train', unit='step',
        dynamic_ncols=True, mininterval=1.0, disable=None if rank == 0 else True,
    ) as progress:
        while step < target and not stop_requested:
            for raw_batch in loader:
                model.train()
                batch = to_device(raw_batch, device)
                n_clips = int(len(raw_batch['sequence']))
                total_clips = torch.tensor(n_clips, device=device)
                if distributed:
                    dist.all_reduce(total_clips)
                total_clips_int = int(total_clips.item())

                lr_scheduler.apply(optimizer, optimizer_steps)
                optimizer.zero_grad(set_to_none=True)
                out = train_model(batch)
                losses = out['losses']
                (losses['loss'] * (n_clips * world / max(total_clips_int, 1))).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer_steps += 1
                sampler.advance()
                step += 1

                if step == 1 or step % args.log_every == 0 or step == target:
                    totals = torch.stack([v.detach() for v in losses.values()]) * n_clips
                    if distributed:
                        dist.reduce(totals, dst=0)
                    if rank == 0:
                        logged = dict(zip(losses.keys(), (totals / max(total_clips_int, 1)).tolist(), strict=True))
                        with (args.output / 'train.jsonl').open('a', encoding='utf-8') as stream:
                            _write_json_line(stream, dict(
                                step=step,
                                optimizer_steps=optimizer_steps,
                                epoch=sampler.epoch,
                                lr=optimizer.param_groups[0]['lr'],
                                **logged,
                            ))
                        progress.set_postfix(
                            loss=f'{logged["loss"]:.4f}',
                            bce=f'{logged["bce_norm"]:.4f}',
                            pred_n=f'{logged["pred_cells_mean"]:.1f}',
                            gt_n=f'{logged["gt_cells_mean"]:.1f}',
                            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                            refresh=False,
                        )
                progress.update(1)

                do_eval = step % args.eval_every == 0 or step == target
                do_full_eval = step >= full_eval_every and (
                    step % full_eval_every == 0 or step == target
                )
                do_save = do_eval or do_full_eval or step % args.save_every == 0
                save_names = ['last.pt']
                full_save_names = []
                full_report = None

                if do_eval and rank == 0:
                    progress.set_description_str('RD detector validate')
                    report = evaluate_rd_detector(
                        model, val_dataset, val_indices, device, data['batch_size'],
                    )
                    progress.set_description_str('RD detector train', refresh=False)
                    model.train()

                    val_loss = report['losses']['loss']
                    val_ap = report['ap']
                    val_f1 = report['at_selected_threshold']['exact']['f1']
                    selected_threshold = report['selected_threshold']
                    reduced = lr_scheduler.observe(val_loss, optimizer_steps)
                    report.update(
                        step=step,
                        optimizer_steps=optimizer_steps,
                        lr=optimizer.param_groups[0]['lr'],
                        lr_next=lr_scheduler.rate(optimizer_steps),
                        lr_plateau_scale=lr_scheduler.scale,
                        lr_reduced_on_plateau=reduced,
                    )
                    with (args.output / 'validation.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, report)

                    if val_loss is not None and (best_loss is None or val_loss < best_loss):
                        best_loss = val_loss
                        save_names.append('best_loss.pt')
                    if val_ap is not None and (best_ap is None or val_ap > best_ap):
                        best_ap = val_ap
                        save_names.append('best_ap.pt')
                    if val_f1 is not None and (best_f1 is None or val_f1 > best_f1):
                        best_f1 = val_f1
                        save_names.append('best_f1.pt')

                if do_full_eval and rank == 0:
                    progress.set_description_str('RD detector full validation')
                    # Keep any RNG use by the additional validation loader out of training.
                    with torch.random.fork_rng(devices=[]):
                        full_report = evaluate_rd_detector(
                            model, val_dataset, range(len(val_dataset)), device, data['batch_size'],
                        )
                    progress.set_description_str('RD detector train')
                    model.train()
                    full_report.update(step=step, optimizer_steps=optimizer_steps)
                    scores = dict(
                        loss=full_report['losses']['loss'],
                        ap=full_report['ap'],
                        f1=full_report['at_selected_threshold']['exact']['f1'],
                    )
                    for metric, score in scores.items():
                        best = full_validation_best.get(metric)
                        if score is not None and (
                            best is None or (score < best if metric == 'loss' else score > best)
                        ):
                            full_validation_best[metric] = score
                            full_save_names.append(f'best_full_{metric}.pt')
                    plateau_score = scores[args.plateau_metric]
                    if plateau_score is not None and (
                        plateau_best is None
                        or (plateau_score < plateau_best - args.plateau_min_delta if args.plateau_metric == 'loss'
                            else plateau_score > plateau_best + args.plateau_min_delta)
                    ):
                        plateau_best = plateau_score
                        plateau_stale = 0
                    else:
                        plateau_stale += 1
                    if args.stop_after_plateau and plateau_stale >= args.stop_after_plateau:
                        stop_requested = True

                if do_eval and distributed and data['lr_plateau']:
                    state = [lr_scheduler.state_dict() if rank == 0 else None]
                    dist.broadcast_object_list(state, src=0)
                    if rank != 0:
                        lr_scheduler.load_state_dict(state[0])

                if do_save:
                    rng_states = [_rng_snapshot()]
                    if distributed:
                        local_rng = rng_states[0]
                        rng_states = [None] * world if rank == 0 else None
                        dist.gather_object(local_rng, rng_states, dst=0)
                    if rank == 0:
                        payload = dict(
                            protocol=PROTOCOL,
                            identity=identity,
                            step=step,
                            optimizer_steps=optimizer_steps,
                            best_loss=best_loss,
                            best_ap=best_ap,
                            best_f1=best_f1,
                            full_validation_best=full_validation_best,
                            selected_threshold=selected_threshold,
                            model_state_dict=model.state_dict(),
                            optimizer_state_dict=optimizer.state_dict(),
                            sampler=sampler.state_dict(),
                            rank_rng_states=rng_states,
                            lr_scheduler_state_dict=lr_scheduler.state_dict(),
                            lr_validation_interval=args.eval_every,
                        )
                        if full_report is not None:
                            full_payload = payload | {'selected_threshold': full_report['selected_threshold']}
                            for ckpt_name in full_save_names:
                                _atomic_torch_save(full_payload, args.output / ckpt_name)
                            with (args.output / 'validation_full.jsonl').open('a', encoding='utf-8') as stream:
                                _write_json_line(stream, full_report)
                        for ckpt_name in reversed(save_names):
                            _atomic_torch_save(payload, args.output / ckpt_name)
                    if distributed:
                        dist.barrier()

                if step == target:
                    break
                if do_full_eval and args.stop_after_plateau:
                    if distributed:
                        flag = [stop_requested if rank == 0 else None]
                        dist.broadcast_object_list(flag, src=0)
                        stop_requested = bool(flag[0])
                    if stop_requested:
                        if rank == 0:
                            progress.write(
                                f'Plateau stop at step {step}: full-validation {args.plateau_metric} did not '
                                f'improve for {plateau_stale} consecutive large validations'
                            )
                        break
    return 0


def main(argv=None) -> int:
    args = _arguments(argv)
    try:
        return train(args, _init_distributed(args))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    raise SystemExit(main())
