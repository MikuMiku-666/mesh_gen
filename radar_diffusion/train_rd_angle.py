"""Train RD angle heads on exact, unresampled measured RD matches."""

import argparse
from dataclasses import asdict
import json
from math import isfinite
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .evaluate_rd_angle import PROTOCOL, check_sources, detect, evaluate, load_detector
from .evaluate_v5 import cohort_indices, to_device
from .physics_condition import digest
from .prepare import _json_write, _outside_source
from .rd_angle_data import RDAngleClips, collate_angles
from .rd_angle_model import RadarRDAngleModel, RDAngleConfig
from .rd_init import RD_TOTAL_CELLS
from .sampling import FullEpochBatchSampler
from .train import (_atomic_torch_save, _restore_rng, _rng_snapshot, _write_json_line,
                    cache_manifest, load_checkpoint_file, resolve_device, seed_everything)
from .vqvae2_lr import CodecLRScheduler, LR_DEFAULTS


def _arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'rd-cache', 'detector', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--steps', required=True, type=int)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', default='auto')
    p.add_argument('--mode', choices=('deterministic', 'body', 'two_level', 'logits'), default='two_level')
    p.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--allow-partial-rd', action='store_true')
    p.add_argument('--lr-schedule', choices=('cosine', 'constant'), default='cosine')
    defaults = dict(batch_size=8, width=128, heads=4, seed=1234, validation_seed=20261116,
                    validation_clips=128, eval_every=1000, save_every=1000, log_every=50,
                    kl_warmup_steps=5000, warmup_steps=1000, lr=3e-4, min_lr=2e-5,
                    beta=.02, free_bits=.15, threshold=.25, local_degrees=4.)
    for name, default in defaults.items():
        p.add_argument('--' + name.replace('_', '-'), type=type(default), default=default)
    a = p.parse_args(argv)
    if (min(a.steps, a.batch_size, a.validation_clips, a.eval_every, a.save_every, a.log_every) < 1
            or min(a.kl_warmup_steps, a.warmup_steps) < 0 or not 0 < a.threshold < 1
            or not all(isfinite(v) for v in (a.lr, a.min_lr, a.beta, a.free_bits))
            or not 0 <= a.min_lr <= a.lr or a.lr <= 0 or min(a.beta, a.free_bits) < 0):
        p.error('Invalid duration, loss, learning rate, or detector threshold')
    if not a.preload_data and a.steps > 100:
        p.error('Long shuffled runs require --preload-data')
    return a


def main(argv=None):
    args = _arguments(argv)
    for source in (args.cache, args.rd_cache, args.detector):
        _outside_source(source, args.output)
    if args.output.exists() and any(args.output.iterdir()) and (
            args.resume is None or args.resume.resolve() != (args.output / 'last.pt').resolve()):
        raise ValueError('Choose a new output directory or resume its last.pt')
    device = resolve_device(args.device)
    seed_everything(args.seed)
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if set(index['splits']['train']) & set(index['splits']['val']):
        raise ValueError('Train and validation splits must be disjoint')
    detector, rd_config, rd_identity = load_detector(args.detector, device)
    cache_id = cache_manifest(args.cache, index)['fingerprint']
    if cache_id != rd_identity['cache_fingerprint']:
        raise ValueError('Training cache differs from the frozen detector checkpoint')
    print('Loading aligned SMPL, visibility, RD and raw XYZV data', flush=True)
    options = dict(seed=args.seed, preload=args.preload_data, allow_partial=args.allow_partial_rd)
    dataset = RDAngleClips(args.cache, args.rd_cache, 'train', rd_config, stride=1, **options)
    val = RDAngleClips(args.cache, args.rd_cache, 'val', rd_config, stride=rd_config.clip_frames, **options)
    check_sources(dataset, rd_identity, 'train')
    check_sources(val, rd_identity, 'val')
    indices = cohort_indices(val, args.validation_clips, args.validation_seed)
    rd_width = rd_config.base_channels * rd_config.channel_mults[0]
    config = RDAngleConfig(rd_config.feature_dim, rd_width, index['normalization']['xyz_scale'],
                           width=args.width, heads=args.heads, local_degrees=args.local_degrees, mode=args.mode)
    model = RadarRDAngleModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sampler = FullEpochBatchSampler(len(dataset), args.batch_size, args.seed)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_angles,
                        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(Subset(val, indices), batch_size=args.batch_size, collate_fn=collate_angles,
                            generator=torch.Generator().manual_seed(args.validation_seed))
    lr_data = LR_DEFAULTS | dict(lr=args.lr, min_lr=args.min_lr, lr_schedule=args.lr_schedule,
                                 warmup_steps=args.warmup_steps)
    identity = dict(model=asdict(config), cache=cache_id, detector=digest(args.detector), train_rd=dataset.identities,
                    val_rd=val.identities, batch_size=args.batch_size, seed=args.seed, validation_ids=indices,
                    validation_seed=args.validation_seed, threshold=args.threshold, lr=lr_data,
                    beta=args.beta, free_bits=args.free_bits, kl_warmup_steps=args.kl_warmup_steps)
    step = 0
    schedule_steps = args.steps
    best = None
    if args.resume:
        saved = load_checkpoint_file(args.resume)
        if saved.get('protocol') != PROTOCOL or saved['identity'] != identity:
            raise ValueError('Resume requires identical model, data, detector and loss settings')
        step, schedule_steps, best = saved['step'], saved['schedule_steps'], saved.get('best')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        _restore_rng(saved['rng'])
        del saved
    if step >= args.steps:
        raise ValueError('Training target must exceed checkpoint step')
    scheduler = CodecLRScheduler(lr_data, schedule_steps)
    args.output.mkdir(parents=True, exist_ok=True)
    _json_write(args.output / 'config.json', dict(protocol=PROTOCOL, identity=identity, schedule_steps=schedule_steps,
                                                train_clips=len(dataset), validation_clips=len(indices)))
    print(f'RD angle {args.mode} | {len(dataset)} train clips | {len(indices)} val clips | {step} -> {args.steps}', flush=True)
    with tqdm(total=args.steps, initial=step, desc='RD angle train', unit='step', dynamic_ncols=True) as progress:
        while step < args.steps:
            for raw in loader:
                batch = to_device(raw, device)
                rd = detect(detector, batch, args.threshold)
                beta = 0. if args.mode == 'logits' else args.beta * min(1., (step + 1) / max(1, args.kl_warmup_steps))
                lr = scheduler.apply(optimizer, step)
                optimizer.zero_grad(set_to_none=True)
                out = model(batch, rd, batch['gt_ids'], target_xyz=batch['gt_xyzv'][..., :3],
                            target_mask=batch['gt_ids'] < RD_TOTAL_CELLS, beta=beta, free_bits=args.free_bits)
                losses = out['losses']
                if not bool(torch.isfinite(losses['loss'])):
                    raise RuntimeError(f'Nonfinite RD angle loss at step {step + 1}')
                losses['loss'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                sampler.advance()
                step += 1
                progress.update()
                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    stats = {name: float(value.detach()) for name, value in losses.items()}
                    if args.mode == 'logits':
                        progress.set_postfix(azimuth_ce=f'{stats["azimuth_ce"]:.4f}',
                                             elevation_ce=f'{stats["elevation_ce"]:.4f}')
                    else:
                        progress.set_postfix(xyz_mse=f'{stats["xyz_mse"]:.4f}', beta=f'{beta:.4f}')
                    with (args.output / 'train.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(step=step, lr=lr, beta=beta, **stats))
                do_eval = step % args.eval_every == 0 or step == args.steps
                improved = False
                if do_eval:
                    report = evaluate(model, detector, val_loader, device, identity['threshold'], args.validation_seed,
                                      end_to_end=True)
                    model.train()
                    with (args.output / 'validation.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(step=step, **report))
                    median = report['oracle']['median_m']
                    if median is not None and (best is None or median < best):
                        best, improved = median, True
                if do_eval or step % args.save_every == 0:
                    state = dict(protocol=PROTOCOL, identity=identity, step=step, schedule_steps=schedule_steps,
                                 model=model.state_dict(), optimizer=optimizer.state_dict(), sampler=sampler.state_dict(),
                                 rng=_rng_snapshot(), best=best)
                    _atomic_torch_save(state, args.output / 'last.pt')
                    if improved:
                        _atomic_torch_save(state, args.output / 'best_oracle.pt')
                if step >= args.steps:
                    break
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
