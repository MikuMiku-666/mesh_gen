"""Independent, resumable V5 clip training. Does not resume V4 experiments."""
import argparse
import copy
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .count_tiers import TierPolicy
from .data_v5 import RadarClipDataset, collate_clips
from .evaluate_v5 import PROTOCOL, clip_kwargs, to_device, cohort_indices, evaluate_clips
from .model_v5 import ModelConfigV5, TemporalGeneratorV5
from .prefetch_v5 import AdaptivePrefetch
from .sampling import FullEpochBatchSampler
from .train import (_init_distributed, _DDPTrainingModule, _atomic_torch_save,
                    _rng_snapshot, _restore_rng, cache_manifest, create_model,
                    load_checkpoint_file, load_model_checkpoint, make_generator,
                    resolve_device, seed_everything)


def loss_kwargs(batch):
    return dict(**clip_kwargs(batch), tier=batch['tier'], tier_valid=batch['tier_valid'])


@torch.no_grad()
def validation_losses(model, loader, device, seed):
    generator = make_generator(device, seed)
    totals, examples = {}, 0
    model.eval()
    for batch in loader:
        batch = to_device(batch, device)
        n = len(batch['features'])
        losses = model.loss(batch['features'], batch['points'], batch['mask'], batch['counts'],
                            generator=generator, **loss_kwargs(batch))
        for key, value in losses.items():
            totals[key] = totals.get(key, 0.) + float(value)*n
        examples += n
    if not examples:
        raise ValueError('no validation clips')
    return {k: v/examples for k, v in totals.items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True)
    p.add_argument('--output', required=True)
    duration = p.add_mutually_exclusive_group(required=True)
    duration.add_argument('--epochs', type=int)
    duration.add_argument('--steps', type=int)
    p.add_argument('--resume')
    p.add_argument('--resume-source-cuda-index', type=int,
                   help='restore the saved global RNG for this source GPU on the current device')
    p.add_argument('--init-v4', help='warm start spatial weights only; independent optimizer and schedule')
    p.add_argument('--init-v5', help='warm start full V5 weights into a new run; independent optimizer, sampler and LR')
    p.add_argument('--init-v5-weights', choices=('ema', 'online'), default='ema',
                   help='warm start source weights; ema falls back to online when the checkpoint has none')
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=2, help='clips per device, each containing F physical frames')
    p.add_argument('--lr', type=float, default=2e-4)
    p.add_argument('--ema-decay', type=float, default=.999)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--mmap-data', action='store_true',
                   help='use temporary disk-backed arrays for training and validation instead of preload')
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--memory-sequences', type=int, default=8)
    p.add_argument('--prefetch-factor', type=int, default=2)
    p.add_argument('--adaptive-prefetch', action='store_true',
                   help='tune mmap prefetch during training; workers and prefetch factor become upper bounds')
    p.add_argument('--ram-reserve-gib', type=float, default=4.,
                   help='available host memory to preserve in adaptive prefetch mode')
    p.add_argument('--clip-stride', type=int, default=1)
    p.add_argument('--resample-voxel-m', type=float, default=.1)
    p.add_argument('--clip-frames', type=int)
    p.add_argument('--context-frames', type=int,
                   help='total shared SMPL context; new runs default to 30, 0 restores the original V5 branch')
    p.add_argument('--count-levels', type=int, nargs='+')
    p.add_argument('--tier-boundaries', type=float, nargs='+')
    p.add_argument('--temporal-attention', action=argparse.BooleanOptionalAction, default=None,
                   help='disable only for the matched spatial-only ablation')
    for key in ('width', 'heads', 'blocks', 'inducing', 'diffusion-steps'):
        p.add_argument('--'+key, type=int)
    p.add_argument('--noise-schedule', choices=('linear', 'cosine'))
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--validation-clips', type=int, default=128)
    p.add_argument('--generation-clips', type=int, default=8, help='0 disables generated-candidate selection')
    p.add_argument('--generation-steps', type=int, default=50)
    p.add_argument('--generation-repeats', type=int, default=2)
    p.add_argument('--validation-seed', type=int, default=20261116)
    p.add_argument('--dist-backend', default='auto', choices=('auto', 'nccl', 'gloo'))
    p.add_argument('--dist-timeout-minutes', type=int, default=360)
    p.add_argument('--local-rank', '--local_rank', dest='local_rank', type=int)
    args = p.parse_args(argv)
    with ExitStack() as resources:
        return train(args, resources)


def train(args, resources):
    if args.mmap_data:
        args.preload_data = False
    for key in ('batch_size', 'clip_stride', 'eval_every', 'save_every', 'log_every',
                'validation_clips', 'generation_steps', 'generation_repeats', 'memory_sequences', 'prefetch_factor'):
        if getattr(args, key) < 1:
            raise ValueError(f'{key} must be positive')
    if (args.steps is not None and args.steps < 1 or args.epochs is not None and args.epochs < 1
            or args.num_workers < 0 or args.generation_clips < 0
            or not np.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.ema_decay < 1):
        raise ValueError('invalid duration, worker count, learning rate or EMA decay')
    if sum(bool(value) for value in (args.resume, args.init_v4, args.init_v5)) > 1:
        raise ValueError('resume, init-v4 and init-v5 are mutually exclusive')
    if args.resume_source_cuda_index is not None and not args.resume:
        raise ValueError('--resume-source-cuda-index requires --resume')
    if args.adaptive_prefetch and (not args.mmap_data or args.num_workers < 1
                                  or not np.isfinite(args.ram_reserve_gib) or args.ram_reserve_gib <= 0):
        raise ValueError('adaptive prefetch requires --mmap-data, worker capacity and a positive RAM reserve')
    distributed = _init_distributed(args)
    if args.adaptive_prefetch and distributed:
        dist.destroy_process_group()
        raise ValueError('adaptive prefetch requires single-process V5 training')
    rank = distributed['rank'] if distributed else 0
    world = distributed['world_size'] if distributed else 1
    device = distributed['device'] if distributed else resolve_device(args.device)
    seed_everything(args.seed+rank)
    root = Path(args.cache)
    index = json.loads((root/'index.json').read_text(encoding='utf-8'))
    if index.get('partial') or not index.get('physics') or not index.get('geometry'):
        raise ValueError('V5 requires the complete V4 geometry/visibility training cache')
    if set(index['splits'].get('train', [])) & set(index['splits'].get('val', [])):
        raise ValueError('train/val sequences overlap')
    manifest = cache_manifest(root, index)
    overrides = {key: getattr(args, key) for key in (
        'clip_frames', 'context_frames', 'count_levels', 'tier_boundaries', 'temporal_attention',
        'width', 'heads', 'blocks', 'inducing', 'diffusion_steps', 'noise_schedule') if getattr(args, key) is not None}
    if 'count_levels' in overrides:
        overrides['count_levels'] = tuple(overrides['count_levels'])
        overrides['max_points'] = max(overrides['count_levels'])
    if 'tier_boundaries' in overrides:
        overrides['tier_boundaries'] = tuple(overrides['tier_boundaries'])
    saved = load_checkpoint_file(args.resume) if args.resume else None
    warm = load_checkpoint_file(args.init_v5) if args.init_v5 else None
    if saved:
        if saved.get('protocol') != PROTOCOL:
            raise ValueError('resume requires a V5 checkpoint with the same protocol')
        config = ModelConfigV5(**saved['model_config'])
        if any(getattr(config, k) != v for k, v in overrides.items()):
            raise ValueError('resume model configuration changed; use a new output root')
    elif warm:
        if warm.get('protocol') != PROTOCOL:
            raise ValueError('init-v5 requires a V5 checkpoint with the same protocol')
        config = ModelConfigV5(**warm['model_config'])
        if any(getattr(config, k) != v for k, v in overrides.items()):
            raise ValueError('init-v5 model configuration changed; drop the overrides or start a fresh run')
    else:
        overrides.setdefault('context_frames', 30)
        config = ModelConfigV5(feature_dim=index['feature_dim'], window=index['window'],
            surface_points=index['geometry']['surface_points'], xyz_scale=index['normalization']['xyz_scale'], **overrides)
    if args.generation_steps > config.diffusion_steps:
        raise ValueError('generation-steps exceeds diffusion-steps')
    policy = TierPolicy(config.count_levels, config.tier_boundaries)
    data_settings = dict(seed=args.seed, voxel_m=args.resample_voxel_m, stride=args.clip_stride)
    loader_settings = dict(preload=args.preload_data, mmap=args.mmap_data, num_workers=args.num_workers,
                           memory_sequences=args.memory_sequences, prefetch_factor=args.prefetch_factor)
    tuner = None
    if args.adaptive_prefetch:
        tuner = AdaptivePrefetch(args.num_workers, args.prefetch_factor, args.ram_reserve_gib,
                                 saved.get('loader_settings', {}) if saved else {})
        loader_settings.update(tuner.settings, adaptive_prefetch=dict(
            max_workers=args.num_workers, max_prefetch_factor=args.prefetch_factor,
            ram_reserve_gib=args.ram_reserve_gib))
    identity = dict(model_config=asdict(config), data_settings=data_settings,
                    cache_fingerprint=manifest['fingerprint'], world_size=world, batch_size=args.batch_size,
                    lr=args.lr, ema_decay=args.ema_decay, validation_clips=args.validation_clips,
                    validation_seed=args.validation_seed, generation_clips=args.generation_clips,
                    generation_steps=args.generation_steps, generation_repeats=args.generation_repeats,
                    validation_stride=config.clip_frames)
    # JSON normalizes tuple/list differences across configuration serialization.
    identity = json.loads(json.dumps(identity))
    saved_identity = copy.deepcopy(saved.get('identity')) if saved else None
    if saved_identity:
        saved_identity['model_config'].setdefault('context_frames', 0)
        # Older checkpoints included loader performance settings in the identity.
        # The saved sampler cursor tracks consumed batches, regardless of prefetch.
        for key in loader_settings:
            saved_identity['data_settings'].pop(key, None)
    if saved and saved_identity != identity:
        raise ValueError('resume data/model/selection identity differs; keep settings or start a new run')
    output = Path(args.output)
    occupied = not saved and output.exists() and any(output.iterdir()) if rank == 0 else False
    if distributed:
        message = [occupied]
        dist.broadcast_object_list(message, src=0)
        occupied = message[0]
    if occupied:
        raise ValueError('new V5 training requires an empty output root')
    output.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()
    mapped_root = None
    if args.mmap_data:
        mapped_root = Path(resources.enter_context(TemporaryDirectory(
            dir=output, prefix='.mapped-', ignore_cleanup_errors=True)))
    datasets = dict(frames=config.clip_frames, context_frames=config.context_frames, policy=policy, seed=args.seed,
        voxel_m=args.resample_voxel_m, memory_sequences=args.memory_sequences, preload=args.preload_data,
        mapped_root=mapped_root)
    train = RadarClipDataset(root, 'train', stride=args.clip_stride, **datasets)
    val = RadarClipDataset(root, 'val', stride=config.clip_frames, **datasets) if rank == 0 else None
    if not len(train) or rank == 0 and not len(val):
        raise ValueError('no usable continuous train/validation clips')
    if (not args.preload_data and not args.mmap_data and args.num_workers == 0
            and len(train.base.names) > args.memory_sequences
            and ((args.steps or 0) > 100 or args.epochs is not None)):
        raise ValueError('long globally shuffled training requires --preload-data or workers with a larger LRU')
    sampler = FullEpochBatchSampler(len(train), args.batch_size, args.seed, rank=rank,
                                   world_size=world, distributed=bool(distributed))

    def make_train_loader():
        workers = loader_settings['num_workers']
        options = dict(num_workers=workers, collate_fn=collate_clips,
                       generator=torch.Generator().manual_seed(args.seed+rank))
        if workers:
            options.update(persistent_workers=True, prefetch_factor=loader_settings['prefetch_factor'])
        return DataLoader(train, batch_sampler=sampler, **options)

    loader = make_train_loader()
    model = create_model(asdict(config)).to(device)
    initialization = None
    if args.init_v4:
        source, source_checkpoint, norm = load_model_checkpoint(args.init_v4, device)
        if (norm != index['normalization'] or source_checkpoint.get('physics') != index['physics']
                or source_checkpoint.get('geometry') != index['geometry']):
            raise ValueError('V4 initialization requires identical normalization/geometry/physics provenance')
        initialization = model.initialize_spatial(source)
        del source
    if args.init_v5:
        if (warm['normalization'] != index['normalization'] or warm.get('physics') != index['physics']
                or warm.get('geometry') != index['geometry']):
            raise ValueError('V5 warm start requires identical normalization/geometry/physics provenance')
        weights = warm.get('ema_state_dict') if args.init_v5_weights == 'ema' else None
        # best_generated is scored on EMA weights, so continuing from them starts at the smoothed optimum.
        model.load_state_dict(weights if weights is not None else warm['model_state_dict'])
        initialization = dict(kind='v5_warm_start', weights='ema' if weights is not None else 'online',
            source=str(args.init_v5), source_step=warm['step'], source_lr=warm['identity']['lr'],
            source_cache_fingerprint=warm['identity']['cache_fingerprint'])
        del warm
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    step, best_loss, best_generated = 0, float('inf'), -float('inf')
    if saved:
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        sampler.load_state_dict(saved['train_sampler_state'])
        step, best_loss, best_generated = saved['step'], saved['best_loss'], saved['best_generated']
        initialization = saved.get('initialization')
    ema = copy.deepcopy(model).eval().requires_grad_(False) if args.ema_decay else None
    if saved and ema is not None:
        ema.load_state_dict(saved['ema_state_dict'])
    diffusion_generator = make_generator(device, args.seed+rank*100003)
    if saved:
        state = saved['rank_rng_states'][rank]
        global_rng = state['global']
        source_cuda = args.resume_source_cuda_index
        if source_cuda is not None:
            cuda_states = global_rng.get('cuda', [])
            if device.type != 'cuda' or not 0 <= source_cuda < len(cuda_states):
                raise ValueError('requested source CUDA RNG requires a saved CUDA state and CUDA destination')
            torch.cuda.set_rng_state(cuda_states[source_cuda].cpu(), device)
            global_rng = {key: value for key, value in global_rng.items() if key != 'cuda'}
        _restore_rng(global_rng)
        diffusion_generator.set_state(state['diffusion'].cpu())
        del saved
    wrapper = _DDPTrainingModule(model)
    training = DistributedDataParallel(wrapper, device_ids=[device.index] if device.type == 'cuda' else None,
        find_unused_parameters=True) if distributed else wrapper
    target_steps = args.steps if args.steps is not None else args.epochs*sampler.batches_per_epoch
    if target_steps <= step:
        raise ValueError('requested training duration already reached by checkpoint')
    evaluation = ema if ema is not None else model
    if rank == 0:
        val_indices = cohort_indices(val, args.validation_clips, args.validation_seed)
        val_loader = DataLoader(Subset(val, val_indices), batch_size=args.batch_size,
                                collate_fn=collate_clips, num_workers=0,
                                generator=torch.Generator().manual_seed(args.validation_seed))
        record = dict(protocol=PROTOCOL, identity=identity, arguments=vars(args), loader_settings=loader_settings,
            train_clips=len(train), validation_cohort=val_indices,
            effective_frames_per_global_batch=args.batch_size*world*config.clip_frames,
            preloaded_bytes_per_rank=train.preloaded_bytes,
            initialization=initialization,
            checkpoint_meanings=dict(best_loss='lowest fixed-cohort validation loss',
                best_generated='highest fixed-cohort sequence-macro F1@10cm candidate; inspect all metrics'))
        raw_counts = np.concatenate(train.clip_counts)
        tier_labels = np.asarray([policy.assign(counts)[0] for counts in train.clip_counts
                                  if (counts > 0).any()], dtype=np.int64)
        record['training_tier_statistics'] = dict(split='train', unit='training_clip_frame_occurrences',
            raw_count_quantiles={str(q): float(np.quantile(raw_counts, q)) for q in (0, .5, .8, .9, .95, .99, 1)},
            nonempty_clip_tier_histogram=np.bincount(tier_labels, minlength=len(policy.levels)).tolist(),
            empirical_policy='fixed configurable boundaries; no Gaussian fit or held-out threshold fitting')
        (output/'config.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
        print(json.dumps(dict(event='start', train_clips=len(train), frames=config.clip_frames,
                              context_frames=config.context_frames or config.window+config.clip_frames-1,
                              levels=config.count_levels, resumed_step=step, loader_settings=loader_settings,
                              target_steps=target_steps), ensure_ascii=False), flush=True)
    # Auto-disables when stderr is not a terminal, so redirected runs keep the JSON lines only.
    progress = tqdm(total=target_steps, initial=step, desc='V5 train', unit='step',
                    dynamic_ncols=True, mininterval=.5, disable=None,
                    file=sys.stderr) if rank == 0 else None

    def announce(text):
        if progress is not None and not progress.disable:
            progress.write(text)
        else:
            print(text, flush=True)

    def save(names):
        state = {'global': _rng_snapshot(), 'diffusion': diffusion_generator.get_state()}
        states = [None]*world if distributed else [state]
        if distributed:
            dist.all_gather_object(states, state)
        if rank == 0:
            payload = dict(format_version=5, protocol=PROTOCOL, model_config=asdict(config),
                model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict() if ema is not None else None,
                optimizer_state_dict=optimizer.state_dict(), step=step, best_loss=best_loss,
                best_generated=best_generated, train_sampler_state=sampler.state_dict(), rank_rng_states=states,
                normalization=index['normalization'], physics=index['physics'], geometry=index['geometry'],
                feature_version=index.get('feature_version'), radar_position_m=index.get('radar_position_m'),
                cache_manifest=manifest, identity=identity, data_settings=data_settings,
                loader_settings=loader_settings, initialization=initialization)
            for name in names:
                _atomic_torch_save(payload, output/name)

    log = (output/'train.jsonl').open('a', encoding='utf-8') if rank == 0 else None
    try:
        while step < target_steps:
            fetch_started = perf_counter()
            for cpu_batch in loader:
                fetched = perf_counter()
                batch = to_device(cpu_batch, device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = training(batch['features'], batch['points'], batch['mask'], batch['counts'],
                                generator=diffusion_generator, **loss_kwargs(batch))
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError('nonfinite V5 training loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError('nonfinite V5 gradient norm')
                optimizer.step()
                if ema is not None:
                    with torch.no_grad():
                        for target, source in zip(ema.parameters(), model.parameters()):
                            target.mul_(args.ema_decay).add_(source, alpha=1-args.ema_decay)
                        for target, source in zip(ema.buffers(), model.buffers()):
                            target.copy_(source)
                sampler.advance()
                step += 1
                log_due = rank == 0 and (step == 1 or step % args.log_every == 0)
                if rank == 0 and (progress is not None or log_due):
                    values = {k: float(v.detach()) for k, v in wrapper.last_losses.items()}
                    if progress is not None:
                        progress.set_postfix(epoch=sampler.epoch, loss=f"{values['loss']:.4f}",
                                             diff=f"{values['diffusion_loss']:.3f}",
                                             tier=f"{values['tier_loss']:.3f}",
                                             presence=f"{values['presence_loss']:.3f}",
                                             refresh=False)
                if progress is not None:
                    progress.update(1)
                if log_due:
                    event = dict(step=step, epoch=sampler.epoch, **values)
                    log.write(json.dumps(event, allow_nan=False)+'\n')
                    log.flush()
                    announce(json.dumps(event, allow_nan=False))
                tuning = tuner.observe(fetched - fetch_started, perf_counter() - fetch_started) if tuner else None
                names = []
                if step % args.eval_every == 0 or step == target_steps:
                    if distributed:
                        dist.barrier()
                    if rank == 0:
                        if progress is not None:
                            progress.set_description('V5 validate')
                        losses = validation_losses(evaluation, val_loader, device, args.validation_seed)
                        event = dict(step=step, validation=losses)
                        if losses['loss'] < best_loss:
                            best_loss = losses['loss']
                            names.append('best_loss.pt')
                        if args.generation_clips:
                            report = evaluate_clips(evaluation, val, val_indices[:args.generation_clips], device,
                                steps=args.generation_steps, repeats=args.generation_repeats, seed=args.validation_seed)
                            report['checkpoint'] = dict(step=step, weights='ema' if ema is not None else 'online')
                            score = report['spatial']['generated_vs_raw']['sequence_macro']['f1_10cm']['mean']
                            event['generated_candidate_f1_10cm'] = score
                            (output/f'validation_{step:08d}.json').write_text(
                                json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
                            if score is not None and score > best_generated:
                                best_generated = score
                                names.append('best_generated.pt')
                        log.write(json.dumps(event, allow_nan=False)+'\n')
                        log.flush()
                        announce(json.dumps(event, allow_nan=False))
                        if progress is not None:
                            progress.set_description('V5 train')
                    if distributed:
                        dist.barrier()
                if step % args.save_every == 0 or step % args.eval_every == 0 or step == target_steps:
                    names.append('last.pt')
                    save(names)
                if step == target_steps:
                    break
                if tuning is not None:
                    tuning['step'] = step
                    line = json.dumps(tuning, allow_nan=False)
                    log.write(line+'\n')
                    log.flush()
                    announce(line)
                    if tuning['previous'] != tuning['current']:
                        # Only consumed batches advance the sampler. Queued batches can be discarded.
                        break
                fetch_started = perf_counter()
            if step < target_steps and tuner is not None and tuner.settings != {
                    key: loader_settings[key] for key in tuner.settings}:
                del loader
                train.base.loaded.clear()
                loader_settings.update(tuner.settings)
                loader = make_train_loader()
    finally:
        if progress is not None:
            progress.close()
        if log is not None:
            log.close()
        if distributed:
            dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
