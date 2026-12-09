"""Train RD angle heads on measured GT_RD or a curriculum of Stage 1 RD_pred queries."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from math import ceil, isfinite
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .evaluate_rd_angle import DETECTOR_KEYS, PROTOCOL, check_sources, detect, evaluate, load_detector
from .evaluate_v5 import cohort_indices, to_device
from .physics_condition import digest
from .prepare import _json_write, _outside_source
from .rd_angle_data import RDAngleClips, collate_angles, lookup_cells, match_angle_targets, pack_query_cells
from .rd_angle_model import RadarRDAngleModel, RDAngleConfig, unmatched_soft_config
from .rd_angle_parts import (ARM_GATE_PROTOCOL, OCCUPANCY_LOSS_PROTOCOL, PART_PROTOCOL, PRIORITY_PART_WEIGHTS,
                             _coverage_terms, arm_consistency_flags, distribution_losses, occupancy_losses,
                             part_membership, world_joints)
from .rd_init import RD_DOPPLER_BINS, RD_RANGE_BINS, RD_TOTAL_CELLS
from .sampling import FullEpochBatchSampler
from .train import (_atomic_torch_save, _init_distributed, _restore_rng, _rng_snapshot, _write_json_line,
                    cache_manifest, load_checkpoint_file, resolve_device, seed_everything)
from .vqvae2_lr import CodecLRScheduler, LR_DEFAULTS


def _arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'rd-cache', 'detector', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--steps', required=True, type=int)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path)
    source.add_argument('--init-angle', type=Path, help='Initialize weights and start a fresh optimizer and schedule')
    source.add_argument('--resume-with-new-part-loss', type=Path,
                        help='Continue optimizer, sampler and schedule in a new output using occupancy part losses')
    p.add_argument('--device', default='auto')
    p.add_argument('--dist-backend', choices=('auto', 'nccl', 'gloo'), default='auto')
    p.add_argument('--dist-timeout-minutes', type=int, default=360)
    p.add_argument('--local-rank', '--local_rank', type=int)
    p.add_argument('--mode', choices=('deterministic', 'body', 'two_level', 'logits'), default='two_level')
    p.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--preload-angle-targets', action='store_true',
                   help='Cache aligned per-frame measured XYZV and RD IDs in CPU memory')
    p.add_argument('--num-workers', type=int, default=0,
                   help='Training DataLoader workers that assemble batches while the GPU computes '
                        '(0 keeps main-process collation; validation stays on the main process; '
                        'intended for Linux fork with preloaded data)')
    p.add_argument('--allow-partial-rd', action='store_true')
    p.add_argument('--lr-schedule', choices=('cosine', 'constant'), default='cosine')
    p.add_argument('--rd-pred-start', type=float, default=0., help='Initial probability of a detector-query clip')
    p.add_argument('--rd-pred-end', type=float, default=0., help='Final probability of a detector-query clip')
    p.add_argument('--rd-gt-only-steps', type=int, default=0, help='GT-only updates before the RD_pred ramp')
    p.add_argument('--rd-pred-ramp-steps', type=int, default=0, help='Updates over which to ramp RD_pred probability')
    p.add_argument('--joint-detector-lr', type=float, default=0., help='Positive LR enables Stage 1 finetuning')
    p.add_argument('--joint-detector-start-step', type=int, default=-1,
                   help='Completed updates before unfreezing Stage 1 (-1 waits for the GT hold and RD_pred ramp)')
    p.add_argument('--joint-detector-warmup-steps', type=int, default=500,
                   help='Linear warmup steps after unfreezing Stage 1')
    p.add_argument('--joint-detector-scope', choices=('last-block', 'full'), default='full')
    p.add_argument('--joint-rd-weight', type=float, default=1., help='Weight on the original Stage 1 loss')
    p.add_argument('--milestone-validation-every', type=int, default=0)
    p.add_argument('--milestone-validation-fraction', type=float, default=.5)
    p.add_argument('--val-sample-angles', action='store_true',
                   help='Use stochastic angle sampling during validation for logits mode')
    p.add_argument('--val-angle-temperature', type=float, default=1.0,
                   help='Sampling temperature during validation when --val-sample-angles is set')
    p.add_argument('--val-samples', type=int, default=1,
                   help='Number of samples per validation condition')
    p.add_argument('--part-mass-weight', type=float, default=0., help='Weight for matching SMPL part point shares')
    p.add_argument('--part-count-weight', type=float, default=0., help='Weight for per-part count supervision')
    p.add_argument('--part-loss-version', choices=('legacy', 'occupancy'), default='legacy')
    p.add_argument('--part-pool-topk', type=int, default=32,
                   help='Extra pre-threshold RD queries in addition to all GT and selected detector cells')
    p.add_argument('--part-coverage-weight', type=float, default=0., help='Weight for region-balanced measured XYZ coverage')
    p.add_argument('--unmatched-soft-weight', type=float, default=0.,
                   help='Weight for soft angle targets on query cells without a one-to-one GT target')
    p.add_argument('--unmatched-soft-sigma', type=float, nargs=2, default=(1.5, 1.5),
                   metavar=('RANGE_CELLS', 'DOPPLER_CELLS'),
                   help='Range/Doppler kernel widths in RD cells for the unmatched soft targets')
    p.add_argument('--unmatched-soft-min-mass', type=float, default=.05,
                   help='Minimum kernel mass before a cell receives a soft target')
    p.add_argument('--report-body-parts', action='store_true', help='Include per-part metrics on validation')
    defaults = dict(batch_size=8, width=128, heads=4, seed=1234, validation_seed=20261116,
                    validation_clips=128, eval_every=1000, save_every=1000, log_every=50,
                    kl_warmup_steps=5000, warmup_steps=1000, lr=3e-4, min_lr=2e-5,
                    beta=.02, free_bits=.15, local_degrees=4.)
    for name, default in defaults.items():
        p.add_argument('--' + name.replace('_', '-'), type=type(default), default=default)
    p.add_argument('--threshold', type=float, default=None,
                   help='Detector probability threshold for RD queries '
                        '(default: the detector checkpoint selected_threshold)')
    a = p.parse_args(argv)
    if (min(a.steps, a.batch_size, a.validation_clips, a.eval_every, a.save_every, a.log_every, a.val_samples) < 1
            or min(a.kl_warmup_steps, a.warmup_steps, a.joint_detector_warmup_steps) < 0
            or a.joint_detector_start_step < -1
            or (a.threshold is not None and not 0 < a.threshold < 1)
            or not all(isfinite(v) for v in (a.lr, a.min_lr, a.beta, a.free_bits, a.val_angle_temperature))
            or not 0 <= a.min_lr <= a.lr or a.lr <= 0 or min(a.beta, a.free_bits) < 0
            or a.val_angle_temperature <= 0):
        p.error('Invalid duration, loss, learning rate, sampling, or detector threshold')
    ramp_end = a.rd_gt_only_steps + a.rd_pred_ramp_steps
    if (not 0 <= a.rd_pred_start <= a.rd_pred_end <= 1
            or (a.rd_pred_start < a.rd_pred_end and a.rd_pred_ramp_steps <= 0)
            or (a.rd_pred_start == a.rd_pred_end and a.rd_pred_ramp_steps != 0)):
        p.error('Set a constant RD-Pred probability or a positive ramp within the training duration')
    if (a.rd_gt_only_steps < 0 or ramp_end > a.steps
            or (a.rd_gt_only_steps and (a.rd_pred_start != 0 or a.rd_pred_ramp_steps <= 0))):
        p.error('--rd-gt-only-steps requires a ramp from 0 and must fit with the ramp within --steps')
    if (not isfinite(a.joint_detector_lr) or not 0 <= a.joint_detector_lr <= a.lr
            or not isfinite(a.joint_rd_weight) or a.joint_rd_weight <= 0):
        p.error('Invalid joint detector learning rate or Stage 1 loss weight')
    if (a.rd_pred_end > 0 or a.joint_detector_lr > 0) and a.mode != 'logits':
        p.error('The curriculum and joint detector training require --mode logits')
    if a.joint_detector_lr > 0 and a.rd_pred_end != 1:
        p.error('Joint training requires --rd-pred-end 1')
    if a.joint_detector_lr == 0 and a.joint_detector_start_step != -1:
        p.error('--joint-detector-start-step requires a positive --joint-detector-lr')
    if a.joint_detector_lr > 0:
        resolved_start = ramp_end if a.joint_detector_start_step < 0 else a.joint_detector_start_step
        if not ramp_end <= resolved_start < a.steps:
            p.error('Joint detector must start at or after the end of the RD_pred ramp and before --steps')
    if a.milestone_validation_every < 0 or not 0 < a.milestone_validation_fraction <= 1:
        p.error('Invalid milestone validation frequency or fraction')
    if (a.val_sample_angles or a.val_angle_temperature != 1.0) and a.mode != 'logits':
        p.error('--val-sample-angles and --val-angle-temperature require --mode logits')
    if a.val_angle_temperature != 1.0 and not a.val_sample_angles:
        p.error('--val-angle-temperature requires --val-sample-angles')
    if a.mode == 'logits' and a.val_samples > 1 and not a.val_sample_angles:
        p.error('Use --val-sample-angles when --val-samples > 1 in logits mode')
    part_weights = (a.part_mass_weight, a.part_count_weight, a.part_coverage_weight)
    if any(not isfinite(w) or w < 0 for w in part_weights):
        p.error('Body-part loss weights must be finite and nonnegative')
    if any(part_weights) and a.mode != 'logits':
        p.error('Body-part losses require --mode logits')
    try:
        soft_config = unmatched_soft_config(a.unmatched_soft_weight, a.unmatched_soft_sigma,
                                           a.unmatched_soft_min_mass)
    except ValueError as error:
        p.error(str(error))
    if soft_config and a.mode != 'logits':
        p.error('Unmatched soft targets require --mode logits')
    if not 1 <= a.part_pool_topk <= RD_TOTAL_CELLS:
        p.error('--part-pool-topk must be within the RD grid')
    if a.resume_with_new_part_loss and (a.part_loss_version != 'occupancy' or not any(part_weights)):
        p.error('--resume-with-new-part-loss requires occupancy body-part supervision')
    if not a.preload_data and a.steps > 100:
        p.error('Long shuffled runs require --preload-data')
    if a.num_workers < 0:
        p.error('--num-workers must not be negative')
    if a.dist_timeout_minutes < 1:
        p.error('--dist-timeout-minutes must be positive')
    return a


def _training_queries(batch, rd, probability, threshold):
    gt_ids, gt_xyzv = batch['gt_ids'], batch['gt_xyzv']
    if probability == 0.:
        return gt_ids, gt_xyzv[..., :3], gt_ids < RD_TOTAL_CELLS, {}
    use_pred = torch.rand((len(gt_ids), 1, 1), device=gt_ids.device) < probability
    pred_mask = rd.get('binary_mask')
    if pred_mask is None:
        pred_mask = rd['probs'].detach() >= threshold
    pred_ids = pack_query_cells(pred_mask)
    if bool(use_pred.all()):
        cells = pred_ids
    elif not bool(use_pred.any()):
        cells = gt_ids
    else:
        pred_sel = use_pred[:, 0, 0]
        used_gt = int((gt_ids[~pred_sel] < RD_TOTAL_CELLS).sum(-1).max())
        used_pred = int((pred_ids[pred_sel] < RD_TOTAL_CELLS).sum(-1).max())
        width = max(1, used_gt, used_pred)
        pred_trim = pred_ids[..., :width]
        gt_trim = gt_ids[..., :width]
        cells = torch.where(
            use_pred,
            F.pad(pred_trim, (0, width - pred_trim.shape[-1]), value=RD_TOTAL_CELLS),
            F.pad(gt_trim, (0, width - gt_trim.shape[-1]), value=RD_TOTAL_CELLS),
        )
    xyz, target, exact = match_angle_targets(cells, gt_ids, gt_xyzv)
    stats = dict(rd_pred_fraction=use_pred.float().mean(),
                 rd_pred_exact=(use_pred & exact).sum(),
                 rd_pred_displaced=(use_pred & target & ~exact).sum(),
                 rd_pred_unmatched=(use_pred & (cells < RD_TOTAL_CELLS) & ~target).sum())
    return cells, xyz, target, stats


def _joint_features(detector, batch):
    conditions = {key: batch[key] for key in DETECTOR_KEYS if key in batch}
    ids = batch['gt_ids']
    target = torch.zeros((*ids.shape[:-1], RD_TOTAL_CELLS + 1), device=ids.device)
    target.scatter_(-1, ids, 1.)
    conditions['rd_gt'] = target[..., :-1].unflatten(-1, (RD_RANGE_BINS, RD_DOPPLER_BINS))
    rd = detector(conditions, return_features=True)
    rd['probs'] = rd['logits'].float().sigmoid()
    return rd


def _detector_modules(detector, scope):
    return (detector,) if scope == 'full' else (detector.dec0, detector.out_norm, detector.out_head)


def _part_query_pool(batch, rd, cells, xyz, target_mask, threshold, topk, *, exact_gt_targets=False):
    """Add recoverable GT/soft queries without letting them change inference attention keys."""
    probs = rd['probs'].flatten(-2)
    with torch.no_grad():
        include = probs >= threshold
        include = F.pad(include, (0, 1))
        include.scatter_(-1, batch['gt_ids'], True)
        include.scatter_(-1, cells, True)
        include[..., -1] = False
        include[..., :-1].scatter_(-1, probs.topk(topk, dim=-1).indices, True)
        pool = pack_query_cells(include[..., :-1].unflatten(-1, (RD_RANGE_BINS, RD_DOPPLER_BINS)))
    values = torch.cat((xyz, target_mask[..., None].float()), dim=-1)
    targets, context = lookup_cells(cells, values, pool)
    if exact_gt_targets:
        # Re-match after expanding the pool: reserve all exact GT cells before
        # assigning neighbors, without exposing auxiliary GT as attention keys.
        xyz, target_mask, _ = match_angle_targets(pool, batch['gt_ids'], batch['gt_xyzv'])
    else:
        xyz, target_mask = targets[..., :3], targets[..., 3] > .5
    mask = pool < RD_TOTAL_CELLS
    existence = probs.gather(-1, pool.masked_fill(~mask, 0)).masked_fill(~mask, 0.)
    residual = probs.masked_fill(include[..., :-1], 0.).sum(-1)
    return pool, xyz, target_mask, context, existence, residual


def _resolve_threshold(explicit, detector_meta):
    """Prefer the command line, otherwise the detector's own calibrated operating point."""
    if explicit is not None:
        return float(explicit)
    return float(detector_meta.get('selected_threshold', .25))


def _worker_init_fn(_worker_id: int) -> None:
    """Cap per-worker CPU thread pools so DataLoader workers do not oversubscribe cores."""
    torch.set_num_threads(1)
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '1'
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass


@contextmanager
def _closing_loader(loader):
    try:
        yield loader
    finally:
        iterator = getattr(loader, '_iterator', None)
        if iterator is not None and hasattr(iterator, '_shutdown_workers'):
            iterator._shutdown_workers()


_COUNT_STAT_KEYS = frozenset(('rd_pred_exact', 'rd_pred_displaced', 'rd_pred_unmatched'))


def _check_output_conflict(output: Path, resume: Path | None, rank: int) -> None:
    conflict = False
    if rank == 0 and output.exists() and any(output.iterdir()):
        conflict = resume is None or resume.resolve() != (output / 'last.pt').resolve()
    if dist.is_initialized():
        values = [conflict]
        dist.broadcast_object_list(values, src=0)
        conflict = values[0]
    if conflict:
        raise ValueError('Choose a new output directory or resume its last.pt')


def _aggregate_rank_stats(
    local_stats: dict[str, float],
    distributed: dict | None,
    rank: int,
    world: int,
) -> dict[str, float]:
    if not distributed:
        return local_stats
    gathered = [None] * world if rank == 0 else None
    dist.gather_object(local_stats, gathered, dst=0)
    if rank != 0:
        return {}
    keys = list(dict.fromkeys(k for row in gathered for k in row))
    merged = {}
    for key in keys:
        values = [row[key] for row in gathered if key in row]
        merged[key] = float(sum(values)) if key in _COUNT_STAT_KEYS else float(sum(values) / len(values))
    return merged


def _check_resume_identity(saved, identity, migrate):
    previous = saved['identity'].copy()
    expected = identity.copy()
    if migrate:
        if expected.get('body_parts', {}).get('loss_protocol') != OCCUPANCY_LOSS_PROTOCOL:
            raise ValueError('Loss migration requires occupancy supervision')
        previous.pop('body_parts', None)
        expected.pop('body_parts', None)
    if saved.get('protocol') != PROTOCOL or previous != expected:
        raise ValueError('Resume requires identical model, data, detector and loss settings')


def train(args: argparse.Namespace, distributed: dict | None = None) -> int:
    rank = distributed['rank'] if distributed else 0
    world = distributed['world_size'] if distributed else 1
    device = distributed['device'] if distributed else resolve_device(args.device)
    use_part_loss = any((args.part_mass_weight, args.part_count_weight, args.part_coverage_weight))
    report_parts = use_part_loss or args.report_body_parts
    for source in (args.cache, args.rd_cache, args.detector):
        _outside_source(source, args.output)
    _check_output_conflict(args.output, args.resume, rank)
    seed_everything(args.seed)
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if set(index['splits']['train']) & set(index['splits']['val']):
        raise ValueError('Train and validation splits must be disjoint')
    detector_meta_raw = load_checkpoint_file(args.detector)
    detector_meta = {
        k: detector_meta_raw[k]
        for k in ('protocol', 'identity', 'selected_threshold', 'step')
        if k in detector_meta_raw
    }
    del detector_meta_raw
    explicit_threshold = args.threshold
    args.threshold = _resolve_threshold(explicit_threshold, detector_meta)
    if rank == 0:
        origin = ('command line' if explicit_threshold is not None
                  else 'detector checkpoint' if 'selected_threshold' in detector_meta else 'fallback default')
        print(f'Detector threshold {args.threshold} from {origin}', flush=True)
    if not 0 < args.threshold < 1:
        raise ValueError('Detector threshold must lie in (0, 1)')
    detector, rd_config, rd_identity = load_detector(args.detector, device)
    cache_id = cache_manifest(args.cache, index)['fingerprint']
    if cache_id != rd_identity['cache_fingerprint']:
        raise ValueError('Training cache differs from the original detector checkpoint')
    if rank == 0:
        print('Loading aligned SMPL, visibility, RD and raw XYZV data', flush=True)
    options = dict(seed=args.seed, preload=args.preload_data, allow_partial=args.allow_partial_rd,
                   preload_targets=args.preload_angle_targets)
    dataset = RDAngleClips(args.cache, args.rd_cache, 'train', rd_config, stride=1, **options)
    check_sources(dataset, rd_identity, 'train')
    val = val_loader = milestone_loader = None
    val_identities = indices = milestone_count = None
    if rank == 0:
        val = RDAngleClips(args.cache, args.rd_cache, 'val', rd_config, stride=rd_config.clip_frames, **options)
        check_sources(val, rd_identity, 'val')
        print(f'CPU preload: train {dataset.preloaded_bytes / 2**30:.2f} GiB/rank, '
              f'val {val.preloaded_bytes / 2**30:.2f} GiB; '
              f'aligned targets {(dataset.target_cache_bytes + val.target_cache_bytes) / 2**30:.2f} GiB', flush=True)
        indices = cohort_indices(val, args.validation_clips, args.validation_seed)
        val_identities = val.identities
        # Keep validation loaders on the main process: evaluation is dominated by per-frame
        # Python metrics, and avoiding persistent val/milestone pools prevents 3x worker memory
        # and late mid-training fork() after thousands of GPU kernels have executed.
        val_loader = DataLoader(Subset(val, indices), batch_size=args.batch_size, collate_fn=collate_angles,
                                generator=torch.Generator().manual_seed(args.validation_seed))
        if args.milestone_validation_every:
            milestone_ids = cohort_indices(val, ceil(len(val) * args.milestone_validation_fraction), args.validation_seed)
            milestone_count = len(milestone_ids)
            milestone_loader = DataLoader(Subset(val, milestone_ids), batch_size=args.batch_size, collate_fn=collate_angles,
                                          generator=torch.Generator().manual_seed(args.validation_seed))
    if distributed:
        shared = [(val_identities, indices, milestone_count) if rank == 0 else None]
        dist.broadcast_object_list(shared, src=0)
        val_identities, indices, milestone_count = shared[0]
    rd_width = rd_config.base_channels * rd_config.channel_mults[0]
    config = RDAngleConfig(rd_config.feature_dim, rd_width, index['normalization']['xyz_scale'],
                           width=args.width, heads=args.heads, local_degrees=args.local_degrees, mode=args.mode)
    model = RadarRDAngleModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    joint = args.joint_detector_lr > 0
    ramp_end = args.rd_gt_only_steps + args.rd_pred_ramp_steps
    joint_start = (ramp_end if args.joint_detector_start_step < 0
                   else args.joint_detector_start_step) if joint else None
    detector_params = []
    if joint:
        for module in _detector_modules(detector, args.joint_detector_scope):
            detector_params.extend(module.parameters())
        optimizer.add_param_group(dict(params=detector_params, lr=0.0))
    sampler = FullEpochBatchSampler(len(dataset), args.batch_size, args.seed,
                                    rank=rank, world_size=world, distributed=bool(distributed))
    workers = args.num_workers
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_angles, num_workers=workers,
                        persistent_workers=workers > 0,
                        worker_init_fn=_worker_init_fn if workers > 0 else None,
                        generator=torch.Generator().manual_seed(args.seed + rank))
    lr_data = LR_DEFAULTS | dict(lr=args.lr, min_lr=args.min_lr, lr_schedule=args.lr_schedule,
                                 warmup_steps=args.warmup_steps)
    identity = dict(model=asdict(config), cache=cache_id, detector=digest(args.detector), train_rd=dataset.identities,
                    val_rd=val_identities, batch_size=args.batch_size, seed=args.seed, validation_ids=indices,
                    validation_seed=args.validation_seed, threshold=args.threshold, lr=lr_data,
                    beta=args.beta, free_bits=args.free_bits, kl_warmup_steps=args.kl_warmup_steps)
    if world > 1:
        identity['world_size'] = world
    soft_config = unmatched_soft_config(args.unmatched_soft_weight, args.unmatched_soft_sigma,
                                       args.unmatched_soft_min_mass)
    if soft_config:
        identity['unmatched_soft'] = soft_config
    if args.preload_angle_targets:
        identity['preload_angle_targets'] = True
    if args.rd_pred_end > 0:
        identity['rd_pred_curriculum'] = dict(start=args.rd_pred_start, end=args.rd_pred_end,
                                              ramp_steps=args.rd_pred_ramp_steps)
        if args.rd_gt_only_steps:
            identity['rd_pred_curriculum'].update(gt_only_steps=args.rd_gt_only_steps, ramp_excludes_endpoints=True)
    if joint:
        identity['joint_detector'] = dict(lr=args.joint_detector_lr, start_step=joint_start,
                                          warmup_steps=args.joint_detector_warmup_steps,
                                          scope=args.joint_detector_scope, rd_weight=args.joint_rd_weight)
    if args.milestone_validation_every:
        identity['milestone_validation'] = dict(every=args.milestone_validation_every,
                                                fraction=args.milestone_validation_fraction, clips=milestone_count)
    if args.val_sample_angles or args.val_samples != 1 or args.val_angle_temperature != 1.0:
        identity['val_sampling'] = dict(sample_angles=args.val_sample_angles,
                                        temperature=args.val_angle_temperature,
                                        samples=args.val_samples)
    if report_parts:
        identity['body_parts'] = dict(protocol=PART_PROTOCOL, mass_weight=args.part_mass_weight,
                                      coverage_weight=args.part_coverage_weight,
                                      priority_part_weights=PRIORITY_PART_WEIGHTS)
        if args.part_count_weight:
            identity['body_parts']['count_weight'] = args.part_count_weight
        if use_part_loss:
            identity['body_parts']['candidate_pool'] = 'peak_and_gt_unnormalized'
            identity['body_parts']['arm_gate'] = ARM_GATE_PROTOCOL
            if args.part_loss_version == 'occupancy':
                identity['body_parts'].update(loss_protocol=OCCUPANCY_LOSS_PROTOCOL,
                    candidate_pool='gt_pred_topk_with_negative_residual', pool_topk=args.part_pool_topk,
                    angular_mass='full_grid_hard_parts', angle_ce='frame_part_mean',
                    count_angle_temperature=args.val_angle_temperature if args.val_sample_angles else 1.)
    step = 0
    schedule_steps = args.steps
    best = best_pred = best_joint_pred = initialized_from = None
    best_priority_recall = None
    best_part_count = None
    has_detector_backup = False
    loss_migration = None
    ramp_excludes_endpoints = args.rd_gt_only_steps > 0
    if args.init_angle:
        source = load_checkpoint_file(args.init_angle)
        required = ('model', 'cache', 'detector', 'train_rd', 'val_rd', 'threshold')
        if source.get('protocol') != PROTOCOL or any(source['identity'].get(k) != identity[k] for k in required):
            raise ValueError('Initialization requires matching architecture, cache, detector and threshold')
        model.load_state_dict(source['model'])
        if 'detector_model' in source:
            detector.load_state_dict(source['detector_model'])
            has_detector_backup = True
        initialized_from = dict(path=str(args.init_angle), step=source['step'])
        del source
    resume_path = args.resume or args.resume_with_new_part_loss
    if resume_path:
        saved = load_checkpoint_file(resume_path)
        saved_curriculum = saved.get('identity', {}).get('rd_pred_curriculum', {})
        if ramp_excludes_endpoints and 'ramp_excludes_endpoints' not in saved_curriculum:
            identity['rd_pred_curriculum'].pop('ramp_excludes_endpoints')
            ramp_excludes_endpoints = False
        _check_resume_identity(saved, identity, bool(args.resume_with_new_part_loss))
        step, schedule_steps, best = saved['step'], saved['schedule_steps'], saved.get('best')
        model.load_state_dict(saved['model'])
        if 'detector_model' in saved:
            detector.load_state_dict(saved['detector_model'])
            has_detector_backup = True
        best_pred, initialized_from = saved.get('best_pred'), saved.get('initialized_from')
        best_joint_pred = saved.get('best_joint_pred')
        best_priority_recall = saved.get('best_priority_recall_10cm')
        best_part_count = saved.get('best_part_count_mae')
        optimizer.load_state_dict(saved['optimizer'])
        sampler.load_state_dict(saved['sampler'])
        rank_rng_states = saved.get('rank_rng_states')
        if rank_rng_states is not None:
            _restore_rng(rank_rng_states[rank])
        else:
            _restore_rng(saved['rng'])
        loss_migration = saved.get('loss_migration')
        if args.resume_with_new_part_loss:
            loss_migration = dict(source=str(resume_path), source_sha256=digest(resume_path), step=step,
                                  old_body_parts=saved['identity'].get('body_parts'),
                                  new_body_parts=identity['body_parts'], optimizer_preserved=True,
                                  sampler_preserved=True, rng_preserved=True)
            best = best_pred = best_joint_pred = best_priority_recall = None
            best_part_count = None
        del saved
    if step >= args.steps:
        raise ValueError('Training target must exceed checkpoint step')
    device_ids = [device.index] if device.type == 'cuda' else None
    train_model = model
    train_detector = detector
    if distributed:
        train_model = DistributedDataParallel(
            model, device_ids=device_ids, find_unused_parameters=args.mode in ('deterministic', 'body'),
        )
        if not resume_path and rank != 0:
            seed_everything(args.seed + rank)
    scheduler = CodecLRScheduler(lr_data, schedule_steps)
    ramp_offset = int(ramp_excludes_endpoints)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        _json_write(args.output / 'config.json', dict(protocol=PROTOCOL, identity=identity, schedule_steps=schedule_steps,
                                                    initialized_from=initialized_from, train_clips=len(dataset),
                                                    validation_clips=len(indices)))
        if loss_migration:
            _json_write(args.output / 'loss_migration.json', loss_migration)
        print(f'RD angle {args.mode} | {len(dataset)} train clips | {len(indices)} val clips '
              f'| global batch {sampler.global_batch_size} ({world}x{args.batch_size}) | {step} -> {args.steps}',
              flush=True)
    if distributed:
        dist.barrier()
    prev_detector_active = None
    first_update = step + 1
    with _closing_loader(loader), tqdm(
        total=args.steps, initial=step, desc='RD angle train', unit='step',
        dynamic_ncols=True, disable=None if rank == 0 else True,
    ) as progress:
        while step < args.steps:
            for raw in loader:
                batch = to_device(raw, device)
                detector_active = joint and step >= joint_start
                if detector_active != prev_detector_active:
                    for param in detector_params:
                        param.requires_grad_(detector_active)
                    detector.train(detector_active)
                    if distributed and detector_active and train_detector is detector:
                        train_detector = DistributedDataParallel(detector, device_ids=device_ids)
                    prev_detector_active = detector_active
                optimizer.zero_grad(set_to_none=True)
                rd = _joint_features(train_detector, batch) if detector_active else detect(detector, batch, args.threshold)
                ramp = 1.
                if args.rd_pred_ramp_steps:
                    # Give every update after the GT hold a positive RD_pred probability.
                    ramp_step = max(0, step - args.rd_gt_only_steps + ramp_offset)
                    ramp = min(1., ramp_step / (args.rd_pred_ramp_steps + ramp_offset))
                probability = args.rd_pred_start + ramp * (args.rd_pred_end - args.rd_pred_start)
                cells, xyz, target_mask, mix_stats = _training_queries(batch, rd, probability, args.threshold)
                occupancy = use_part_loss and args.part_loss_version == 'occupancy'
                context_mask = None
                if occupancy:
                    cells, xyz, target_mask, context_mask, existence, residual = _part_query_pool(
                        batch, rd, cells, xyz, target_mask, args.threshold, args.part_pool_topk,
                        exact_gt_targets=soft_config is not None)
                beta = 0. if args.mode == 'logits' else args.beta * min(1., (step + 1) / max(1, args.kl_warmup_steps))
                lr = scheduler.apply(optimizer, step)
                detector_lr = 0.0
                if detector_active:
                    det_warmup = min(1., (step - joint_start + 1) / max(1, args.joint_detector_warmup_steps))
                    detector_lr = args.joint_detector_lr * (lr / args.lr) * det_warmup
                    optimizer.param_groups[1]['lr'] = detector_lr
                    has_detector_backup = True
                elif joint:
                    optimizer.param_groups[1]['lr'] = 0.0
                reference = batch['gt_xyzv'][..., :3]
                reference_mask = batch['gt_ids'] < RD_TOTAL_CELLS
                joints = world_joints(batch, config.xyz_scale)
                frame_weight = part_frame_mask = gate_fraction = None
                if use_part_loss:
                    # Frames whose SMPL arms contradict the measured cloud carry wrong part labels.
                    flags, _ = arm_consistency_flags(reference, reference_mask, joints)
                    part_frame_mask = ~flags
                    frame_weight = part_frame_mask.to(reference.dtype)
                    gate_fraction = flags.float().mean()
                out = train_model(batch, rd, cells, target_xyz=xyz, target_mask=target_mask, beta=beta,
                                  free_bits=args.free_bits, return_angle_candidates=use_part_loss,
                                  return_part_probabilities=occupancy, context_mask=context_mask,
                                  part_balanced_ce=occupancy,
                                  part_angle_temperature=args.val_angle_temperature if args.val_sample_angles else 1.,
                                  part_frame_mask=part_frame_mask,
                                  unmatched_soft_weight=args.unmatched_soft_weight,
                                  unmatched_soft_sigma=tuple(args.unmatched_soft_sigma),
                                  unmatched_soft_min_mass=args.unmatched_soft_min_mass)
                losses = out['losses']
                if use_part_loss:
                    if occupancy:
                        part = occupancy_losses(out['part_probabilities'], existence, out['mask'], residual,
                                                reference, reference_mask, joints, frame_weight)
                        part['part_coverage'] = out['angle_weights'].sum() * 0.
                        if args.part_coverage_weight:
                            cand_mask = out['angle_candidate_mask'] & out['mask'][..., None]
                            weights = out['angle_weights'] * existence[..., None]
                            labels = part_membership(out['angle_candidates'].flatten(2, 3), joints).argmax(-1)
                            labels = labels.masked_fill(~cand_mask.flatten(2, 3), -1)
                            ref_labels = part_membership(reference, joints).argmax(-1)
                            part['part_coverage'] = _coverage_terms(
                                out['angle_candidates'].flatten(2, 3).flatten(0, 1),
                                weights.masked_fill(~cand_mask, 0.).flatten(2, 3).flatten(0, 1),
                                reference.flatten(0, 1), reference_mask.flatten(0, 1),
                                labels.flatten(0, 1), ref_labels.flatten(0, 1),
                                None if frame_weight is None else frame_weight.flatten(0, 1))
                    else:
                        part = distribution_losses(out['angle_candidates'], out['angle_weights'], out['mask'],
                            reference, reference_mask, joints, coverage=args.part_coverage_weight > 0,
                            candidate_mask=out['angle_candidate_mask'], frame_weight=frame_weight)
                    losses = losses | part
                    losses['part_gate_fraction'] = gate_fraction
                    losses['loss'] = (losses['loss'] + args.part_mass_weight * part['part_mass']
                                      + args.part_count_weight * part['part_count']
                                      + args.part_coverage_weight * part['part_coverage'])
                if detector_active:
                    stage1 = rd['losses']
                    losses = losses | {f'rd_{name}': value for name, value in stage1.items()}
                    losses['loss'] = losses['loss'] + args.joint_rd_weight * stage1['loss']
                finite = torch.isfinite(losses['loss']).to(dtype=torch.int32)
                if distributed:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if int(finite.item()) == 0:
                    raise RuntimeError(f'Nonfinite RD angle loss at step {step + 1}')
                losses['loss'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                if detector_active:
                    torch.nn.utils.clip_grad_norm_(detector_params, 1., error_if_nonfinite=True)
                optimizer.step()
                sampler.advance()
                step += 1
                progress.update()
                if step == first_update or step % args.log_every == 0 or step == args.steps:
                    local_stats = {name: float(value.detach()) for name, value in (losses | mix_stats).items()}
                    stats = _aggregate_rank_stats(local_stats, distributed, rank, world)
                    if rank == 0:
                        if args.rd_pred_end > 0:
                            stats['rd_pred_probability'] = probability
                        if joint:
                            stats['detector_active'] = float(detector_active)
                            stats['detector_lr'] = detector_lr
                        if args.mode == 'logits':
                            progress.set_postfix(azimuth_ce=f'{stats["azimuth_ce"]:.4f}',
                                                 elevation_ce=f'{stats["elevation_ce"]:.4f}')
                        else:
                            progress.set_postfix(xyz_mse=f'{stats["xyz_mse"]:.4f}', beta=f'{beta:.4f}')
                        with (args.output / 'train.jsonl').open('a', encoding='utf-8') as stream:
                            _write_json_line(stream, dict(step=step, epoch=step / sampler.batches_per_epoch,
                                                         lr=lr, beta=beta, **stats))
                milestone = bool(args.milestone_validation_every) and (
                    step == args.steps
                    or step % args.milestone_validation_every == 0
                    or step in (args.rd_gt_only_steps, ramp_end, joint_start)
                )
                do_eval = milestone or step % args.eval_every == 0 or step == args.steps
                improved = improved_pred = improved_joint_pred = improved_parts = improved_count = False
                if do_eval and rank == 0:
                    evaluation_loader = milestone_loader if milestone else val_loader
                    report = evaluate(
                        model, detector, evaluation_loader, device, identity['threshold'], args.validation_seed,
                        samples=args.val_samples, end_to_end=True,
                        sample_angles=args.val_sample_angles, angle_temperature=args.val_angle_temperature,
                        report_body_parts=report_parts,
                    )
                    model.train()
                    record = dict(step=step, epoch=step / sampler.batches_per_epoch,
                                  clips=len(evaluation_loader.dataset), milestone=milestone, **report)
                    with (args.output / 'validation.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, record)
                    if milestone:
                        _json_write(args.output / f'validation_{step}.json', record)
                        f1 = report['predicted']['sequence_macro']['f1_10cm']['mean']
                        if f1 is not None and (best_pred is None or f1 > best_pred):
                            best_pred, improved_pred = f1, True
                        if detector_active and f1 is not None and (best_joint_pred is None or f1 > best_joint_pred):
                            best_joint_pred, improved_joint_pred = f1, True
                        if report_parts:
                            recall = report['predicted']['body_parts']['priority_recall_10cm']
                            if recall is not None and (best_priority_recall is None or recall > best_priority_recall):
                                best_priority_recall, improved_parts = recall, True
                            count_mae = report['predicted']['body_parts']['part_count_mae']
                            if count_mae is not None and (best_part_count is None or count_mae < best_part_count):
                                best_part_count, improved_count = count_mae, True
                    if milestone or not args.milestone_validation_every:
                        median = report['oracle']['median_m']
                        if median is not None and (best is None or median < best):
                            best, improved = median, True
                if do_eval or step == first_update or step % args.save_every == 0:
                    local_rng = _rng_snapshot()
                    rng_states = [local_rng]
                    if distributed:
                        rng_states = [None] * world if rank == 0 else None
                        dist.gather_object(local_rng, rng_states, dst=0)
                    if rank == 0:
                        state = dict(protocol=PROTOCOL, identity=identity, step=step, schedule_steps=schedule_steps,
                                     model=model.state_dict(), optimizer=optimizer.state_dict(), sampler=sampler.state_dict(),
                                     rng=rng_states[0], best=best, best_pred=best_pred, initialized_from=initialized_from)
                        if distributed:
                            state['rank_rng_states'] = rng_states
                        if loss_migration:
                            state['loss_migration'] = loss_migration
                        if has_detector_backup:
                            state['detector_model'] = detector.state_dict()
                        if joint:
                            state['best_joint_pred'] = best_joint_pred
                        if report_parts:
                            state['best_priority_recall_10cm'] = best_priority_recall
                            state['best_part_count_mae'] = best_part_count
                        if milestone:
                            _atomic_torch_save(state, args.output / f'milestone_{step}.pt')
                        if improved_pred:
                            _atomic_torch_save(state, args.output / 'best_pred_f1_10cm.pt')
                        if improved_joint_pred:
                            _atomic_torch_save(state, args.output / 'best_joint_pred_f1_10cm.pt')
                        if improved_parts:
                            _atomic_torch_save(state, args.output / 'best_pred_part_recall_10cm.pt')
                        if improved_count:
                            _atomic_torch_save(state, args.output / 'best_pred_part_count_mae.pt')
                        if improved:
                            _atomic_torch_save(state, args.output / 'best_oracle.pt')
                        if has_detector_backup:
                            det_state = detector_meta | {
                                'model_state_dict': detector.state_dict(),
                                'finetuned_from_rd_angle_step': step,
                            }
                            _atomic_torch_save(det_state, args.output / 'detector_finetuned_last.pt')
                            if improved_pred:
                                _atomic_torch_save(det_state, args.output / 'detector_finetuned_best_pred.pt')
                            if improved_joint_pred:
                                _atomic_torch_save(det_state, args.output / 'detector_finetuned_best_joint.pt')
                        _atomic_torch_save(state, args.output / 'last.pt')
                    if distributed:
                        dist.barrier()
                if step >= args.steps:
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
