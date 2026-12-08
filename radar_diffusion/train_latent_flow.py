"""Train Stage 2 from simulated XYZV or soft RD maps and measured radar clips."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data_v5 import collate_clips
from .evaluate_v5 import cohort_indices, summarize, to_device
from .evaluate_vqvae2 import PROTOCOL as CODEC_PROTOCOL, codec_dataset
from .fmcw import RANGE_STEP, SLOW, VELOCITY_STEP
from .latent_flow import LatentFlow, PairedClips, _file_hash, source_conditions
from .metrics import evaluate_cloud_pair
from .prepare import _outside_source
from .rd_init import PairedRDClips, RD_DOPPLER_BINS, RD_RANGE_BINS, RD_ZERO_DOPPLER, backproject_gt_rd
from .sampling import FullEpochBatchSampler
from .train import (_atomic_torch_save, _restore_rng, _rng_snapshot, _write_json_line,
                    cache_manifest, load_checkpoint_file, resolve_device, seed_everything)
from .vqvae2 import RadarVQVAE2, RadarVQVAEConfig
from .xyzv_metrics import evaluate_xyzv_pair


PROTOCOL = 'radar_xyzv_latent_flow_v1'


def _flow_inputs(codec, flow, batch):
    if flow.source_kind == 'rd_2d':
        with torch.no_grad():
            tokens = codec.condition(batch)
        source, context, count, presence = flow.rd_conditions(batch['rd_probability'], tokens.mean(-2))
    else:
        source, smpl, tokens = source_conditions(codec, batch, source_encoder=flow.source_encoder,
                                                return_tokens=True)
        context, count, presence = flow.conditions(source, batch['rf_xyzv'], batch['rf_mask'], smpl)
    memory = flow.smpl_memory(tokens) if flow.smpl_attention is not None else None
    return source, context, count, presence, memory


@torch.no_grad()
def _rd_probabilities(detector, batch):
    from .evaluate_rd_angle import DETECTOR_KEYS

    conditions = {key: batch[key] for key in DETECTOR_KEYS if key in batch}
    # Use the entire soft map. The detector receives only inference-time conditions.
    maps = []
    for start in range(0, len(conditions['rd_init']), 8):
        chunk = {key: value[start:start + 8] for key, value in conditions.items()}
        maps.append(detector(chunk)['logits'].float().sigmoid())
    return torch.cat(maps)


def losses(codec, flow, batch, joint_steps):
    presence = batch['mask'].any(-1)
    with torch.no_grad():
        target = codec.encode_latent(batch)
    source, context, count_logits, presence_logits, memory = _flow_inputs(codec, flow, batch)
    anchor = source.detach().masked_fill(~presence[..., None], 0)
    levels = batch['budget'].new_tensor(codec.config.count_levels)
    tier = torch.searchsorted(levels, batch['budget'])
    t = torch.rand(len(target), device=target.device)
    velocity = target - anchor
    latent = anchor.lerp(target, t[:, None, None])
    predicted = flow(latent, t, context, tier, presence, smpl_memory=memory)
    fm = (predicted - velocity).square().mean(-1).sum() / presence.sum().clamp_min(1)
    nonempty = presence.any(-1)
    count = (F.cross_entropy(count_logits, batch['tier'], reduction='none') * nonempty).sum()
    count = count / nonempty.sum().clamp_min(1)
    frame = F.binary_cross_entropy_with_logits(presence_logits, presence.float())
    result = dict(flow=fm, count=count, presence=frame)
    total = fm + .1 * (count + frame)
    if flow.source_encoder is not None:
        paired = presence if flow.source_kind == 'rd_2d' else presence & batch['rf_mask'].any(-1)
        error = (source - target).square().mean(-1)
        source_mse = (error * paired).sum() / paired.sum().clamp_min(1)
        result['source_latent_mse'] = source_mse
        total = total + source_mse
    if joint_steps and bool(presence.any()):
        endpoint = flow.integrate(source, context, tier, presence, joint_steps, smpl_memory=memory)
        xyz, mask, doppler = codec.decode_latent(
            endpoint, batch, presence, output_size=batch['points'].shape[-2], return_doppler=True)
        spatial = codec._reconstruction_losses(
            xyz, mask, batch['points'], batch['mask'], presence, batch['surface_features'][..., :3])
        v = codec._doppler_nll(doppler, xyz, mask, batch['points'], batch['mask'], presence, batch['velocity'])
        c = codec.config
        reconstruction = spatial['chamfer'] + c.centroid_weight * spatial['centroid'] + c.density_weight * spatial['density']
        result.update(reconstruction=reconstruction, doppler_nll=v)
        total = total + reconstruction + c.doppler_weight * v
    result['loss'] = total
    return result


def _rd_projection_metrics(points, velocity, gt, radar):
    generated = backproject_gt_rd(torch.cat((points, velocity[:, None]), dim=-1).numpy(), radar)['cells']
    measured = np.flatnonzero(gt.numpy().reshape(-1) > 0)
    return _rd_cell_metrics(generated, measured) | _rd_range_row_metrics(points, measured, radar)


def _rd_cell_metrics(generated, measured):
    intersection = np.intersect1d(generated, measured, assume_unique=True)
    total = len(generated) + len(measured)
    fast = np.abs((measured % RD_DOPPLER_BINS - RD_ZERO_DOPPLER) * VELOCITY_STEP) >= 1.
    fast_count = int(fast.sum())
    fast_hits = int(np.isin(measured[fast], intersection).sum())
    g = np.bincount(generated.astype(np.int64) % RD_DOPPLER_BINS, minlength=RD_DOPPLER_BINS)
    r = np.bincount(measured % RD_DOPPLER_BINS, minlength=RD_DOPPLER_BINS)
    tv = None if not total else 1.
    if len(generated) and len(measured):
        tv = float(.5 * np.abs(g / len(generated) - r / len(measured)).sum())
    return dict(rd_exact_f1=2. * len(intersection) / total if total else None,
                rd_fast_recall=fast_hits / fast_count if fast_count else None, rd_doppler_mass_tv=tv)


def _rd_range_row_metrics(points, measured_cells, radar):
    """Range-row agreement per point, independent of any velocity.

    Reading a Doppler bin from the RD map for a generated point only needs its range row,
    so the +-1 recall is the coverage upper bound of a post-hoc RD Doppler assignment.
    Out-of-grid points are counted as misses rather than dropped.
    """
    measured = np.asarray(measured_cells, dtype=np.int64) // RD_DOPPLER_BINS
    measured_rows = np.zeros(RD_RANGE_BINS, dtype=bool)
    if len(measured):
        measured_rows[np.unique(measured)] = True
    result = dict(rd_range_row_recall_0=None, rd_range_row_recall_1=None, rd_range_row_measured_recall_1=None)
    if not measured_rows.any():
        return result
    generated_rows = np.zeros(RD_RANGE_BINS, dtype=bool)
    if len(points):
        delta = points.detach().double().numpy() - np.asarray(radar, dtype=np.float64).reshape(3)
        rows = np.rint(np.linalg.norm(delta, axis=-1) / RANGE_STEP).astype(np.int64)
        in_grid = (rows >= 0) & (rows < RD_RANGE_BINS)
        safe = np.clip(rows, 0, RD_RANGE_BINS - 1)
        result['rd_range_row_recall_0'] = float((in_grid & measured_rows[safe]).mean())
        result['rd_range_row_recall_1'] = float((in_grid & _adjacent(measured_rows)[safe]).mean())
        generated_rows[np.unique(rows[in_grid])] = True
    result['rd_range_row_measured_recall_1'] = float(
        _adjacent(generated_rows)[np.flatnonzero(measured_rows)].mean())
    return result


def _adjacent(rows):
    out = rows.copy()
    out[1:] |= rows[:-1]
    out[:-1] |= rows[1:]
    return out


@torch.inference_mode()
def validate(codec, flow, loader, device, steps, seed, position, *, sequences=None, detector=None,
             rd_velocity_comparison=None, sampling_grid_comparison=None, offbody_report=None):
    if rd_velocity_comparison is not None and detector is None:
        raise ValueError('Doppler assignment comparison requires a Stage 1 RD detector')
    flow.eval()
    generator = torch.Generator().manual_seed(seed)
    anchor_generator = torch.Generator().manual_seed(seed)
    rows = []
    scale = codec.config.xyz_scale
    bins = (torch.arange(SLOW) - SLOW // 2) * codec.config.doppler_step_mps
    angle_scorer = rd_velocity_comparison.angle_scorer if rd_velocity_comparison is not None else None
    for raw in loader:
        batch = to_device(raw, device)
        if detector is not None:
            batch['rd_probability'] = _rd_probabilities(detector, batch)
        if rd_velocity_comparison is not None:
            rd_probability = batch['rd_probability'].cpu().numpy()
        if angle_scorer is not None:
            directions = angle_scorer.prepare(batch)
        anchor, context, count_logits, presence_logits, memory = _flow_inputs(codec, flow, batch)
        tier = count_logits.argmax(-1)
        presence = presence_logits >= 0
        budget = tier.new_tensor(codec.config.count_levels)[tier]
        endpoint = flow.integrate(anchor, context, tier, presence, steps, smpl_memory=memory)
        xyz, mask, doppler = codec.decode_latent(endpoint, batch | {'budget': budget}, presence,
                                                output_size=int(budget.max()), return_doppler=True)
        xyz, mask = xyz.cpu(), mask.cpu()
        doppler = doppler.cpu()
        velocity = codec.doppler_velocity(doppler, mask, generator=generator)
        if detector is not None:
            base_xyz, base_mask, base_doppler = codec.decode_latent(
                anchor, batch | {'budget': budget}, presence, output_size=int(budget.max()), return_doppler=True)
            base_xyz, base_mask = base_xyz.cpu(), base_mask.cpu()
            base_v = codec.doppler_velocity(base_doppler.cpu(), base_mask, generator=anchor_generator)
        for b, seq in enumerate(raw['sequence']):
            radar_position = (raw['radar_origin'][b].numpy() if detector is not None else
                              (sequences or {}).get(seq, {}).get('radar_position_m', position))
            for f, center in enumerate(raw['center'][b]):
                valid, ref_mask = mask[b, f], raw['mask'][b, f]
                points = xyz[b, f, valid] * scale + center
                reference = raw['raw_points'][b][f] * scale + center
                canonical = raw['points'][b, f, ref_mask] * scale + center
                anchors = raw['surface_features'][b, f, :, :3] * scale + center
                v, ref_v = velocity[b, f, valid], raw['velocity'][b, f, ref_mask]
                if offbody_report is not None:
                    offbody_frame = offbody_report.prepare_frame(seq, int(raw['frame_index'][b, f]), radar_position)
                    offbody_report.add_prediction(offbody_frame, points.numpy(), v.numpy())
                metrics = evaluate_xyzv_pair(points, v, canonical, ref_v, anchors, radar_position, include_groups=False)
                geo = evaluate_cloud_pair(points, reference, radar_position)
                metrics.update({k: geo[k] for k in ('f1_5cm', 'f1_10cm', 'chamfer_m', 'voxel_mass_tv_10cm')})
                if sampling_grid_comparison is not None:
                    sampling_grid_comparison.add(
                        points.numpy(), reference, radar_position, sequence=seq,
                        frame=int(raw['frame_index'][b, f]), original_metrics=geo)
                if detector is not None:
                    metrics.update(_rd_projection_metrics(points, v, raw['rd_gt'][b, f], radar_position))
                    keep = base_mask[b, f]
                    starting_points = base_xyz[b, f, keep] * scale + center
                    starting_geo = evaluate_cloud_pair(starting_points, reference, radar_position)
                    starting_rd = _rd_projection_metrics(starting_points, base_v[b, f, keep],
                                                         raw['rd_gt'][b, f], radar_position)
                    metrics.update({f'anchor_{k}': starting_geo[k] for k in ('f1_10cm', 'chamfer_m')})
                    metrics.update({f'anchor_{k}': value for k, value in starting_rd.items()})
                if rd_velocity_comparison is not None:
                    surface = raw['surface_features'][b, f]
                    world_velocity = (surface[:, 18:21].numpy()
                                      if raw['surface_velocity_valid'][b, f] else None)
                    probability, score = ((rd_probability[b, f], None) if angle_scorer is None
                                          else angle_scorer.frame(directions, b, f))
                    rd_velocity_comparison.add(
                        sequence=seq, points=points.numpy(), ae_velocity=v.numpy(), reference=reference.numpy(),
                        reference_velocity=raw['raw_velocity'][b][f].numpy(), anchors=anchors.numpy(),
                        surface_velocity=world_velocity, radar=radar_position,
                        probability=probability, rd_gt=raw['rd_gt'][b, f].numpy(), angle_mass=score)
                metrics.update(sequence=seq, count_abs_error=abs(len(points) - len(reference)),
                               presence_match=int(bool(len(points)) == bool(len(reference))),
                               generated_fast_fraction=float((v.abs() >= 1.).float().mean()) if len(v) else None,
                               reference_fast_fraction=float((ref_v.abs() >= 1.).float().mean()) if len(ref_v) else None,
                               fast_gt_xyz_coverage_5cm=None, fast_same_sign_probability_5cm=None)
                fast = ref_v.abs() >= 1.
                if bool(fast.any()):
                    metrics['fast_gt_xyz_coverage_5cm'] = 0.
                    if len(points):
                        distance, nearest = torch.cdist(canonical[fast], points).min(-1)
                        close = distance <= .05
                        metrics['fast_gt_xyz_coverage_5cm'] = float(close.float().mean())
                        if bool(close.any()):
                            probability = doppler[b, f, valid][nearest[close]].float().softmax(-1)
                            same_sign = ref_v[fast][close, None] * bins[None, :] > 0.
                            metrics['fast_same_sign_probability_5cm'] = float(
                                (probability * same_sign * (bins.abs() >= 1.)).sum(-1).mean())
                rows.append(metrics)
    keys = tuple(key for key in rows[0] if key != 'sequence')
    return summarize(rows, metric_keys=keys)


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'codec', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    for key in ('rf-root', 'rd-cache', 'detector'):
        parser.add_argument(f'--{key}', type=Path)
    parser.add_argument('--stage', choices=('flow', 'finetune'), default='flow')
    parser.add_argument('--source-encoder', choices=('ptv2', 'frozen_ae', 'rd_2d'), default='ptv2')
    parser.add_argument('--smpl-conditioning', choices=('pooled', 'cross_attention'), default='pooled',
                        help='optionally let the flow field attend to the original SMPL tokens')
    parser.add_argument('--steps', type=int, required=True, help='total batches in this stage')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--allow-partial-rf', action='store_true', help='permit incomplete exports for smoke runs')
    parser.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--stage-a-budget-aug', action=argparse.BooleanOptionalAction, default=True,
                        help='inherit point-budget augmentation from the Stage A checkpoint')
    parser.add_argument('--milestone-validation-every', type=int, default=0,
                        help='save and evaluate a separate checkpoint at this stage-step interval')
    parser.add_argument('--milestone-validation-fraction', type=float, default=.5)
    parser.add_argument('--milestone-validation-epochs', type=float, default=0.,
                        help='Run the large validation every N epochs instead of every N steps')
    parser.add_argument('--stop-after-plateau', type=int, default=0,
                        help='Stop after this many consecutive large validations without improvement (0 disables)')
    parser.add_argument('--plateau-metric', choices=('chamfer_m', 'f1_10cm'), default='chamfer_m',
                        help='Large-validation metric that defines improvement for --stop-after-plateau')
    parser.add_argument('--plateau-min-delta', type=float, default=0.,
                        help='Minimum large-validation improvement that counts as progress')
    for key, default in dict(batch_size=32, width=256, heads=8, depth=4, joint_steps=2, val_steps=8,
                             validation_clips=32, eval_every=1000, save_every=1000, log_every=50,
                             seed=1234, validation_seed=20261116).items():
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=default)
    for key in ('lr', 'min-lr', 'decoder-lr'):
        parser.add_argument(f'--{key}', type=float)
    args = parser.parse_args(argv)
    if args.source_encoder == 'rd_2d':
        if args.rd_cache is None or args.detector is None or args.rf_root is not None:
            parser.error('rd_2d requires --rd-cache and --detector')
        if not args.preload_data and args.steps > 100:
            parser.error('Long RD runs require --preload-data')
    elif args.rf_root is None or args.rd_cache is not None or args.detector is not None:
        parser.error('The point-cloud source requires --rf-root')
    joint = args.stage == 'finetune'
    for key, default in dict(lr=2e-5 if joint else 2e-4, min_lr=2e-6 if joint else 2e-5,
                             decoder_lr=2e-6 if joint else 0.).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if (min(args.steps, args.batch_size, args.width, args.heads, args.depth, args.joint_steps,
            args.val_steps, args.validation_clips, args.eval_every, args.save_every, args.log_every) < 1
            or args.milestone_validation_every < 0 or not 0 < args.milestone_validation_fraction <= 1
            or args.milestone_validation_epochs < 0 or args.stop_after_plateau < 0 or args.plateau_min_delta < 0
            or args.width % args.heads or not all(math.isfinite(x) for x in (args.lr, args.min_lr, args.decoder_lr))
            or not 0 < args.min_lr <= args.lr or not 0 <= args.decoder_lr <= args.lr
            or joint != bool(args.decoder_lr)):
        parser.error('Invalid stage, dimensions, intervals or learning rates')
    if joint and args.resume is None:
        parser.error('Finetuning requires a completed flow checkpoint')
    return args


def main(argv=None):
    args = _arguments(argv)
    for source_root in (args.cache, args.rd_cache, args.rf_root, args.codec, args.detector):
        if source_root is not None:
            _outside_source(source_root, args.output)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    codec_hash = _file_hash(args.codec)
    source = load_checkpoint_file(args.codec)
    if source.get('protocol') != CODEC_PROTOCOL:
        raise ValueError('Expected a Stage A codec checkpoint')
    config = RadarVQVAEConfig.from_checkpoint(source['identity']['model'])
    if config.latent_mode != 'continuous_vector' or not config.doppler_weight:
        raise ValueError('Stage 2 requires a continuous-vector XYZV codec')
    budget_aug = (source['identity'].get('data', {}).get('budget_aug')
                  if args.stage_a_budget_aug else None)
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    fingerprint = cache_manifest(args.cache, index)['fingerprint']
    if fingerprint != source['identity']['cache_fingerprint']:
        raise ValueError('The paired dataset must use the Stage A training cache')
    codec = RadarVQVAE2(config).to(device).eval().requires_grad_(False)
    codec.load_state_dict(source['model_state_dict'])
    del source
    joint = args.stage == 'finetune'
    codec.decoder.requires_grad_(joint)
    flow_settings = dict(width=args.width, heads=args.heads, depth=args.depth)
    if args.smpl_conditioning == 'cross_attention':
        flow_settings['smpl_conditioning'] = args.smpl_conditioning
    flow = LatentFlow(config, **flow_settings, source_encoder=args.source_encoder).to(device)
    if args.source_encoder in ('ptv2', 'rd_2d'):
        # The old identity is kept byte-for-byte compatible with frozen_ae checkpoints.
        flow_settings['source_encoder'] = args.source_encoder
    train_clips = codec_dataset(
        args.cache, 'train', config, seed=args.seed, voxel_m=.1, stride=1,
        preload=args.preload_data, memory_sequences=8, budget_aug=budget_aug)
    val_clips = codec_dataset(
        args.cache, 'val', config, seed=args.seed, voxel_m=.1, stride=config.clip_frames,
        preload=args.preload_data, memory_sequences=8, budget_aug=None)
    detector = None
    if args.source_encoder == 'rd_2d':
        from .evaluate_rd_angle import check_sources, load_detector

        detector, rd_config, rd_identity = load_detector(args.detector, device)
        if (rd_identity['cache_fingerprint'] != fingerprint or rd_config.clip_frames != config.clip_frames
                or rd_config.context_frames != config.context_frames or rd_config.window != config.window):
            raise ValueError('RD detector and Stage A must share their training cache and clip layout')
        train = PairedRDClips(train_clips, args.rd_cache, preload=args.preload_data)
        val = PairedRDClips(val_clips, args.rd_cache, preload=args.preload_data)
        check_sources(train, rd_identity, 'train')
        check_sources(val, rd_identity, 'val')
        input_identity = dict(detector=_file_hash(args.detector), train_rd=train.identities, val_rd=val.identities)
    else:
        train = PairedClips(train_clips, args.rf_root, allow_partial=args.allow_partial_rf)
        val = PairedClips(val_clips, args.rf_root, allow_partial=args.allow_partial_rf)
        input_identity = dict(train_rf=train.identities, val_rf=val.identities)
    validation_ids = cohort_indices(val, min(args.validation_clips, len(val)), args.validation_seed)
    validation = torch.utils.data.Subset(val, validation_ids)
    identity = dict(codec=codec_hash, cache=fingerprint, budget_aug=budget_aug,
                    flow=flow_settings, batch_size=args.batch_size, seed=args.seed,
                    validation_ids=validation_ids, validation_seed=args.validation_seed, val_steps=args.val_steps,
                    **input_identity)
    schedule = dict(steps=args.steps, decay_steps=args.steps, lr=args.lr, min_lr=args.min_lr, decoder_lr=args.decoder_lr,
                    joint_steps=args.joint_steps if joint else 0)
    sampler = FullEpochBatchSampler(len(train), args.batch_size, args.seed)
    loader = DataLoader(train, batch_sampler=sampler, collate_fn=collate_clips,
                        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate_clips,
                            generator=torch.Generator().manual_seed(args.validation_seed))
    milestone_every = args.milestone_validation_every
    if args.milestone_validation_epochs > 0:
        milestone_every = max(1, round(args.milestone_validation_epochs * sampler.batches_per_epoch))
    plateau_best, plateau_stale = None, 0
    if milestone_every:
        fraction = args.milestone_validation_fraction
        limit = 0 if fraction == 1 else math.ceil(len(val) * fraction)
        milestone_ids = cohort_indices(val, limit, args.validation_seed)
        milestone_loader = DataLoader(torch.utils.data.Subset(val, milestone_ids),
                                      batch_size=min(args.batch_size, 8),
                                      collate_fn=collate_clips,
                                      generator=torch.Generator().manual_seed(args.validation_seed))
    groups = [{'params': list(flow.parameters()), 'lr': args.lr}]
    if joint:
        groups.append({'params': list(codec.decoder.parameters()), 'lr': args.decoder_lr})
    optimizer = torch.optim.AdamW(groups)
    latest = args.output / 'last.pt'
    counters = dict(step=0, phase_step=0)
    if args.resume:
        saved = load_checkpoint_file(args.resume)
        if saved.get('protocol') != PROTOCOL or saved['identity'] != identity:
            raise ValueError('Resume requires the same codec, source inputs, encoder, and validation cohort')
        same_phase = saved['stage'] == args.stage
        if same_phase:
            old_schedule = saved['schedule']
            schedule['decay_steps'] = old_schedule['decay_steps']
            if (args.steps < old_schedule['steps']
                    or schedule != old_schedule | {'steps': args.steps}):
                raise ValueError('When resuming a stage, keep its settings and only extend --steps')
        if not same_phase and not (joint and saved['stage'] == 'flow'
                                   and saved['phase_step'] == saved['schedule']['steps']):
            raise ValueError('Stage transitions require a completed flow checkpoint')
        flow.load_state_dict(saved['flow'])
        if saved['decoder'] is not None:
            codec.decoder.load_state_dict(saved['decoder'])
        if same_phase:
            optimizer.load_state_dict(saved['optimizer'])
        else:
            # Retain the trained flow's moments; the newly unfrozen decoder starts with fresh moments.
            optimizer = torch.optim.AdamW([groups[0]])
            optimizer.load_state_dict(saved['optimizer'])
            optimizer.add_param_group(groups[1])
        sampler.load_state_dict(saved['sampler'])
        _restore_rng(saved['rng'])
        counters.update(step=saved['step'], phase_step=saved['phase_step'] if same_phase else 0)
        del saved
    if args.output.exists() and any(args.output.iterdir()):
        if args.resume is None or args.resume.resolve() != latest.resolve():
            raise ValueError('Choose a new output directory or resume its last.pt')
    if counters['phase_step'] >= args.steps:
        raise ValueError('The requested stage is already complete')
    args.output.mkdir(parents=True, exist_ok=True)
    print(f'{args.stage} | source {args.source_encoder} | SMPL {args.smpl_conditioning} | paired train {len(train)} clips'
          f' | validation {len(validation)} clips', flush=True)
    with tqdm(total=args.steps, initial=counters['phase_step'], desc=f'XYZV {args.stage}', unit='step',
              dynamic_ncols=True, disable=None) as progress:
        while counters['phase_step'] < args.steps:
            for raw in loader:
                flow.train()
                batch = to_device(raw, device)
                if detector is not None:
                    batch['rd_probability'] = _rd_probabilities(detector, batch)
                decay_steps = schedule['decay_steps']
                fraction = min(1., counters['phase_step'] / max(decay_steps - 1, 1))
                lr = args.min_lr + .5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * fraction))
                optimizer.param_groups[0]['lr'] = lr
                if joint:
                    optimizer.param_groups[1]['lr'] = args.decoder_lr * lr / args.lr
                optimizer.zero_grad(set_to_none=True)
                values = losses(codec, flow, batch, schedule['joint_steps'])
                values['loss'].backward()
                torch.nn.utils.clip_grad_norm_([p for group in groups for p in group['params']], 1.,
                                                error_if_nonfinite=True)
                optimizer.step()
                sampler.advance()
                counters['step'] += 1
                counters['phase_step'] += 1
                step = counters['phase_step']
                done = step == args.steps
                milestone = milestone_every and (done or step % milestone_every == 0)
                if step == 1 or step % args.log_every == 0 or done:
                    stats = {key: float(value.detach()) for key, value in values.items()}
                    with (args.output / 'train.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(**counters, stage=args.stage, lr=lr, **stats))
                    progress.set_postfix({k: f'{v:.4f}' for k, v in stats.items() if k != 'loss'}, refresh=False)
                progress.update()
                if step % args.eval_every == 0 or done:
                    progress.set_description_str(f'XYZV {args.stage} validation')
                    report = validate(codec, flow, val_loader, device, args.val_steps, args.validation_seed,
                                      index.get('radar_position_m', [0, 0, 2.1]), sequences=index['sequences'],
                                      detector=detector)
                    with (args.output / 'validation.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(**counters, stage=args.stage,
                                                     velocity_reference='canonical', **report))
                    progress.set_description_str(f'XYZV {args.stage}')
                if step % args.save_every == 0 or done or milestone:
                    _atomic_torch_save(dict(
                        protocol=PROTOCOL, stage=args.stage, **counters, identity=identity, schedule=schedule,
                        flow=flow.state_dict(), decoder=codec.decoder.state_dict() if joint else None,
                        optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), rng=_rng_snapshot()), latest)
                if milestone:
                    archive = args.output / 'validation_milestones' / f'{step:06d}.pt'
                    archive.parent.mkdir(exist_ok=True)
                    os.link(latest, archive)
                    progress.set_description_str(f'XYZV {args.stage} large validation')
                    batches = tqdm(milestone_loader, desc='Milestone validation', unit='batch', leave=False, disable=None)
                    report = validate(codec, flow, batches, device, args.val_steps, args.validation_seed,
                                      index.get('radar_position_m', [0, 0, 2.1]), sequences=index['sequences'],
                                      detector=detector)
                    with (args.output / 'validation_milestones.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(**counters, stage=args.stage, split='val',
                                                     evaluated_clips=len(milestone_ids), available_clips=len(val),
                                                     fraction=fraction, checkpoint=str(archive),
                                                     velocity_reference='canonical', **report))
                    progress.set_description_str(f'XYZV {args.stage}')
                    score = report.get('overall', {}).get(args.plateau_metric, {}).get('mean')
                    if score is not None and (
                        plateau_best is None
                        or (score < plateau_best - args.plateau_min_delta if args.plateau_metric == 'chamfer_m'
                            else score > plateau_best + args.plateau_min_delta)
                    ):
                        plateau_best, plateau_stale = score, 0
                    else:
                        plateau_stale += 1
                    if args.stop_after_plateau and plateau_stale >= args.stop_after_plateau:
                        progress.write(
                            f'Plateau stop at step {step}: large-validation {args.plateau_metric} did not '
                            f'improve for {plateau_stale} consecutive large validations'
                        )
                        return 0
                if done:
                    return 0


if __name__ == '__main__':
    raise SystemExit(main())
