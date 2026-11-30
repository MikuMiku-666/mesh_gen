"""Train Stage 2 on paired simulated and measured radar XYZV clips."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data_v5 import collate_clips
from .evaluate_v5 import cohort_indices, summarize, to_device
from .evaluate_vqvae2 import PROTOCOL as CODEC_PROTOCOL, codec_dataset
from .fmcw import SLOW
from .latent_flow import LatentFlow, PairedClips, _file_hash, source_conditions
from .metrics import evaluate_cloud_pair
from .sampling import FullEpochBatchSampler
from .train import (_atomic_torch_save, _restore_rng, _rng_snapshot, _write_json_line,
                    cache_manifest, load_checkpoint_file, resolve_device, seed_everything)
from .vqvae2 import RadarVQVAE2, RadarVQVAEConfig
from .xyzv_metrics import evaluate_xyzv_pair


PROTOCOL = 'radar_xyzv_latent_flow_v1'


def _flow_inputs(codec, flow, batch):
    source, smpl, tokens = source_conditions(codec, batch, source_encoder=flow.source_encoder,
                                            return_tokens=True)
    context, count, presence = flow.conditions(source, batch['rf_xyzv'], batch['rf_mask'], smpl)
    memory = flow.smpl_memory(tokens) if flow.smpl_attention is not None else None
    return source, context, count, presence, memory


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
        paired = presence & batch['rf_mask'].any(-1)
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


@torch.inference_mode()
def validate(codec, flow, loader, device, steps, seed, position, *, sequences=None):
    flow.eval()
    generator = torch.Generator().manual_seed(seed)
    rows = []
    scale = codec.config.xyz_scale
    bins = (torch.arange(SLOW) - SLOW // 2) * codec.config.doppler_step_mps
    for raw in loader:
        batch = to_device(raw, device)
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
        for b, seq in enumerate(raw['sequence']):
            radar_position = (sequences or {}).get(seq, {}).get('radar_position_m', position)
            for f, center in enumerate(raw['center'][b]):
                valid, ref_mask = mask[b, f], raw['mask'][b, f]
                points = xyz[b, f, valid] * scale + center
                reference = raw['raw_points'][b][f] * scale + center
                canonical = raw['points'][b, f, ref_mask] * scale + center
                anchors = raw['surface_features'][b, f, :, :3] * scale + center
                v, ref_v = velocity[b, f, valid], raw['velocity'][b, f, ref_mask]
                metrics = evaluate_xyzv_pair(points, v, canonical, ref_v, anchors, radar_position, include_groups=False)
                geo = evaluate_cloud_pair(points, reference, radar_position)
                metrics.update({k: geo[k] for k in ('f1_5cm', 'f1_10cm', 'chamfer_m', 'voxel_mass_tv_10cm')})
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
    for key in ('cache', 'rf-root', 'codec', 'output'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--stage', choices=('flow', 'finetune'), default='flow')
    parser.add_argument('--source-encoder', choices=('ptv2', 'frozen_ae'), default='ptv2',
                        help='train a separate XYZV PTv2, or reproduce the old frozen XYZ source')
    parser.add_argument('--smpl-conditioning', choices=('pooled', 'cross_attention'), default='pooled',
                        help='optionally let the flow field attend to the original SMPL tokens')
    parser.add_argument('--steps', type=int, required=True, help='total batches in this stage')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--allow-partial-rf', action='store_true', help='permit incomplete exports for smoke runs')
    parser.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--stage-a-budget-aug', action=argparse.BooleanOptionalAction, default=True,
                        help='inherit point-budget augmentation from the Stage A checkpoint')
    for key, default in dict(batch_size=32, width=256, heads=8, depth=4, joint_steps=2, val_steps=8,
                             validation_clips=32, eval_every=1000, save_every=1000, log_every=50,
                             seed=1234, validation_seed=20261116).items():
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=default)
    for key in ('lr', 'min-lr', 'decoder-lr'):
        parser.add_argument(f'--{key}', type=float)
    args = parser.parse_args(argv)
    joint = args.stage == 'finetune'
    for key, default in dict(lr=2e-5 if joint else 2e-4, min_lr=2e-6 if joint else 2e-5,
                             decoder_lr=2e-6 if joint else 0.).items():
        if getattr(args, key) is None:
            setattr(args, key, default)
    if (min(args.steps, args.batch_size, args.width, args.heads, args.depth, args.joint_steps,
            args.val_steps, args.validation_clips, args.eval_every, args.save_every, args.log_every) < 1
            or args.width % args.heads or not all(math.isfinite(x) for x in (args.lr, args.min_lr, args.decoder_lr))
            or not 0 < args.min_lr <= args.lr or not 0 <= args.decoder_lr <= args.lr
            or joint != bool(args.decoder_lr)):
        parser.error('Invalid stage, dimensions, intervals or learning rates')
    if joint and args.resume is None:
        parser.error('Finetuning requires a completed flow checkpoint')
    return args


def main(argv=None):
    args = _arguments(argv)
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
    if args.source_encoder == 'ptv2':
        # The old identity is kept byte-for-byte compatible with frozen_ae checkpoints.
        flow_settings['source_encoder'] = args.source_encoder
    train = PairedClips(codec_dataset(
        args.cache, 'train', config, seed=args.seed, voxel_m=.1, stride=1,
        preload=args.preload_data, memory_sequences=8, budget_aug=budget_aug),
        args.rf_root, allow_partial=args.allow_partial_rf)
    val = PairedClips(codec_dataset(
        args.cache, 'val', config, seed=args.seed, voxel_m=.1, stride=config.clip_frames,
        preload=args.preload_data, memory_sequences=8, budget_aug=None),
        args.rf_root, allow_partial=args.allow_partial_rf)
    validation_ids = cohort_indices(val, min(args.validation_clips, len(val)), args.validation_seed)
    validation = torch.utils.data.Subset(val, validation_ids)
    identity = dict(codec=codec_hash, cache=fingerprint, budget_aug=budget_aug,
                    train_rf=train.identities, val_rf=val.identities,
                    flow=flow_settings, batch_size=args.batch_size, seed=args.seed,
                    validation_ids=validation_ids, validation_seed=args.validation_seed, val_steps=args.val_steps)
    schedule = dict(steps=args.steps, decay_steps=args.steps, lr=args.lr, min_lr=args.min_lr, decoder_lr=args.decoder_lr,
                    joint_steps=args.joint_steps if joint else 0)
    sampler = FullEpochBatchSampler(len(train), args.batch_size, args.seed)
    loader = DataLoader(train, batch_sampler=sampler, collate_fn=collate_clips,
                        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate_clips,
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
            raise ValueError('Resume requires the same codec, paired data, source encoder, and validation cohort')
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
                if step == 1 or step % args.log_every == 0 or done:
                    stats = {key: float(value.detach()) for key, value in values.items()}
                    with (args.output / 'train.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(**counters, stage=args.stage, lr=lr, **stats))
                    progress.set_postfix({k: f'{v:.4f}' for k, v in stats.items() if k != 'loss'}, refresh=False)
                progress.update()
                if step % args.eval_every == 0 or done:
                    progress.set_description_str(f'XYZV {args.stage} validation')
                    report = validate(codec, flow, val_loader, device, args.val_steps, args.validation_seed,
                                      index.get('radar_position_m', [0, 0, 2.1]), sequences=index['sequences'])
                    with (args.output / 'validation.jsonl').open('a', encoding='utf-8') as stream:
                        _write_json_line(stream, dict(**counters, stage=args.stage,
                                                     velocity_reference='canonical', **report))
                    progress.set_description_str(f'XYZV {args.stage}')
                if step % args.save_every == 0 or done:
                    _atomic_torch_save(dict(
                        protocol=PROTOCOL, stage=args.stage, **counters, identity=identity, schedule=schedule,
                        flow=flow.state_dict(), decoder=codec.decoder.state_dict() if joint else None,
                        optimizer=optimizer.state_dict(), sampler=sampler.state_dict(), rng=_rng_snapshot()), latest)
                if done:
                    return 0


if __name__ == '__main__':
    raise SystemExit(main())
