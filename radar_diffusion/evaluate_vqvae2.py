"""Measure paired radar reconstruction from real latents and V5 count budgets."""

import argparse
from collections import defaultdict
from functools import partial
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .count_tiers import TierPolicy, parse_budget_aug
from .data_v5 import RadarClipDataset, collate_clips
from .evaluate_v5 import cohort_indices, summarize, temporal_rows, to_device
from .metrics import evaluate_cloud_pair, reference_distribution_standard
from .train import cache_manifest, load_checkpoint_file, resolve_device
from .vqvae2 import RadarVQVAE2, RadarVQVAEConfig
from .xyzv_metrics import evaluate_xyzv_pair


PROTOCOL = 'radar_vqvae2_reconstruction_v1'


def codec_dataset(cache, split, config, *, seed, voxel_m, stride, preload, memory_sequences,
                  budget_aug=None):
    if isinstance(budget_aug, str):
        budget_aug = parse_budget_aug(budget_aug, config.count_levels)
    return RadarClipDataset(cache, split, frames=config.clip_frames, context_frames=config.context_frames,
        policy=TierPolicy(config.count_levels, config.tier_boundaries), seed=seed, voxel_m=voxel_m,
        stride=stride, preload=preload, memory_sequences=memory_sequences,
        budget_aug=budget_aug, include_velocity=bool(config.doppler_weight))


def _codebook_metrics(hits):
    total = int(hits.sum())
    used = int(torch.count_nonzero(hits))
    probabilities = hits[hits > 0].double() / total if total else None
    return dict(assignments=total, used=used, unused=len(hits) - used, usage=used / len(hits),
                perplexity=float((-probabilities.xlogy(probabilities).sum()).exp()) if total else None)


@torch.inference_mode()
def evaluate_reconstruction(model, dataset, indices, device, batch_size, *,
                            output_budget=None, encode_nominal=False):
    model.eval()

    def collate(batch_indices):
        items = ([dataset[i] for i in batch_indices] if output_budget is None else
                 [dataset.clip_at_budget(i, output_budget) for i in batch_indices])
        target = collate_clips(items)
        source = collate_clips([dataset[i] for i in batch_indices]) if encode_nominal else None
        return target, source

    loader = DataLoader(indices, batch_size=batch_size, collate_fn=collate,
                        generator=torch.Generator().manual_seed(0))
    scale = model.config.xyz_scale
    position = dataset.index.get('radar_position_m', [0, 0, 2.1])
    pairs = ('reconstruction_vs_canonical', 'canonical_vs_raw', 'reconstruction_vs_raw')
    spatial = {name: [] for name in pairs}
    temporal = {name: [] for name in pairs}
    xyzv_rows = []
    doppler_enabled = bool(model.config.doppler_weight)
    velocity_generator = torch.Generator().manual_seed(0)
    by_budget = defaultdict(list)
    hits = {name: torch.zeros(len(book.embedding), dtype=torch.long)
            for name, book in (('top', model.top_book), ('bottom', model.bottom_book)) if book is not None}
    loss_sums = defaultdict(float)
    nonempty_frames = 0
    empty_frames = 0
    reconstructed_count = raw_count = absolute_count_error = 0
    for batch, source in loader:
        device_batch = to_device(batch, device)
        valid = batch['mask'].any(-1)
        nonempty = int(valid.sum())
        nonempty_frames += nonempty
        empty_frames += valid.numel() - nonempty
        if source is None:
            result = model(device_batch)
            for name, loss in result['losses'].items():
                loss_sums[name] += float(loss) * nonempty
            for name in hits:
                codes = result[f'i_{name}'].cpu().flatten()
                hits[name] += torch.bincount(codes[codes >= 0], minlength=len(hits[name]))
            points, mask = result['points'], result['mask']
            doppler_logits = result.get('doppler_logits')
        else:
            source = to_device(source, device)
            latent = model.encode_latent(source)
            points, mask, *extras = model.decode_latent(
                latent, device_batch, device_batch['mask'].any(-1),
                output_size=batch['points'].shape[-2], return_doppler=doppler_enabled)
            doppler_logits = extras[0] if extras else None
        points, mask = points.cpu(), mask.cpu()
        velocity = (model.doppler_velocity(doppler_logits.cpu(), mask, generator=velocity_generator)
                    if doppler_enabled else None)
        counts = mask.sum(-1)
        reconstructed_count += int(counts.sum())
        raw_count += int(batch['raw_counts'].sum())
        absolute_count_error += int((counts - batch['raw_counts']).abs().sum())
        for clip, sequence in enumerate(batch['sequence']):
            radar_position = dataset.index['sequences'][sequence].get('radar_position_m', position)
            center = batch['center'][clip]
            reconstructed = [xyz[m] * scale + th for xyz, m, th in zip(points[clip], mask[clip], center, strict=True)]
            canonical = [xyz[m] * scale + th for xyz, m, th in zip(batch['points'][clip], batch['mask'][clip],
                                                               center, strict=True)]
            if velocity is not None:
                anchors = batch['surface_features'][clip, ..., :3] * scale + center[:, None]
                for i, (estimate, reference) in enumerate(zip(reconstructed, canonical, strict=True)):
                    row = evaluate_xyzv_pair(estimate, velocity[clip, i, mask[clip, i]], reference,
                        batch['velocity'][clip, i, batch['mask'][clip, i]], anchors[i], radar_position,
                        include_groups=False)
                    row['sequence'] = sequence
                    xyzv_rows.append(row)
            raw = [xyz * scale + th for xyz, th in zip(batch['raw_points'][clip], center, strict=True)]
            comparisons = zip(pairs, ((reconstructed, canonical), (canonical, raw), (reconstructed, raw)), strict=True)
            clip_start = int(batch['frame_index'][clip, 0])
            for name, (left, right) in comparisons:
                for estimate, reference in zip(left, right, strict=True):
                    row = evaluate_cloud_pair(estimate, reference, radar_position)
                    row['sequence'] = sequence
                    spatial[name].append(row)
                    if name == 'reconstruction_vs_canonical':
                        by_budget[int(batch['budget'][clip])].append(row)
                temporal[name].extend(temporal_rows([x.numpy() for x in left], [x.numpy() for x in right],
                    batch['timestamps'][clip].numpy(), sequence, clip_start, 0))
    frames = nonempty_frames + empty_frames
    count_vs_raw = dict(reconstruction_mean=reconstructed_count / frames, raw_mean=raw_count / frames,
                        mae=absolute_count_error / frames) if frames else None
    report = dict(protocol=PROTOCOL, clips=len(indices), nonempty_frames=nonempty_frames, empty_frames=empty_frames,
        latent_mode=model.config.latent_mode,
        reference_distribution_standard=reference_distribution_standard(),
        count_vs_raw=count_vs_raw,
        losses=None if encode_nominal else {
            name: total / nonempty_frames if nonempty_frames else None for name, total in loss_sums.items()},
        spatial={name: summarize(rows) for name, rows in spatial.items()},
        temporal={name: summarize(rows, temporal=True) for name, rows in temporal.items()},
        reconstruction_by_budget={str(budget): summarize(rows) for budget, rows in sorted(by_budget.items())},
        codebooks={name: _codebook_metrics(counts) for name, counts in hits.items()}
        if hits and not encode_nominal else None)
    if doppler_enabled:
        xyzv_keys = tuple(key for key in xyzv_rows[0] if key != 'sequence') if xyzv_rows else ()
        report['xyzv'] = dict(doppler_step_mps=model.config.doppler_step_mps, sample_seed=0,
                              reconstruction_vs_canonical=summarize(xyzv_rows, metric_keys=xyzv_keys))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--max-clips', type=int, default=128, help='0 evaluates the entire split')
    parser.add_argument('--budget-pair', metavar='SOURCE:TARGET',
                        help='Compare nominal, target-tier and cross-tier reconstructions on the same nominal cohort')
    parser.add_argument('--seed', type=int, default=20261116)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--preload-data', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    if args.max_clips < 0 or args.batch_size < 1:
        parser.error('--max-clips must be nonnegative and --batch-size must be positive')
    checkpoint = load_checkpoint_file(args.checkpoint)
    index = json.loads((args.cache / 'index.json').read_text(encoding='utf-8'))
    if (checkpoint.get('protocol') != PROTOCOL
            or checkpoint['identity']['cache_fingerprint'] != cache_manifest(args.cache, index)['fingerprint']):
        raise ValueError('checkpoint must be a Stage A codec run from the same cache')
    device = resolve_device(args.device)
    config = RadarVQVAEConfig.from_checkpoint(checkpoint['identity']['model'])
    model = RadarVQVAE2(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    data = checkpoint['identity']['data']
    dataset = codec_dataset(args.cache, args.split, config, seed=data['seed'], voxel_m=data['voxel_m'],
        stride=config.clip_frames, preload=args.preload_data, memory_sequences=data['memory_sequences'])
    if not len(dataset):
        raise ValueError('no continuous clips available in the requested split')
    candidates = None
    if args.budget_pair is not None:
        if args.budget_pair.count(':') != 1 or ',' in args.budget_pair:
            parser.error('--budget-pair requires one SOURCE:TARGET pair')
        try:
            ((source_budget, target_budget, _),) = parse_budget_aug(args.budget_pair, config.count_levels)
        except ValueError as error:
            parser.error(str(error))
        candidates = [i for i, budget in enumerate(dataset.default_budgets) if budget == source_budget]
        if not candidates:
            raise ValueError(f'no clips with nominal budget {source_budget} in the requested split')
    indices = cohort_indices(dataset, args.max_clips, args.seed, candidates=candidates)
    evaluate = partial(evaluate_reconstruction, model, dataset, indices, device, args.batch_size)
    report = evaluate()
    if candidates is not None:
        report['budget_pair'] = dict(source_budget=source_budget, target_budget=target_budget,
            target_latent=evaluate(output_budget=target_budget),
            nominal_latent=evaluate(output_budget=target_budget, encode_nominal=True))
    report.update(step=checkpoint['step'], split=args.split, cohort_seed=args.seed, cohort_indices=indices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Reconstruction report saved to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
