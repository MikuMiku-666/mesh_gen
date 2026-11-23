"""Measure paired radar reconstruction from real latents and V5 count budgets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .count_tiers import TierPolicy
from .data_v5 import RadarClipDataset, collate_clips
from .evaluate_v5 import cohort_indices, summarize, temporal_rows, to_device
from .metrics import evaluate_cloud_pair, reference_distribution_standard
from .train import cache_manifest, load_checkpoint_file, resolve_device
from .vqvae2 import RadarVQVAE2, RadarVQVAEConfig


PROTOCOL = 'radar_vqvae2_reconstruction_v1'


def codec_dataset(cache, split, config, *, seed, voxel_m, stride, preload, memory_sequences):
    return RadarClipDataset(cache, split, frames=config.clip_frames, context_frames=config.context_frames,
        policy=TierPolicy(config.count_levels, config.tier_boundaries), seed=seed, voxel_m=voxel_m,
        stride=stride, preload=preload, memory_sequences=memory_sequences)


def _codebook_metrics(hits):
    total = int(hits.sum())
    used = int(torch.count_nonzero(hits))
    probabilities = hits[hits > 0].double() / total if total else None
    return dict(assignments=total, used=used, unused=len(hits) - used, usage=used / len(hits),
                perplexity=float((-probabilities.xlogy(probabilities).sum()).exp()) if total else None)


@torch.inference_mode()
def evaluate_reconstruction(model, dataset, indices, device, batch_size):
    model.eval()
    loader = DataLoader(Subset(dataset, indices), batch_size=batch_size, collate_fn=collate_clips,
                        generator=torch.Generator().manual_seed(0))
    scale = model.config.xyz_scale
    position = dataset.index.get('radar_position_m', [0, 0, 2.1])
    pairs = ('reconstruction_vs_canonical', 'canonical_vs_raw', 'reconstruction_vs_raw')
    spatial = {name: [] for name in pairs}
    temporal = {name: [] for name in pairs}
    by_budget = defaultdict(list)
    hits = {name: torch.zeros(len(book.embedding), dtype=torch.long)
            for name, book in (('top', model.top_book), ('bottom', model.bottom_book))}
    loss_sums = defaultdict(float)
    nonempty_frames = 0
    empty_frames = 0
    for batch in loader:
        result = model(to_device(batch, device))
        valid = batch['mask'].any(-1)
        nonempty = int(valid.sum())
        nonempty_frames += nonempty
        empty_frames += valid.numel() - nonempty
        for name, loss in result['losses'].items():
            loss_sums[name] += float(loss) * nonempty
        for name in hits:
            codes = result[f'i_{name}'].cpu().flatten()
            hits[name] += torch.bincount(codes[codes >= 0], minlength=len(hits[name]))
        points = result['points'].cpu()
        mask = result['mask'].cpu()
        for clip, sequence in enumerate(batch['sequence']):
            center = batch['center'][clip]
            reconstructed = [xyz[m] * scale + th for xyz, m, th in zip(points[clip], mask[clip], center, strict=True)]
            canonical = [xyz[m] * scale + th for xyz, m, th in zip(batch['points'][clip], batch['mask'][clip],
                                                               center, strict=True)]
            raw = [xyz * scale + th for xyz, th in zip(batch['raw_points'][clip], center, strict=True)]
            comparisons = zip(pairs, ((reconstructed, canonical), (canonical, raw), (reconstructed, raw)), strict=True)
            clip_start = int(batch['frame_index'][clip, 0])
            for name, (left, right) in comparisons:
                for estimate, reference in zip(left, right, strict=True):
                    row = evaluate_cloud_pair(estimate, reference, position)
                    row['sequence'] = sequence
                    spatial[name].append(row)
                    if name == 'reconstruction_vs_canonical':
                        by_budget[int(batch['budget'][clip])].append(row)
                temporal[name].extend(temporal_rows([x.numpy() for x in left], [x.numpy() for x in right],
                    batch['timestamps'][clip].numpy(), sequence, clip_start, 0))
    return dict(protocol=PROTOCOL, clips=len(indices), nonempty_frames=nonempty_frames, empty_frames=empty_frames,
        reference_distribution_standard=reference_distribution_standard(),
        losses={name: total / nonempty_frames if nonempty_frames else None for name, total in loss_sums.items()},
        spatial={name: summarize(rows) for name, rows in spatial.items()},
        temporal={name: summarize(rows, temporal=True) for name, rows in temporal.items()},
        reconstruction_by_budget={str(budget): summarize(rows) for budget, rows in sorted(by_budget.items())},
        codebooks={name: _codebook_metrics(counts) for name, counts in hits.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--max-clips', type=int, default=128, help='0 evaluates the entire split')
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
        raise ValueError('checkpoint must be a VQ-VAE 2 run from the same cache')
    device = resolve_device(args.device)
    config = RadarVQVAEConfig.from_checkpoint(checkpoint['identity']['model'])
    model = RadarVQVAE2(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    data = checkpoint['identity']['data']
    dataset = codec_dataset(args.cache, args.split, config, seed=data['seed'], voxel_m=data['voxel_m'],
        stride=config.clip_frames, preload=args.preload_data, memory_sequences=data['memory_sequences'])
    if not len(dataset):
        raise ValueError('no continuous clips available in the requested split')
    indices = cohort_indices(dataset, args.max_clips, args.seed)
    report = evaluate_reconstruction(model, dataset, indices, device, args.batch_size)
    report.update(step=checkpoint['step'], split=args.split, cohort_seed=args.seed, cohort_indices=indices)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Reconstruction report saved to {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
