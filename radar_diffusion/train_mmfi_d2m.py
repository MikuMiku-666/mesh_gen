"""Train the project's XYZ point-set diffusion generator with a MM-Fi LiDAR condition."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from .mmwaveflow_evaluation import Fixed512Comparison, published_metrics
from .model import ModelConfig, SingleFrameGenerator
from .prepare import _json_write, _outside_source
from .prepare_mmfi_d2m import PROTOCOL, SPLITS
from .train import _atomic_torch_save, load_checkpoint_file, make_generator, resolve_device, seed_everything


MODEL_PROTOCOL = 'mesh_gen_lidar_point_set_diffusion_v1'
XYZ_SCALE = .5


class LidarDiffusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.generator = SingleFrameGenerator(config)
        self.lidar_stem = nn.Sequential(nn.Linear(3, 96), nn.SiLU(), nn.Linear(96, 128), nn.SiLU())
        self.lidar_readout = nn.Sequential(nn.Linear(128 * 2 + 3, config.feature_dim),
                                          nn.LayerNorm(config.feature_dim), nn.SiLU())

    def condition(self, lidar):
        valid = lidar.abs().sum(-1) > 0
        count = valid.sum(1, keepdim=True).clamp_min(1)
        center = (lidar * valid[..., None]).sum(1) / count
        relative = ((lidar - center[:, None]) / XYZ_SCALE).masked_fill(~valid[..., None], 0.)
        features = self.lidar_stem(relative)
        average = features.masked_fill(~valid[..., None], 0.).sum(1) / count
        maximum = features.masked_fill(~valid[..., None], torch.finfo(features.dtype).min).amax(1)
        maximum = maximum.masked_fill(~valid.any(1, keepdim=True), 0.)
        return self.lidar_readout(torch.cat((average, maximum, center), dim=-1)).unsqueeze(1)

    def loss(self, lidar, radar):
        features = self.condition(lidar)
        points = (radar - radar.mean(1, keepdim=True)) / XYZ_SCALE
        mask = torch.ones(points.shape[:2], dtype=torch.bool, device=points.device)
        counts = torch.full((len(points),), 512, dtype=torch.long, device=points.device)
        losses = self.generator.loss(features, points, mask, counts)
        return losses['diffusion_loss']

    @torch.inference_mode()
    def sample(self, lidar, steps, rng):
        counts = torch.full((len(lidar),), 512, dtype=torch.long, device=lidar.device)
        return self.generator.sample(self.condition(lidar), counts, steps=steps, generator=rng)['points'] * XYZ_SCALE


class Clouds:
    def __init__(self, root, split):
        self.lidar = np.load(root / f'{split}_lidar.npy', mmap_mode='r', allow_pickle=False)
        self.radar = np.load(root / f'{split}_radar.npy', mmap_mode='r', allow_pickle=False)
        self.ids = np.load(root / f'{split}_ids.npy', mmap_mode='r', allow_pickle=False)
        expected = SPLITS[split][1]
        if self.lidar.shape != (expected, 512, 3) or self.radar.shape != self.lidar.shape or self.ids.shape != (expected,):
            raise ValueError(f'Incomplete {split} arrays')

    def batch(self, ids, device):
        lidar, radar = self.lidar[ids], self.radar[ids]
        return torch.from_numpy(lidar).to(device), torch.from_numpy(radar).to(device)


def validate(model, data, indices, device, *, batch_size, steps, seed, comparison):
    model.eval()
    generator = make_generator(device, seed)
    cd, emd = [], []
    counts = []
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        lidar, radar = data.batch(ids, device)
        generated = model.sample(lidar, steps, generator)
        reference = radar - radar.mean(1, keepdim=True)
        if comparison.emd is None:
            scores = published_metrics(reference, generated)
        else:
            with torch.cuda.device(device):
                scores = published_metrics(reference, generated, comparison.emd)
        cd.append(scores['cd_l2_m2'])
        emd.append(scores['emd_m2'])
        counts.append(len(ids))
        if (start // batch_size) % 25 == 0:
            print(f'validation {start + len(ids)}/{len(indices)}', flush=True)
    return dict(frames=len(indices), sample_steps=steps, seed=seed, cd_l2_m2=float(np.average(cd, weights=counts)),
                emd_m2=float(np.average(emd, weights=counts)) if comparison.emd is not None else None,
                table_cd=float(100 * np.mean(cd)), table_emd=float(100 * np.mean(emd)) if comparison.emd is not None else None,
                table_aggregation='mean of batch means', table_batch_size=batch_size,
                emd_backend=comparison.emd_source, emd_unavailable_reason=comparison.emd_error if comparison.emd is None else None)


def fit(args):
    _outside_source(args.cache, args.output)
    manifest = json.loads((args.cache / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('protocol') != PROTOCOL or any(manifest['splits'][name]['frames'] != value[1] for name, value in SPLITS.items()):
        raise ValueError('Expected the complete released mmWaveFlow MM-Fi frame counts')
    seed_everything(args.seed)
    device = resolve_device(args.device)
    torch.set_num_threads(args.torch_threads)
    train = Clouds(args.cache, 'train')
    all_train = np.arange(len(train.ids))
    if args.mode == 'development':
        heldout = np.char.startswith(train.ids, b'E03/S30/')
        val_indices = np.flatnonzero(heldout)
        val_indices = np.sort(np.random.default_rng(args.seed).choice(
            val_indices, math.ceil(len(val_indices) / 2), replace=False))
        train_indices = all_train[~heldout]
    else:
        train_indices = all_train
    config = ModelConfig(feature_dim=192, window=1, width=192, blocks=6, heads=6, inducing=32, max_points=512)
    model = LidarDiffusion(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    comparison = Fixed512Comparison(device, seed=args.seed, emd_repo=args.emd_repo, require_emd=args.require_emd)
    identity = dict(protocol=MODEL_PROTOCOL, data_manifest=manifest, model=asdict(config), xyz_scale=XYZ_SCALE,
                    mode=args.mode, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                    validation_batch=args.validation_batch, sample_steps=args.sample_steps, seed=args.seed,
                    max_batches=args.max_batches,
                    development_holdout='E03/S30, fixed 50%' if args.mode == 'development' else None)
    if args.resume is not None:
        saved = load_checkpoint_file(args.resume)
        if saved['identity'] != identity:
            raise ValueError('Resume checkpoint has a different training identity')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['epoch'] + 1
    else:
        start = 1
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    _json_write(args.output / 'experiment.json', identity)
    best = math.inf
    best_path = args.output / 'best_development.json'
    if args.resume is not None and best_path.exists():
        best = json.loads(best_path.read_text(encoding='utf-8'))['cd_l2_m2']
    midpoint = math.ceil(args.epochs / 2)
    started = monotonic()
    print(f'{args.mode}: {len(train_indices)} train frames, {args.epochs} epochs, batch {args.batch_size}, {device}', flush=True)
    for epoch in range(start, args.epochs + 1):
        seed_everything(args.seed + epoch)
        order = np.random.default_rng(args.seed + epoch).permutation(train_indices)
        if args.max_batches:
            order = order[:args.max_batches * args.batch_size]
        model.train()
        total = 0.
        for i in range(0, len(order), args.batch_size):
            ids = order[i:i + args.batch_size]
            lidar, radar = train.batch(ids, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(lidar, radar)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f'Nonfinite diffusion loss in epoch {epoch}, sample {i}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
            batch = i // args.batch_size + 1
            if batch == 1 or batch % 100 == 0:
                print(f'epoch {epoch} batch {batch} loss {float(loss.detach()):.6f}', flush=True)
        payload = dict(identity=identity, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict())
        _atomic_torch_save(payload, args.output / 'last.pt')
        row = dict(epoch=epoch, loss=total / len(order), seconds=monotonic() - started)
        print(json.dumps(row), flush=True)
        with (args.output / 'training.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(row) + '\n')
        if epoch not in (midpoint, args.epochs):
            continue
        _atomic_torch_save(payload, args.output / f'epoch_{epoch:03}.pt')
        if args.mode == 'development':
            report = validate(model, train, val_indices, device, batch_size=args.validation_batch,
                steps=args.sample_steps, seed=args.seed, comparison=comparison)
            report.update(epoch=epoch, split='development_E03_S30_50pct')
            _json_write(args.output / f'validation_epoch_{epoch:03}.json', report)
            if report['cd_l2_m2'] < best:
                best = report['cd_l2_m2']
                _json_write(best_path, report)
                _atomic_torch_save(payload, args.output / 'best_development.pt')
        elif epoch == args.epochs:
            test = Clouds(args.cache, 'test')
            test_indices = np.arange(len(test.ids))
            # The released test loader shuffles; use a recorded fixed order.
            test_indices = np.random.default_rng(args.seed).permutation(test_indices)
            report = validate(model, test, test_indices, device, batch_size=args.validation_batch,
                steps=args.sample_steps, seed=args.seed, comparison=comparison)
            report.update(epoch=epoch, split='E04_final_test', protocol=PROTOCOL)
            _json_write(args.output / 'test_E04.json', report)
        print(f'Completed epoch {epoch} evaluation milestone', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('development', 'benchmark'), required=True)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sample-steps', type=int, default=50)
    parser.add_argument('--validation-batch', type=int, default=256)
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261201)
    parser.add_argument('--max-batches', type=int, default=0, help='Optional development run cap, never used for the benchmark')
    parser.add_argument('--emd-repo', type=Path)
    parser.add_argument('--require-emd', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args(argv)
    if (min(args.epochs, args.batch_size, args.validation_batch, args.torch_threads, args.sample_steps) < 1
            or args.sample_steps > 1000 or not math.isfinite(args.lr) or args.lr <= 0
            or args.max_batches < 0 or (args.max_batches and args.mode == 'benchmark')):
        parser.error('Invalid training or sampling settings')
    fit(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
