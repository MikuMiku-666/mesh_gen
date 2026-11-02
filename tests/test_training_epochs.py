"""Full coverage, prefetch-safe resume, and end-to-end epoch accounting."""
import json

import pytest
import torch
from torch.utils.data import Dataset

from radar_diffusion.sampling import FullEpochBatchSampler
from radar_diffusion.train import _loader, _parse_args, main as train_main
from test_cli import _TinyConfig, _TinyGenerator, _write_cache
from test_data import build_fake_dataset
from radar_diffusion.data import RadarFrameDataset
from radar_diffusion.prepare import prepare_cache


class IndexedFrames(Dataset):
    def __len__(self):
        return 11

    def __getitem__(self, index):
        return dict(features=torch.tensor([[float(index)]]), points=torch.zeros(1, 3),
                    counts=torch.tensor(1), center=torch.zeros(3), sequence='one',
                    frame_index=index)


def test_every_epoch_covers_all_samples_once_and_keeps_short_batch():
    sampler = FullEpochBatchSampler(11, 4, seed=123)
    orders = []
    for epoch in range(2):
        batches = list(sampler)
        assert [len(b) for b in batches] == [4, 4, 3]
        order = [i for batch in batches for i in batch]
        assert sorted(order) == list(range(11))
        orders.append(order)
        for batch in batches:
            sampler.advance()
        assert sampler.epoch == epoch + 1 and sampler.batch_in_epoch == 0
    assert orders[0] != orders[1]


def test_worker_prefetch_does_not_move_resume_cursor():
    dataset = IndexedFrames()
    sampler = FullEpochBatchSampler(len(dataset), 4, seed=7)
    loader = _loader(dataset, 4, 2, torch.device('cpu'), batch_sampler=sampler)
    iterator = iter(loader)
    first = next(iterator)['frame_index'].tolist()
    sampler.advance()
    saved = sampler.state_dict()
    # Workers may already have loaded every remaining batch.
    remaining = [i for batch in iterator for i in batch['frame_index'].tolist()]
    assert sampler.state_dict() == saved
    resumed = FullEpochBatchSampler(len(dataset), 4, seed=999)
    resumed.load_state_dict(saved)
    assert [i for batch in resumed for i in batch] == remaining
    assert sorted(first + remaining) == list(range(11))
    with pytest.raises(ValueError, match='batch-size'):
        FullEpochBatchSampler(len(dataset), 3).load_state_dict(saved)


def test_global_batches_mix_sequences_without_breaking_window_target_pairs(tmp_path):
    root, cache, split = build_fake_dataset(tmp_path)
    prepare_cache(root, split, cache)
    index = json.loads((cache/'index.json').read_text())
    # This temporary toy pool has three sequences and 21 accepted windows.
    # Real train/val/test manifests are never changed by the trainer.
    names = [name for group in index['splits'].values() for name in group]
    index['splits'] = dict(train=names, val=[], test=[])
    (cache/'index.json').write_text(json.dumps(index), encoding='utf-8')
    dataset = RadarFrameDataset(cache, 'train')
    expected = {}
    for i in range(len(dataset)):
        item = dataset[i]
        expected[(item['sequence'], item['frame_index'])] = item
    sampler = FullEpochBatchSampler(len(dataset), 4, seed=123)
    loader = _loader(dataset, 4, 0, torch.device('cpu'), batch_sampler=sampler)
    seen, mixed_batches = [], 0
    for batch in loader:
        mixed_batches += len(set(batch['sequence'])) > 1
        for i, (name, frame) in enumerate(zip(batch['sequence'], batch['frame_index'].tolist())):
            key = (name, frame)
            seen.append(key)
            original = expected[key]
            torch.testing.assert_close(batch['features'][i], original['features'])
            torch.testing.assert_close(batch['points'][i][batch['mask'][i]], original['points'])
            # Translation increases in these toy sequences: context order is intact.
            assert (torch.diff(batch['features'][i, :, 160]) > 0).all()
        sampler.advance()
    assert len(seen) == len(expected) and set(seen) == set(expected)
    assert mixed_batches >= 4  # A sequence-at-a-time order has only two boundary batches.
    assert sampler.epoch == 1 and sampler.batch_in_epoch == 0


class RecordingGenerator(_TinyGenerator):
    seen = []

    def loss(self, features, points, mask, counts, *, generator=None):
        self.seen.extend(features[:, 1, 0].detach().cpu().tolist())
        return super().loss(features, points, mask, counts, generator=generator)


def test_full_epoch_training_and_mid_epoch_resume_match_uninterrupted(tmp_path, monkeypatch):
    import radar_diffusion.model as module
    monkeypatch.setattr(module, 'ModelConfig', _TinyConfig)
    monkeypatch.setattr(module, 'SingleFrameGenerator', RecordingGenerator)
    cache = tmp_path / 'cache'
    _write_cache(cache)
    # Give the 2 train samples distinct condition IDs without changing the schema.
    import numpy as np
    second = cache / 'train_b.npz'
    with np.load(second) as z:
        values = {k: z[k] for k in z.files}
    values['features'] = values['features'] + 10
    np.savez_compressed(second, **values)
    common = ['--cache', str(cache), '--device', 'cpu', '--batch-size', '1',
              '--width', '8', '--blocks', '1', '--heads', '2', '--inducing', '2',
              '--diffusion-steps', '4', '--eval-every', '0', '--save-every', '1',
              '--generation-eval-every', '0', '--no-progress']
    full, resumed = tmp_path/'full', tmp_path/'resumed'
    RecordingGenerator.seen = []
    train_main(common + ['--output', str(full), '--epochs', '2'])
    full_order = list(RecordingGenerator.seen)
    assert len(full_order) == 4
    assert sorted(full_order[:2]) == [2., 12.]
    assert sorted(full_order[2:]) == [2., 12.]
    default = tmp_path/'default'
    RecordingGenerator.seen = []
    train_main(common + ['--output', str(default)])
    assert sorted(RecordingGenerator.seen) == [2., 12.]
    default_state = torch.load(default/'last.pt', map_location='cpu', weights_only=False)
    assert default_state['training_plan']['target_epochs'] == 1
    assert default_state['train_sampler_state']['epoch'] == 1
    RecordingGenerator.seen = []
    train_main(common + ['--output', str(resumed), '--steps', '1'])
    train_main(common + ['--output', str(resumed), '--epochs', '2',
                         '--resume', str(resumed/'last.pt')])
    assert RecordingGenerator.seen == full_order
    a = torch.load(full/'last.pt', map_location='cpu', weights_only=False)
    b = torch.load(resumed/'last.pt', map_location='cpu', weights_only=False)
    assert a['step'] == b['step'] == 4
    assert a['train_sampler_state'] == b['train_sampler_state']
    assert b['train_sampler_state']['epoch'] == 2
    assert b['train_sampler_state']['batch_in_epoch'] == 0
    for key, value in a['model_state_dict'].items():
        torch.testing.assert_close(value, b['model_state_dict'][key], atol=0, rtol=0)
    plan = json.loads((resumed/'config.json').read_text())['training_plan']
    assert plan['sampling'] == 'shuffle_without_replacement'
    assert plan['drop_last'] is False
    # Previous weighted-sampling checkpoints have no coverage cursor. Start a
    # fresh complete pass, retaining learned weights and the global step count.
    old = tmp_path/'old.pt'
    legacy = dict(default_state)
    del legacy['train_sampler_state']
    torch.save(legacy, old)
    RecordingGenerator.seen = []
    train_main(common + ['--output', str(tmp_path/'migrated'), '--epochs', '1',
                         '--resume', str(old)])
    assert sorted(RecordingGenerator.seen) == [2., 12.]
    migrated = torch.load(tmp_path/'migrated/last.pt', map_location='cpu', weights_only=False)
    assert migrated['step'] == legacy['step'] + 2
    assert migrated['train_sampler_state']['epoch'] == 1


def test_default_is_one_complete_epoch_and_duration_flags_are_exclusive():
    args = _parse_args(['--cache', 'cache', '--output', 'out'])
    assert args.steps is None  # No implicit 20,000-step cutoff.
    with pytest.raises(SystemExit):
        _parse_args(['--cache', 'cache', '--output', 'out', '--epochs', '1', '--steps', '2'])
