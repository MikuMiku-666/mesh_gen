from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from radar_diffusion.mmwaveflow_evaluation import (
    Fixed512Comparison, published_metrics, sample_512,
)


def test_fixed512_sampling_repeats_existing_points_and_isolates_rng():
    points = np.array([[-1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    sampled = sample_512(points, 8)
    assert np.random.random() == expected
    assert sampled.shape == (512, 3)
    np.testing.assert_array_equal(np.unique(sampled, axis=0, return_counts=True)[1], [256, 256])
    many = np.arange(513 * 3, dtype=np.float32).reshape(513, 3)
    selected = sample_512(many, 8)
    assert len(np.unique(selected, axis=0)) == 512
    np.testing.assert_array_equal(selected, sample_512(many, 8))
    assert sample_512(np.empty((0, 3)), 8) is None


def test_published_metrics_use_squared_directional_sum_and_original_emd_normalization():
    reference = torch.tensor([[[-1., 0., 0.], [1., 0., 0.]]]).repeat(1, 256, 1)
    generated = torch.ones_like(reference)
    generated[..., 1:] = 0.

    def emd(left, right, transpose):
        assert left.shape == right.shape == (1, 512, 3) and transpose is False
        return torch.tensor([512.])

    result = published_metrics(reference, generated, emd)
    assert result == dict(cd_l2_m2=pytest.approx(2.), emd_m2=pytest.approx(1.))


def test_additive_report_separates_sampling_from_fixed_count_generation():
    class FixedModel:
        def sample(self, features, *, counts, **kwargs):
            assert counts.tolist() == [512]
            points = torch.zeros(1, 512, 3)
            points[..., 0] = 1.
            return dict(points=points, mask=torch.ones(1, 512, dtype=torch.bool), counts=counts)

    cloud = np.array([[-1., 0., 0.], [1., 0., 0.]], dtype=np.float32)
    original = cloud.copy()
    batch = dict(features=torch.zeros(1, 1, 1), center=torch.zeros(1, 3),
                 sequence=['one'], frame_index=torch.tensor([1]))
    comparison = Fixed512Comparison(torch.device('cpu'), seed=7)
    comparison.add(FixedModel(), batch, 0, generated_world=cloud, reference_world=cloud,
                   scale=1., steps=2, sample_id=0)
    report = comparison.report({}, split='test', steps=2, selected_conditions=1, cohort_seed=7)
    np.testing.assert_array_equal(cloud, original)
    assert report['metrics']['native_full']['cd_l2_m2']['mean'] == 0.
    assert report['metrics']['resampled_native']['cd_l2_m2']['mean'] == 0.
    assert report['metrics']['fixed512_generation']['cd_l2_m2']['mean'] == pytest.approx(2.)
    assert report['paired_deltas_from_native']['fixed512_generation']['cd_l2_m2_change'] == pytest.approx(2.)
    assert report['strict_cd_and_emd_available'] is False
    assert report['publication_protocol_fully_matched'] is False
    assert report['metrics']['fixed512_generation']['emd_m2']['mean'] is None
    with pytest.raises(RuntimeError, match='PyTorchEMD'):
        Fixed512Comparison(torch.device('cpu'), seed=7, require_emd=True)


def test_batched_fixed512_reuses_native_samples_and_preserves_condition_seeds():
    class NoiseModel:
        calls = 0

        def sample(self, features, *, counts, generator=None, initial_noise=None, **kwargs):
            self.calls += 1
            points = (torch.randn(len(features), 512, 3, generator=generator)
                      if initial_noise is None else initial_noise)
            return dict(points=points, mask=torch.ones(len(features), 512, dtype=torch.bool), counts=counts)

    cloud = torch.tensor([[[-1., 0., 0.], [1., 0., 0.]]]).repeat(2, 1, 1)
    batch = dict(features=torch.zeros(2, 1, 1), center=torch.tensor([[0., 0., 0.], [3., 2., 1.]]),
                 points=cloud, mask=torch.ones(2, 2, dtype=torch.bool),
                 sequence=['one', 'two'], frame_index=torch.tensor([1, 4]))
    native = dict(points=cloud, mask=batch['mask'], counts=torch.tensor([2, 2]))
    batched = Fixed512Comparison(torch.device('cpu'), seed=7)
    model = NoiseModel()
    batched.add_batch(model, batch, native, scale=2., steps=2, sample_id=0, native_cd=[0., 0.])
    assert model.calls == 1
    singleton = Fixed512Comparison(torch.device('cpu'), seed=7)
    for i in range(2):
        world = cloud[i].numpy() * 2. + batch['center'][i].numpy()
        singleton.add(model, batch, i, generated_world=world, reference_world=world,
                      scale=2., steps=2, sample_id=0)
    assert batched.rows == singleton.rows


def test_online_final_comparison_preserves_native_metrics_and_batches_fixed_generation():
    from types import SimpleNamespace
    from torch.utils.data import Dataset
    from radar_diffusion.quality import generation_chamfer_validation

    class Clouds(Dataset):
        cumulative = [2]
        index = dict(normalization=dict(xyz_scale=2.))

        def __len__(self):
            return 2

        def __getitem__(self, i):
            return dict(features=torch.zeros(1, 1), points=torch.tensor([[-1., 0., 0.], [1., 0., 0.]]),
                        counts=torch.tensor(2), center=torch.tensor([float(i), 2., 3.]),
                        sequence='one', frame_index=i)

    class Model(torch.nn.Module):
        config = SimpleNamespace(max_points=512)

        def __init__(self):
            super().__init__()
            self.fixed_calls = []

        def sample(self, features, *, initial_noise, counts=None, **kwargs):
            self.fixed_calls.append(counts is not None)
            if counts is None:
                counts = torch.ones(len(features), dtype=torch.long)
            points = torch.zeros_like(initial_noise)
            points[..., 0] = 1.
            mask = torch.arange(512)[None, :] < counts[:, None]
            return dict(points=points, mask=mask, counts=counts)

    model, dataset = Model(), Clouds()
    baseline = generation_chamfer_validation(model, dataset, torch.device('cpu'), steps=2, batch_size=2)
    comparison = Fixed512Comparison(torch.device('cpu'), seed=7)
    augmented = generation_chamfer_validation(model, dataset, torch.device('cpu'), steps=2,
                                              batch_size=2, fixed512=comparison)
    fixed_report = augmented.pop('mmwaveflow_fixed512')
    assert augmented == baseline
    assert model.fixed_calls == [False, False, True]
    assert model.training
    assert fixed_report['scored_conditions'] == 2
    for mode in ('native_full', 'resampled_native', 'fixed512_generation'):
        assert fixed_report['metrics'][mode]['cd_l2_m2']['mean'] == pytest.approx(baseline['chamfer_l2_m2'])


def test_appending_512_evaluation_preserves_every_native_report_field(tmp_path, monkeypatch):
    from test_cli import _TinyConfig, _TinyGenerator, _write_cache
    from radar_diffusion import model as module
    from radar_diffusion.evaluate import main

    monkeypatch.setattr(module, 'ModelConfig', _TinyConfig)
    monkeypatch.setattr(module, 'SingleFrameGenerator', _TinyGenerator)
    cache = tmp_path / 'cache'
    _write_cache(cache)
    index = json.loads((cache / 'index.json').read_text())
    config = _TinyConfig(feature_dim=2, max_points=512)
    model = _TinyGenerator(config)
    with torch.no_grad():
        model.count_head.weight.zero_()
        model.count_head.bias.fill_(-100.)
        model.count_head.bias[2] = 100.
    checkpoint = tmp_path / 'model.pt'
    torch.save(dict(model_config=asdict(config), model_state_dict=model.state_dict(),
                    normalization=index['normalization']), checkpoint)
    args = ['--cache', str(cache), '--checkpoint', str(checkpoint), '--split', 'test',
            '--device', 'cpu', '--sample-steps', '2', '--samples-per-condition', '1']
    native, combined = tmp_path / 'native.json', tmp_path / 'combined.json'
    assert main(args + ['--output', str(native)]) == 0
    assert main(args + ['--mmwaveflow-512', '--output', str(combined)]) == 0
    original = json.loads(native.read_text())
    augmented = json.loads(combined.read_text())
    comparison = augmented.pop('mmwaveflow_fixed512')
    assert augmented == original
    assert comparison['generated_samples'] == original['generated_count_examples']
