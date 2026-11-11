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
