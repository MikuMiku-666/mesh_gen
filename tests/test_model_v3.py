from dataclasses import replace

import pytest
import torch

from radar_diffusion.model_v3 import ModelConfigV3, SingleFrameGeneratorV3
from radar_diffusion.train import create_model


def make_model(**kwargs):
    torch.manual_seed(12)
    config = ModelConfigV3(window=3, width=16, blocks=1, heads=4, inducing=3,
                           surface_points=4, max_points=8, diffusion_steps=16,
                           xyz_scale=.3, **kwargs)
    return SingleFrameGeneratorV3(config)


def inputs():
    features = torch.randn(2, 3, 173)
    joints = torch.randn(2, 3, 24, 17)
    surface = torch.randn(2, 4, 22)
    surface[:, :, :3] = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    surface[:, :, 21] = torch.tensor([0., .05, .3, 1.])
    return features, dict(joint_features=joints, surface_features=surface)


def test_motion_prior_soft_symmetric_saturating_and_multiple_detectable_regions():
    model = make_model()
    v = torch.tensor([0., .05, .1, .3, 1., 10.])
    p = model.motion_probability(v)
    torch.testing.assert_close(p, model.motion_probability(-v))
    assert ((p > .05) & (p <= .95)).all()
    assert (p[1:] >= p[:-1]).all()
    assert p[3] > .9 and p[-1] - p[-2] < 1e-4
    # No top-k selection: all parts may have high detection probability.
    assert (model.motion_probability(torch.full((48,), .5)) > .9).all()
    p.sum().backward()
    assert model.threshold_raw.grad.abs() > 0
    assert model.transition_raw.grad.abs() > 0


def test_local_hurdle_statistics_and_density_condition_reach_denoiser_and_count_head():
    model = make_model().eval()
    features, geometry = inputs()
    surface = geometry['surface_features']
    high = {**geometry, 'surface_features': surface.clone()}
    high['surface_features'][:, :, 21] = 1.
    initial = model.local_statistics(features, **geometry)
    changed = model.local_statistics(features, **high)
    assert initial['expected_local_count'].shape == (2, 5)
    torch.testing.assert_close(initial['positive_count_mean'], changed['positive_count_mean'])
    assert (changed['occupancy_probability'][:, :2] > initial['occupancy_probability'][:, :2]).all()
    torch.testing.assert_close(initial['expected_local_count'],
                               initial['occupancy_probability'] * initial['positive_count_mean'])
    # Ablating density conditioning changes the actual forward path even with
    # all weights and raw geometry held identical, not just an auxiliary loss.
    no_condition = make_model(density_conditioning=False).eval()
    no_condition.load_state_dict(model.state_dict())
    assert not torch.allclose(model.count_logits(features, **geometry), no_condition.count_logits(features, **geometry))
    x = torch.randn(2, 3, 3)
    n = torch.tensor([3, 3]); mask = torch.ones(2, 3, dtype=torch.bool); t = torch.tensor([2, 9])
    assert not torch.allclose(model.predict_v(x, t, features, n, mask, **geometry),
                              no_condition.predict_v(x, t, features, n, mask, **geometry))


def test_losses_have_finite_gradients_include_empty_and_ignore_padding():
    model = make_model()
    features, geometry = inputs()
    points = torch.tensor([[[.1, 0., 0.], [1.1, 0., 0.], [5., 5., 5.]],
                           [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.]]])
    counts = torch.tensor([3, 0]); mask = torch.arange(3)[None] < counts[:, None]
    padded = points.clone(); padded[~mask] = float('nan')
    loss = model.loss(features, points, mask, counts,
                      generator=torch.Generator().manual_seed(33), **geometry)
    other = model.loss(features, padded, mask, counts,
                       generator=torch.Generator().manual_seed(33), **geometry)
    for key in loss:
        assert torch.isfinite(loss[key]), key
        torch.testing.assert_close(loss[key], other[key])
    loss['loss'].backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
    assert model.local_head[-1].weight.grad.abs().sum() > 0
    assert model.threshold_raw.grad.abs() > 0
    # Soft density supervision directly propagates to predicted coordinates.
    model.zero_grad()
    result = model.loss(features, points, mask, counts,
                        generator=torch.Generator().manual_seed(33), **geometry)
    result['density_loss'].backward()
    assert model.v_head[-1].weight.grad.abs().sum() > 0


def test_empty_frames_sampling_and_seed_reproducibility():
    model = make_model().eval()
    features, geometry = inputs()
    result = model.loss(features, torch.empty(2, 0, 3), torch.zeros(2, 0, dtype=torch.bool),
                        torch.zeros(2, dtype=torch.long), **geometry)
    assert result['occupancy_loss'] > 0
    assert result['local_count_loss'] == result['density_loss'] == 0
    result['loss'].backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
    generated = model.sample(features, counts=torch.tensor([0, 3]), steps=2, **geometry)
    assert generated['mask'].sum(1).tolist() == [0, 3]
    a = model.sample(features, steps=2, generator=torch.Generator().manual_seed(9), **geometry)
    b = model.sample(features, steps=2, generator=torch.Generator().manual_seed(9), **geometry)
    torch.testing.assert_close(a['points'], b['points'], atol=0, rtol=0)
    assert torch.equal(a['counts'], b['counts'])


def test_configuration_factory_and_ablation_validation():
    model = make_model()
    assert type(create_model(vars(model.config))) is SingleFrameGeneratorV3
    with pytest.raises(ValueError, match='22D'):
        replace(model.config, surface_dim=18)
    for key in ('xyz_scale', 'local_radius_m', 'density_bandwidth_m', 'radial_transition_mps'):
        with pytest.raises(ValueError, match=key):
            replace(model.config, **{key: 0})
    with pytest.raises(ValueError, match='density_weight'):
        replace(model.config, density_weight=-1)
    disabled = make_model(motion_prior=False)
    features, geometry = inputs()
    stats = disabled.local_statistics(features, **geometry)
    torch.testing.assert_close(stats['occupancy_probability'][:, :-1], torch.full((2, 4), .5))


def test_permutation_equivariance_and_coordinate_origin_invariance():
    model = make_model().eval()
    features, geometry = inputs()
    shifted = features.clone(); shifted[..., 160:163] += 100
    torch.testing.assert_close(model.count_logits(features, **geometry), model.count_logits(shifted, **geometry))
    x = torch.randn(2, 4, 3); n = torch.tensor([4, 2]); mask = torch.arange(4)[None] < n[:, None]
    order = torch.tensor([2, 0, 3, 1]); t = torch.tensor([0, 15])
    a = model.predict_v(x, t, features, n, mask, **geometry)
    b = model.predict_v(x[:, order], t, features, n, mask[:, order], **geometry)
    torch.testing.assert_close(a[:, order], b, atol=2e-6, rtol=2e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_backward_and_sampling():
    model = make_model().cuda()
    features, geometry = inputs()
    features = features.cuda(); geometry = {k: v.cuda() for k,v in geometry.items()}
    n = torch.tensor([3, 0], device='cuda'); mask = torch.arange(3, device='cuda')[None] < n[:, None]
    points = torch.randn(2, 3, 3, device='cuda')
    result = model.loss(features, points, mask, n, **geometry)
    result['loss'].backward()
    assert torch.isfinite(result['loss'])
    assert torch.isfinite(model.v_head[-1].weight.grad).all()
    generated = model.sample(features, counts=n, steps=2, **geometry)
    assert generated['mask'].sum(1).tolist() == [3, 0]
    assert torch.isfinite(generated['points']).all()
