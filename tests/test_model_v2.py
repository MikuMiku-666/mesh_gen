import pytest
import torch

from radar_diffusion.model_v2 import ModelConfigV2, SingleFrameGeneratorV2


def make_model() -> SingleFrameGeneratorV2:
    torch.manual_seed(23)
    config = ModelConfigV2(
        feature_dim=173,
        window=3,
        width=24,
        blocks=2,
        heads=4,
        inducing=4,
        max_points=9,
        diffusion_steps=16,
    )
    return SingleFrameGeneratorV2(config)


def make_inputs(batch: int = 2):
    return (
        torch.randn(batch, 3, 173),
        torch.randn(batch, 3, 24, 17),
        torch.randn(batch, 48, 18),
    )


def test_surface_motion_channels_reach_count_and_denoising_predictions():
    torch.manual_seed(20261103)
    model = SingleFrameGeneratorV2(ModelConfigV2(
        window=3, width=24, blocks=1, heads=4, inducing=4,
        max_points=9, diffusion_steps=16, surface_dim=22)).eval()
    features, joints, old_surface = make_inputs(2)
    surface = torch.cat([old_surface, torch.randn(2,48,4)], dim=-1).requires_grad_()
    geometry = dict(joint_features=joints, surface_features=surface)
    logits = model.count_logits(features, **geometry)
    count_gradient = torch.autograd.grad(logits.square().sum(), surface)[0][...,18:]
    prediction = model.predict_v(torch.randn(2,3,3), torch.tensor([2,8]), features,
        torch.tensor([3,3]), torch.ones(2,3,dtype=torch.bool), **geometry)
    denoising_gradient = torch.autograd.grad(prediction.square().sum(), surface)[0][...,18:]
    for gradient in (count_gradient, denoising_gradient):
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0


def test_condition_and_count_shapes_and_absolute_translation_invariance() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs(3)
    with torch.no_grad():
        condition = model.encode_condition(
            features, joint_features=joints, surface_features=surface
        )
        logits = model.count_logits(
            features, joint_features=joints, surface_features=surface
        )
        shifted_origin = features.clone()
        shifted_origin[..., 160:163] += torch.randn_like(shifted_origin[..., 160:163]) * 20
        shifted_logits = model.count_logits(
            shifted_origin, joint_features=joints, surface_features=surface
        )

    assert condition.shape == (3, 24)
    assert logits.shape == (3, 10)
    torch.testing.assert_close(logits, shifted_logits, atol=0, rtol=0)


def test_geometry_inputs_are_required_and_shape_checked() -> None:
    model = make_model()
    features, joints, surface = make_inputs()
    with pytest.raises(ValueError, match="requires joint_features and surface_features"):
        model.count_logits(features)
    with pytest.raises(ValueError, match="missing surface_features"):
        model.encode_condition(features, joint_features=joints)
    with pytest.raises(ValueError, match="joint_features must have shape"):
        model.count_logits(
            features, joint_features=joints[:, :, :23], surface_features=surface
        )
    nonfinite_surface = surface.clone()
    nonfinite_surface[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="surface_features must contain only finite"):
        model.count_logits(
            features, joint_features=joints, surface_features=nonfinite_surface
        )


def test_v_conversion_recovers_x0_and_epsilon_at_high_noise() -> None:
    torch.manual_seed(2)
    clean = torch.randn(2, 7, 3)
    epsilon = torch.randn_like(clean)
    alpha_bar = torch.tensor([1e-8, 2e-6]).view(2, 1, 1)
    a, b = alpha_bar.sqrt(), (1 - alpha_bar).sqrt()
    noisy = a * clean + b * epsilon
    target_v = SingleFrameGeneratorV2.v_target(clean, epsilon, alpha_bar)
    recovered_clean, recovered_epsilon = SingleFrameGeneratorV2.v_to_x0_epsilon(
        noisy, target_v, alpha_bar
    )

    assert torch.isfinite(recovered_clean).all()
    assert torch.isfinite(recovered_epsilon).all()
    torch.testing.assert_close(recovered_clean, clean, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(recovered_epsilon, epsilon, atol=2e-5, rtol=2e-5)


def test_joint_geometry_changes_point_prediction() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs()
    noisy = torch.randn(2, 4, 3)
    counts = torch.tensor([4, 4])
    mask = torch.ones(2, 4, dtype=torch.bool)
    timestep = torch.tensor([5, 9])
    shifted_joints = joints.clone()
    shifted_joints[:, :, :, :3] += 2.0

    with torch.no_grad():
        expected = model.predict_v(
            noisy, timestep, features, counts, mask,
            joint_features=joints, surface_features=surface,
        )
        actual = model.predict_v(
            noisy, timestep, features, counts, mask,
            joint_features=shifted_joints, surface_features=surface,
        )
    assert torch.isfinite(expected).all()
    assert torch.max(torch.abs(expected - actual)) > 1e-7


def test_point_permutation_padding_empty_sets_and_backward() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs()
    noisy = torch.randn(2, 6, 3)
    mask = torch.tensor(
        [[True, True, True, False, False, False], [True, True, True, True, True, True]]
    )
    counts = torch.tensor([3, 6])
    timestep = torch.tensor([2, 13])
    nan_padding = noisy.clone()
    nan_padding[~mask] = float("nan")
    permutation = torch.tensor([3, 0, 5, 2, 1, 4])
    geometry = dict(joint_features=joints, surface_features=surface)

    with torch.no_grad():
        expected = model.predict_v(noisy, timestep, features, counts, mask, **geometry)
        actual = model.predict_v(nan_padding, timestep, features, counts, mask, **geometry)
        permuted = model.predict_v(
            noisy[:, permutation], timestep, features, counts, mask[:, permutation], **geometry
        )
    torch.testing.assert_close(actual[mask], expected[mask], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(permuted, expected[:, permutation], atol=2e-6, rtol=2e-6)
    assert torch.count_nonzero(expected[~mask]) == 0

    all_false = torch.zeros(2, 6, dtype=torch.bool)
    empty = model.predict_v(
        noisy, timestep, features, torch.zeros(2, dtype=torch.long), all_false, **geometry
    )
    assert torch.isfinite(empty).all()
    assert torch.count_nonzero(empty) == 0

    training_model = make_model().train()
    training_features, training_joints, training_surface = make_inputs(3)
    points = torch.randn(3, 4, 3)
    training_mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True], [False] * 4]
    )
    training_counts = torch.tensor([2, 4, 0])
    losses = training_model.loss(
        training_features,
        points,
        training_mask,
        training_counts,
        generator=torch.Generator().manual_seed(44),
        joint_features=training_joints,
        surface_features=training_surface,
    )
    assert set(losses) == {
        "loss", "count_loss", "diffusion_loss", "epsilon_mse", "centroid_loss",
        "v_prediction_loss",
    }
    assert all(torch.isfinite(value) for value in losses.values())
    losses["loss"].backward()
    assert training_model.v_head[-1].weight.grad is not None
    assert torch.isfinite(training_model.v_head[-1].weight.grad).all()


def test_zero_frame_and_sampling_shape_seed_reproducibility() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs(3)
    geometry = dict(joint_features=joints, surface_features=surface)
    fixed = model.sample(
        features, counts=torch.tensor([0, 2, 4]), steps=3, **geometry
    )
    assert fixed["points"].shape == (3, 4, 3)
    assert fixed["mask"].sum(dim=1).tolist() == [0, 2, 4]
    assert torch.isfinite(fixed["points"]).all()
    assert torch.count_nonzero(fixed["points"][0]) == 0
    assert not fixed["points"].requires_grad

    first = model.sample(
        features, steps=3, generator=torch.Generator().manual_seed(123), **geometry
    )
    second = model.sample(
        features, steps=3, generator=torch.Generator().manual_seed(123), **geometry
    )
    assert torch.equal(first["counts"], second["counts"])
    assert torch.equal(first["mask"], second["mask"])
    torch.testing.assert_close(first["points"], second["points"], atol=0, rtol=0)
    assert first["points"].shape == (3, int(first["counts"].max()), 3)



def test_dpm_solver_first_order_reproduces_ddim() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs(2)
    geometry = dict(joint_features=joints, surface_features=surface)
    counts = torch.tensor([1, 5])
    mask = torch.arange(5).unsqueeze(0) < counts.unsqueeze(1)
    noise = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        condition = model._prepare_condition(features, joints, surface)
        timesteps = model._sample_timesteps(6)
        ddim = model._sample_ddim(condition, counts, mask, noise.clone(), timesteps)
        first_order = model._sample_dpm_solver(
            condition, counts, mask, noise.clone(), timesteps, order=1
        )
    torch.testing.assert_close(first_order, ddim, atol=1e-6, rtol=1e-5)


def test_dpm_solver_shares_draws_with_ddim_and_handles_empty() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs(3)
    geometry = dict(joint_features=joints, surface_features=surface)
    counts = torch.tensor([0, 2, 4])
    noise = torch.randn(3, 4, 3, generator=torch.Generator().manual_seed(11))
    with torch.no_grad():
        baseline = model.sample(features, counts=counts, steps=4,
                                initial_noise=noise, **geometry)
        solver = model.sample(features, counts=counts, steps=4,
                              initial_noise=noise, solver="dpmpp_2m", **geometry)
    assert torch.equal(solver["counts"], baseline["counts"])
    assert torch.equal(solver["mask"], baseline["mask"])
    assert torch.count_nonzero(solver["points"][0]) == 0
    assert torch.isfinite(solver["points"]).all()
    assert not solver["points"].requires_grad

    first = model.sample(features, steps=3, generator=torch.Generator().manual_seed(123),
                         solver="dpmpp_2m", **geometry)
    second = model.sample(features, steps=3, generator=torch.Generator().manual_seed(123),
                          solver="dpmpp_2m", **geometry)
    torch.testing.assert_close(first["points"], second["points"], atol=0, rtol=0)
    assert first["points"].shape == (3, int(first["counts"].max()), 3)


def test_sampler_rejects_unknown_solver() -> None:
    model = make_model().eval()
    features, joints, surface = make_inputs(1)
    with pytest.raises(ValueError, match="solver"):
        model.sample(features, steps=2, solver="euler", joint_features=joints,
                     surface_features=surface)
