import pytest
import torch

from radar_diffusion.model import ModelConfig, SingleFrameGenerator


def make_model() -> SingleFrameGenerator:
    torch.manual_seed(13)
    config = ModelConfig(
        feature_dim=6,
        window=4,
        width=32,
        blocks=2,
        heads=4,
        inducing=5,
        max_points=12,
        diffusion_steps=24,
    )
    return SingleFrameGenerator(config)


def test_condition_and_count_shapes() -> None:
    model = make_model()
    features = torch.randn(3, 4, 6)

    assert model.encode_condition(features).shape == (3, 32)
    assert model.count_logits(features).shape == (3, 13)


def test_chamfer_distance_is_symmetric_and_handles_empty_sets() -> None:
    from radar_diffusion.evaluate import chamfer_distance

    generated = torch.tensor([[0., 0., 0.], [2., 0., 0.]])
    reference = torch.tensor([[0., 0., 0.], [1., 0., 0.]])
    assert chamfer_distance(generated, reference) == pytest.approx(.5)
    assert chamfer_distance(reference, generated) == pytest.approx(.5)
    assert chamfer_distance(generated[:0], reference) is None


def test_padding_values_do_not_change_valid_predictions() -> None:
    model = make_model().eval()
    features = torch.randn(2, 4, 6)
    noisy = torch.randn(2, 5, 3)
    mask = torch.tensor(
        [[True, True, False, False, False], [True, True, True, True, True]]
    )
    counts = torch.tensor([2, 5])
    diffusion_t = torch.tensor([3, 17])
    changed_padding = noisy.clone()
    changed_padding[0, 2:] = torch.randn_like(changed_padding[0, 2:]) * 1000

    with torch.no_grad():
        first = model.predict_noise(noisy, diffusion_t, features, counts, mask)
        second = model.predict_noise(
            changed_padding, diffusion_t, features, counts, mask
        )

    torch.testing.assert_close(first[0, :2], second[0, :2], atol=1e-6, rtol=1e-6)
    assert torch.count_nonzero(first[~mask]) == 0


def test_nan_padding_does_not_change_predictions_or_poison_gradients() -> None:
    model = make_model().eval()
    features = torch.randn(1, 4, 6)
    noisy = torch.randn(1, 5, 3)
    mask = torch.tensor([[True, True, True, False, False]])
    counts = torch.tensor([3])
    diffusion_t = torch.tensor([7])
    nan_padding = noisy.clone()
    nan_padding[~mask] = float("nan")

    with torch.no_grad():
        expected = model.predict_noise(noisy, diffusion_t, features, counts, mask)
    actual = model.predict_noise(nan_padding, diffusion_t, features, counts, mask)
    torch.testing.assert_close(actual[mask], expected[mask])

    model.zero_grad(set_to_none=True)
    actual[mask].square().mean().backward()
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()


def test_noise_prediction_is_permutation_equivariant() -> None:
    model = make_model().eval()
    features = torch.randn(2, 4, 6)
    noisy = torch.randn(2, 6, 3)
    mask = torch.tensor(
        [[True, True, True, False, False, False], [True, True, True, True, True, True]]
    )
    counts = torch.tensor([3, 6])
    diffusion_t = torch.tensor([2, 20])
    permutation = torch.tensor([3, 0, 5, 2, 1, 4])

    with torch.no_grad():
        original = model.predict_noise(noisy, diffusion_t, features, counts, mask)
        permuted = model.predict_noise(
            noisy[:, permutation],
            diffusion_t,
            features,
            counts,
            mask[:, permutation],
        )

    torch.testing.assert_close(
        permuted, original[:, permutation], atol=2e-6, rtol=2e-6
    )


def test_empty_sets_are_finite_and_return_empty_noise() -> None:
    model = make_model().eval()
    features = torch.randn(2, 4, 6)
    noisy = torch.empty(2, 0, 3)
    mask = torch.empty(2, 0, dtype=torch.bool)
    counts = torch.zeros(2, dtype=torch.long)

    prediction = model.predict_noise(noisy, torch.tensor([0, 1]), features, counts, mask)
    assert prediction.shape == (2, 0, 3)
    assert torch.isfinite(prediction).all()

    padded_noisy = torch.randn(2, 3, 3)
    all_false = torch.zeros(2, 3, dtype=torch.bool)
    padded_prediction = model.predict_noise(
        padded_noisy, torch.tensor([0, 1]), features, counts, all_false
    )
    assert torch.isfinite(padded_prediction).all()
    assert torch.count_nonzero(padded_prediction) == 0


def test_loss_backpropagates_for_mixed_and_all_empty_batches() -> None:
    model = make_model()
    features = torch.randn(3, 4, 6)
    points = torch.randn(3, 4, 3)
    mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True], [False, False, False, False]]
    )
    counts = torch.tensor([2, 4, 0])

    losses = model.loss(features, points, mask, counts)
    assert set(losses) == {"loss", "count_loss", "diffusion_loss"}
    assert all(torch.isfinite(value) for value in losses.values())
    losses["loss"].backward()
    assert model.point_projection.weight.grad is not None
    assert torch.isfinite(model.point_projection.weight.grad).all()

    model.zero_grad(set_to_none=True)
    empty = model.loss(
        features[:2],
        torch.empty(2, 0, 3),
        torch.empty(2, 0, dtype=torch.bool),
        torch.zeros(2, dtype=torch.long),
    )
    assert empty["diffusion_loss"].item() == 0.0
    empty["loss"].backward()
    assert model.count_head[-1].weight.grad is not None
    assert torch.isfinite(model.count_head[-1].weight.grad).all()


def test_loss_is_reproducible_with_explicit_generators() -> None:
    model = make_model()
    features = torch.randn(2, 4, 6)
    points = torch.randn(2, 4, 3)
    mask = torch.tensor(
        [[True, True, False, False], [True, True, True, True]]
    )
    counts = torch.tensor([2, 4])

    first = model.loss(
        features, points, mask, counts,
        generator=torch.Generator().manual_seed(1234),
    )
    second = model.loss(
        features, points, mask, counts,
        generator=torch.Generator().manual_seed(1234),
    )

    for key in first:
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)


def test_ddim_shape_finite_and_one_step_boundary() -> None:
    model = make_model().eval()
    features = torch.randn(3, 4, 6)
    result = model.sample(features, counts=torch.tensor([0, 3, 5]), steps=1)

    assert result["counts"].tolist() == [0, 3, 5]
    assert result["points"].shape == (3, 5, 3)
    assert result["mask"].shape == (3, 5)
    assert result["mask"].sum(dim=1).tolist() == [0, 3, 5]
    assert torch.isfinite(result["points"]).all()
    assert not result["points"].requires_grad
    assert torch.count_nonzero(result["points"][0]) == 0

    all_empty = model.sample(features[:2], counts=torch.tensor([0, 0]), steps=5)
    assert all_empty["points"].shape == (2, 0, 3)
    assert all_empty["mask"].shape == (2, 0)


def test_sampling_is_reproducible_with_matching_generators() -> None:
    model = make_model().eval()
    features = torch.randn(2, 4, 6)
    first = model.sample(
        features, steps=4, generator=torch.Generator().manual_seed(1234)
    )
    second = model.sample(
        features, steps=4, generator=torch.Generator().manual_seed(1234)
    )

    assert torch.equal(first["counts"], second["counts"])
    assert torch.equal(first["mask"], second["mask"])
    torch.testing.assert_close(first["points"], second["points"], atol=0, rtol=0)


def test_invalid_window_counts_and_step_count_are_rejected() -> None:
    model = make_model()
    features = torch.randn(2, 4, 6)
    with pytest.raises(ValueError, match="condition window"):
        model.encode_condition(torch.randn(2, 3, 6))
    with pytest.raises(ValueError, match="between 0 and 12"):
        model.sample(features, counts=torch.tensor([0, 13]), steps=4)
    with pytest.raises(ValueError, match="steps must be between"):
        model.sample(features, counts=torch.tensor([0, 1]), steps=0)
