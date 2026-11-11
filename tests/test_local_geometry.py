import pytest
import torch

from radar_diffusion.local_geometry import LocalGeometryBlock
from radar_diffusion.model_v2 import _InducedGeometryBlock
from radar_diffusion.model_v4 import ModelConfigV4, SingleFrameGeneratorV4


def _block(*, neighbors=3, chunk_size=2, gate_power=2.0):
    torch.manual_seed(31)
    return LocalGeometryBlock(
        width=16,
        heads=4,
        inducing=3,
        geometry_bias=False,
        local_neighbors=neighbors,
        local_chunk_size=chunk_size,
        local_gate_power=gate_power,
    )


def _block_inputs(points, noisy_points, mask, alpha_bar=None):
    batch = points.shape[0]
    if alpha_bar is None:
        alpha_bar = points.new_full((batch,), 0.8)
    return (
        points,
        mask,
        torch.randn(batch, points.shape[-1], device=points.device, dtype=points.dtype),
        torch.randn(batch, 5, points.shape[-1], device=points.device, dtype=points.dtype),
        torch.randn(batch, 5, 3, device=noisy_points.device, dtype=noisy_points.dtype),
        noisy_points,
        alpha_bar,
    )


def test_local_block_is_finite_for_empty_singleton_and_duplicate_points():
    block = _block()
    empty = torch.empty(2, 0, 16)
    empty_xyz = torch.empty(2, 0, 3)
    empty_mask = torch.empty(2, 0, dtype=torch.bool)
    empty_out = block(*_block_inputs(empty, empty_xyz, empty_mask))
    assert empty_out.shape == empty.shape
    assert torch.isfinite(empty_out).all()
    empty_out.sum().backward()
    assert all(parameter.grad is not None for parameter in _local_parameters(block))

    block.zero_grad(set_to_none=True)
    padded_empty = torch.randn(1, 3, 16, requires_grad=True)
    padded_empty_xyz = torch.randn(1, 3, 3)
    padded_empty_mask = torch.zeros(1, 3, dtype=torch.bool)
    padded_empty_out = block(
        *_block_inputs(padded_empty, padded_empty_xyz, padded_empty_mask)
    )
    assert torch.isfinite(padded_empty_out).all()
    assert torch.equal(padded_empty_out, torch.zeros_like(padded_empty_out))
    padded_empty_out.sum().backward()
    assert padded_empty.grad is not None and torch.isfinite(padded_empty.grad).all()
    assert all(parameter.grad is not None for parameter in _local_parameters(block))

    block.zero_grad(set_to_none=True)
    points = torch.randn(2, 2, 16, requires_grad=True)
    xyz = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                        [[1.0, 2.0, 3.0], [99.0, 99.0, 99.0]]], requires_grad=True)
    mask = torch.tensor([[True, True], [True, False]])
    output = block(*_block_inputs(points, xyz, mask))
    assert torch.isfinite(output).all()
    assert torch.equal(output[1, 1], torch.zeros_like(output[1, 1]))
    output.square().sum().backward()
    assert points.grad is not None and torch.isfinite(points.grad).all()
    assert xyz.grad is not None and torch.isfinite(xyz.grad).all()

    singleton_block = _block()
    singleton = torch.randn(1, 1, 16)
    singleton_xyz = torch.randn(1, 1, 3)
    singleton_mask = torch.ones(1, 1, dtype=torch.bool)
    singleton_out = singleton_block(
        *_block_inputs(singleton, singleton_xyz, singleton_mask)
    )
    singleton_out.sum().backward()
    assert all(
        parameter.grad is not None
        for parameter in _local_parameters(singleton_block)
    )


def _local_parameters(block):
    modules = (
        block.local_norm,
        block.local_query,
        block.local_key,
        block.local_value,
        block.relative_encoder,
        block.local_output,
    )
    return [parameter for module in modules for parameter in module.parameters()]


def test_padding_values_do_not_change_valid_point_outputs():
    block = _block().eval()
    points = torch.randn(1, 6, 16)
    xyz = torch.randn(1, 6, 3)
    mask = torch.tensor([[True, True, True, False, False, False]])
    altered_points, altered_xyz = points.clone(), xyz.clone()
    altered_points[:, 3:] = torch.randn_like(altered_points[:, 3:]) * 1000
    altered_xyz[:, 3:] = torch.randn_like(altered_xyz[:, 3:]) * 1000

    shared = _block_inputs(points, xyz, mask)
    original = block(*shared)
    altered_args = (
        altered_points,
        mask,
        *shared[2:5],
        altered_xyz,
        shared[6],
    )
    altered = block(*altered_args)
    torch.testing.assert_close(original[:, :3], altered[:, :3])
    assert torch.equal(original[:, 3:], torch.zeros_like(original[:, 3:]))
    assert torch.equal(altered[:, 3:], torch.zeros_like(altered[:, 3:]))


def test_local_block_is_permutation_equivariant():
    block = _block().eval()
    torch.manual_seed(77)
    points = torch.randn(2, 7, 16)
    xyz = torch.randn(2, 7, 3)
    mask = torch.ones(2, 7, dtype=torch.bool)
    permutation = torch.tensor([4, 0, 6, 2, 1, 5, 3])

    shared = _block_inputs(points, xyz, mask)
    original = block(*shared)
    permuted_args = (
        points[:, permutation],
        mask,
        *shared[2:5],
        xyz[:, permutation],
        shared[6],
    )
    permuted = block(*permuted_args)
    torch.testing.assert_close(permuted, original[:, permutation], atol=2e-5, rtol=2e-5)


def test_alpha_bar_gate_suppresses_local_update_at_high_noise():
    torch.manual_seed(11)
    base = _InducedGeometryBlock(width=16, heads=4, inducing=3, geometry_bias=False)
    block = LocalGeometryBlock(
        16, 4, 3, False, local_neighbors=3, local_chunk_size=2, local_gate_power=2.0
    )
    block.load_state_dict(base.state_dict(), strict=False)
    points = torch.randn(1, 6, 16)
    xyz = torch.randn(1, 6, 3)
    mask = torch.ones(1, 6, dtype=torch.bool)
    shared = _block_inputs(points, xyz, mask)
    high_noise = block(*shared[:-1], torch.tensor([0.0]))
    low_noise = block(*shared[:-1], torch.tensor([0.05]))
    clean = block(*shared[:-1], torch.tensor([0.9]))
    baseline = base(*shared[:-1], torch.tensor([0.0]))

    torch.testing.assert_close(high_noise, baseline)
    low_delta = torch.linalg.vector_norm(low_noise - baseline)
    clean_delta = torch.linalg.vector_norm(clean - baseline)
    assert clean_delta > 0
    assert low_delta < clean_delta * 0.01


def _v4_case(local_geometry):
    config = ModelConfigV4(
        window=2,
        width=8,
        heads=2,
        blocks=1,
        inducing=2,
        max_points=4,
        surface_points=2,
        diffusion_steps=4,
        local_geometry=local_geometry,
        local_neighbors=2,
        local_chunk_size=1,
    )
    model = SingleFrameGeneratorV4(config)
    features = torch.randn(1, 2, 173)
    condition = {
        "joint_features": torch.randn(1, 2, 24, 17),
        "surface_features": torch.randn(1, 2, 22),
        "physics_region_features": torch.randn(1, 2, 13),
        "physics_global_features": torch.randn(1, 8),
    }
    return model, features, condition


def test_v4_local_branch_is_wired_and_all_added_parameters_get_gradients():
    model, features, condition = _v4_case(True)
    assert isinstance(model.set_blocks[0], LocalGeometryBlock)
    points = torch.randn(1, 3, 3)
    mask = torch.tensor([[True, True, True]])
    prediction = model.predict_v(
        points, torch.tensor([2]), features, torch.tensor([3]), mask, **condition
    )
    prediction.square().mean().backward()
    local_parameters = _local_parameters(model.set_blocks[0])
    assert all(parameter.grad is not None for parameter in local_parameters)
    assert all(torch.isfinite(parameter.grad).all() for parameter in local_parameters)
    assert sum(parameter.grad.abs().sum() for parameter in local_parameters) > 0


def test_default_v4_checkpoint_keys_remain_strictly_loadable():
    torch.manual_seed(19)
    original, _, _ = _v4_case(False)
    checkpoint_state = {key: value.clone() for key, value in original.state_dict().items()}
    assert not any("relative_encoder" in key or "local_query" in key for key in checkpoint_state)

    legacy_config = asdict(original.config)
    for key in ('local_geometry', 'local_neighbors', 'local_chunk_size', 'local_gate_power'):
        legacy_config.pop(key)
    restored = SingleFrameGeneratorV4(ModelConfigV4(**legacy_config))
    restored.load_state_dict(checkpoint_state, strict=True)
    assert tuple(restored.state_dict()) == tuple(checkpoint_state)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"local_neighbors": 0},
        {"local_chunk_size": 0},
        {"local_gate_power": 0.0},
        {"local_gate_power": float("nan")},
    ],
)
def test_invalid_local_geometry_configuration_is_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ModelConfigV4(**kwargs)
