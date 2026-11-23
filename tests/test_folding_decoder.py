import pytest
import torch

from radar_diffusion.data_v5 import collate_clips
from radar_diffusion.folding_decoder import RadarFoldingDecoder
from radar_diffusion.metrics import batched_squared_chamfer


def test_v5_budgets_and_mixed_empty_frames():
    decoder = RadarFoldingDecoder(width=24, heads=4).eval()
    budget = torch.tensor([32, 64, 128, 256])
    presence = torch.tensor([[True, False], [True, True], [False, True], [True, False]])
    top = torch.randn(4, 2, 4, 64)
    bottom = torch.randn(4, 2, 16, 64)
    top[~presence] = float('nan')
    bottom[~presence] = float('nan')

    with torch.no_grad():
        points, mask = decoder(top, bottom, budget, presence)
        again, _ = decoder(top, bottom, budget, presence)

    assert points.shape == (4, 2, 256, 3)
    expected = (torch.arange(256) < budget[:, None, None]) & presence[..., None]
    assert torch.equal(mask, expected)
    for count in budget.tolist():
        points_per_patch = torch.bincount(decoder.patch_index[:count], minlength=32)
        assert torch.equal(points_per_patch, torch.full((32,), count // 32))
    assert torch.isfinite(points).all()
    assert (points[~mask] == 0).all()
    torch.testing.assert_close(points, again)


def test_folding_decoder_backpropagates_v5_reconstruction_loss():
    decoder = RadarFoldingDecoder(width=24, heads=4, condition_dim=12)
    items = []
    for budget in (32, 64):
        points = torch.randn(2, budget, 3)
        mask = torch.ones(2, budget, dtype=torch.bool)
        points[1] = 0
        mask[1] = False
        items.append(dict(points=points, mask=mask, budget=torch.tensor(budget)))
    batch = collate_clips(items)
    presence = batch['mask'].any(-1)
    top = torch.randn(2, 2, 4, 64, requires_grad=True)
    bottom = torch.randn(2, 2, 16, 64, requires_grad=True)
    condition = torch.randn(2, 2, 3, 12, requires_grad=True)
    condition_mask = torch.tensor([True, True, False]).expand(2, 2, -1)
    condition = condition.masked_fill(~condition_mask[..., None], float('nan'))

    points, mask = decoder(top, bottom, batch['budget'], presence,
                           condition=condition, condition_mask=condition_mask,
                           output_size=batch['points'].shape[-2])

    assert torch.equal(mask, batch['mask'])
    loss = batched_squared_chamfer(points[presence], batch['points'][presence],
                                   mask[presence], batch['mask'][presence]).mean()
    assert torch.isfinite(loss)
    loss.backward()
    for grad in (top.grad, bottom.grad, decoder.coarse_xyz.weight.grad,
                 decoder.fold[-1].weight.grad, decoder.condition_projection.weight.grad):
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
    assert (top.grad[~presence] == 0).all()
    assert (bottom.grad[~presence] == 0).all()


def test_custom_tier_and_all_empty_clip():
    decoder = RadarFoldingDecoder(width=24, heads=4, coarse_points=4, count_levels=(1, 9))
    top = torch.randn(2, 1, 4, 64)
    bottom = torch.randn(2, 1, 16, 64)
    budget = torch.tensor([1, 9])
    presence = torch.tensor([[True], [True]])
    points, mask, (coarse, coarse_mask) = decoder(top, bottom, budget, presence, return_coarse_details=True)
    assert points.shape == (2, 1, 9, 3)
    assert coarse.shape == (2, 1, 4, 3)
    assert torch.equal(coarse_mask.sum(-1).flatten(), torch.tensor([1, 4]))
    assert (coarse[~coarse_mask] == 0).all()
    assert torch.equal(mask.sum(-1).squeeze(-1), budget)

    points, mask = decoder(top, bottom, budget, torch.zeros_like(presence))
    assert not mask.any() and (points == 0).all()
    points.sum().backward()
    assert (decoder.coarse_xyz.weight.grad == 0).all()

    with pytest.raises(ValueError, match='fit output_size'):
        decoder(top, bottom, budget, presence, output_size=8)


def test_regional_folding_reserves_only_predicted_points_and_splits_remainder():
    decoder = RadarFoldingDecoder(width=12, heads=3, condition_dim=12, coarse_points=4,
                                  count_levels=(4, 8), region_queries=2)
    top = torch.zeros(2, 2, 4, 64)
    bottom = torch.zeros(2, 2, 16, 64)
    budget = torch.tensor([4, 8])
    presence = torch.tensor([[True, True], [True, False]])
    conditions = torch.zeros(2, 2, 2, 12)
    bias = torch.zeros(2, 2, 2, 2)
    centers = torch.tensor([[1., 0., 0.], [2., 0., 0.], [3., 0., 0.], [4., 0., 0.]])
    decoder.coarse_xyz.register_forward_hook(lambda _, inputs, out: centers.expand_as(out))

    def preferred_count(_, inputs, logits):
        # First regional query asks for two slots and is capped to one at budget four.
        return logits.new_tensor([[0, 1, 2], [2, 1, 0]]).expand_as(logits)

    with torch.no_grad():
        decoder.fold[-1].weight.zero_()
        decoder.fold[-1].bias.zero_()
        handle = decoder.region_count_head.register_forward_hook(preferred_count)
        points, mask, (coarse, coarse_mask) = decoder(top, bottom, budget, presence,
            condition=conditions, region_bias=bias, return_coarse_details=True)
        assert torch.equal(coarse_mask, torch.tensor([[[True, False, True, True], [True, False, True, True]],
                                                    [[True, False, True, True], [False, False, False, False]]]))
        torch.testing.assert_close(coarse[0, 0, coarse_mask[0, 0]], centers[[0, 2, 3]])
        torch.testing.assert_close(points[0, 0, mask[0, 0]], centers[[0, 2, 3, 2]])
        torch.testing.assert_close(points[1, 0], centers[[0, 0, 2, 3, 2, 3, 2, 3]])
        assert torch.equal(mask.sum(-1), torch.tensor([[4, 4], [8, 0]]))
        assert (points[~mask] == 0).all()

        handle.remove()
        decoder.region_count_head.weight.zero_()
        decoder.region_count_head.bias.copy_(-torch.arange(3))
        points, free_mask = decoder(top, bottom, budget, presence, condition=conditions, region_bias=bias)
        assert torch.equal(mask, free_mask)
        torch.testing.assert_close(points[0, 0, free_mask[0, 0]], centers[[2, 3, 2, 3]])
        torch.testing.assert_close(points[1, 0], centers[[2, 3, 2, 3, 2, 3, 2, 3]])


def test_nine_regions_can_leave_the_entire_budget_to_twenty_three_free_queries():
    decoder = RadarFoldingDecoder(width=12, heads=3, condition_dim=12, region_queries=9)
    budget = torch.tensor([32, 64, 128, 256])
    presence = torch.ones(4, 1, dtype=torch.bool)
    centers = torch.arange(32, dtype=torch.float32)[:, None].expand(32, 3)
    decoder.coarse_xyz.register_forward_hook(lambda _, inputs, out: centers.expand_as(out))
    with torch.no_grad():
        decoder.fold[-1].weight.zero_()
        decoder.fold[-1].bias.zero_()
        decoder.region_count_head.weight.zero_()
        decoder.region_count_head.bias.copy_(-torch.arange(9))
        points, mask = decoder(torch.zeros(4, 1, 4, 64), torch.zeros(4, 1, 16, 64),
            budget, presence, condition=torch.zeros(4, 1, 2, 12), region_bias=torch.zeros(4, 1, 9, 2))
    assert torch.equal(mask.sum(-1).flatten(), budget)
    for row, count in enumerate(budget.tolist()):
        expected = centers[9 + torch.arange(count) % 23]
        torch.testing.assert_close(points[row, 0, :count], expected)
