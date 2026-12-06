import copy

import pytest
import torch

from radar_diffusion.rd_angle_model import ANGLE_BINS, RadarRDAngleModel, RDAngleConfig
from radar_diffusion.rd_angle_parts import (
    ARM_GATE_PROTOCOL, OCCUPANCY_LOSS_PROTOCOL, PART_NAMES, BodyPartCoverage, arm_consistency_flags,
    balanced_part_mean, occupancy_losses, part_membership,
)
from radar_diffusion.rd_init import RD_DOPPLER_BINS, RD_TOTAL_CELLS
from radar_diffusion.train_rd_angle import _check_resume_identity, _part_query_pool
from test_rd_angle import _angle_batch


def _skeleton():
    joints = torch.zeros(1, 1, 24, 3)
    joints[0, 0, [3, 12]] = torch.tensor([[0., 0., .2], [0., 0., .6]])
    joints[0, 0, [20, 22]] = torch.tensor([[-.6, 0., .42], [-.75, 0., .42]])
    return joints


def test_poisson_count_distinguishes_empty_part_errors_and_trains_existence():
    skeleton = _skeleton()
    torso = PART_NAMES.index('torso')
    hand = PART_NAMES.index('left_hand')
    truth = torch.tensor([0., 0., .42]).expand(1, 1, 10, 3)
    truth_mask = torch.ones(1, 1, 10, dtype=torch.bool)
    query_mask = torch.ones(1, 1, 20, dtype=torch.bool)
    results = []
    for fraction in (.1, .4):
        parts = torch.zeros(1, 1, 20, len(PART_NAMES))
        parts[..., torso] = 1. - fraction
        parts[..., hand] = fraction
        existence = torch.ones(1, 1, 20, requires_grad=True)
        loss = occupancy_losses(parts, existence, query_mask, torch.zeros(1, 1), truth, truth_mask, skeleton)
        loss['part_count'].backward()
        assert (existence.grad > 0).all()
        results.append(loss['part_count'].item())
    assert results[1] > results[0]


def test_empty_gt_and_residual_occupancy_have_positive_gradients():
    parts = torch.zeros(1, 1, 1, len(PART_NAMES))
    parts[..., PART_NAMES.index('torso')] = 1.
    existence = torch.tensor([[[.7]]], requires_grad=True)
    residual = torch.tensor([[.8]], requires_grad=True)
    loss = occupancy_losses(parts, existence, torch.ones(1, 1, 1, dtype=torch.bool), residual,
                            torch.zeros(1, 1, 1, 3), torch.zeros(1, 1, 1, dtype=torch.bool), _skeleton())
    loss['part_count'].backward()
    assert loss['part_count'] > 0
    assert existence.grad.item() > 0 and residual.grad.item() > 0
    assert torch.isfinite(loss['part_mass'])


def test_prethreshold_pool_recovers_missed_gt_and_accounts_for_all_rd_mass():
    n = RD_DOPPLER_BINS
    gt = torch.tensor([[[20 * n + 10]]])
    logits = torch.full((1, 1, n, n), -8., requires_grad=True)
    probs = logits.sigmoid()
    batch = dict(gt_ids=gt)
    no_prediction = torch.full((1, 1, 1), RD_TOTAL_CELLS)
    pool, _, target_mask, context, existence, residual = _part_query_pool(
        batch, dict(probs=probs), no_prediction, torch.zeros(1, 1, 1, 3),
        torch.zeros(1, 1, 1, dtype=torch.bool), .25, 2)
    assert (pool == gt.item()).any()
    assert not context.any() and not target_mask.any()
    torch.testing.assert_close(existence.sum(-1) + residual, probs.sum((-1, -2)))
    parts = torch.zeros(*pool.shape, len(PART_NAMES))
    parts[..., PART_NAMES.index('torso')] = 1.
    truth = torch.tensor([0., 0., .42]).reshape(1, 1, 1, 3)
    losses = occupancy_losses(parts, existence, pool < RD_TOTAL_CELLS, residual,
                             truth, torch.ones(1, 1, 1, dtype=torch.bool), _skeleton())
    losses['part_count'].backward()
    # Even though the decoder selected nothing, the GT cell is encouraged to appear.
    assert logits.grad.flatten()[gt.item()] < 0
    omitted = torch.ones_like(probs, dtype=torch.bool).flatten()
    omitted[pool[pool < RD_TOTAL_CELLS]] = False
    assert (logits.grad.flatten()[omitted] > 0).all()


@pytest.mark.parametrize('temperature', [1., .5])
def test_full_part_mass_and_gradients_match_exhaustive_angle_grid(temperature):
    torch.manual_seed(11)
    model = RadarRDAngleModel(RDAngleConfig(8, 4, 1., width=16, mode='logits'))
    features = torch.randn(1, 1, 2, 16, requires_grad=True)
    azimuth = model.azimuth_head(features)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    origin = torch.tensor([[[[0., 0., 1.4]]]])
    radius = torch.tensor([[[1., 1.1]]])
    skeleton = _skeleton()
    exact = model._part_probabilities(features, azimuth, mask, origin, radius, skeleton, temperature)
    az_grid = torch.arange(ANGLE_BINS).repeat_interleave(ANGLE_BINS)
    el_grid = torch.arange(ANGLE_BINS).repeat(ANGLE_BINS)
    direction = model._grid_direction(az_grid, el_grid)
    points = origin[..., None, :] + radius[..., None, None] * direction
    labels = part_membership(points.flatten(2, 3), skeleton).argmax(-1).reshape(1, 1, 2, -1)
    elevations = model._elevation_logits(features[..., None, :], torch.arange(ANGLE_BINS))
    joint = ((azimuth / temperature).softmax(-1)[..., :, None]
             * (elevations / temperature).softmax(-1)).flatten(-2)
    brute = joint.new_zeros((*mask.shape, len(PART_NAMES))).scatter_add(-1, labels, joint)
    torch.testing.assert_close(exact, brute, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(exact.sum(-1), torch.ones_like(radius))
    coefficients = torch.arange(len(PART_NAMES), dtype=torch.float32)
    exact_grad, = torch.autograd.grad((exact * coefficients).sum(), features, retain_graph=True)
    brute_grad, = torch.autograd.grad((brute * coefficients).sum(), features)
    torch.testing.assert_close(exact_grad, brute_grad, atol=2e-6, rtol=2e-4)
    assert exact_grad.abs().sum() > 0


def test_auxiliary_queries_preserve_main_context_and_balanced_ce():
    torch.manual_seed(3)
    model = RadarRDAngleModel(RDAngleConfig(8, 4, 1., width=16, mode='logits'))
    batch, detector, cells = _angle_batch()
    batch['gt_ids'] = cells
    batch['gt_xyzv'] = torch.cat((batch['center'][:, :, None], torch.zeros(1, 2, 1, 1)), -1)
    target = batch['center'][:, :, None]
    original = model(batch, detector, cells, target_xyz=target, return_angle_candidates=True)
    pool = torch.cat((cells, (cells + RD_DOPPLER_BINS).clamp_max(RD_TOTAL_CELLS)), -1)
    context = torch.zeros_like(pool, dtype=torch.bool)
    context[..., 0] = cells[..., 0] < RD_TOTAL_CELLS
    target_mask = context.clone()
    augmented = model(batch, detector, pool, target_xyz=target.expand(-1, -1, 2, -1),
                      target_mask=target_mask, context_mask=context, return_angle_candidates=True)
    torch.testing.assert_close(original['losses']['loss'], augmented['losses']['loss'])
    torch.testing.assert_close(original['angle_weights'][..., 0, :], augmented['angle_weights'][..., 0, :])
    errors = torch.tensor([[[1., 1., 1., 9.]]])
    labels = torch.tensor([[[0, 0, 0, 1]]])
    assert balanced_part_mean(errors, torch.ones_like(labels, dtype=torch.bool), labels) == 5.


def test_loss_migration_only_allows_body_loss_changes():
    identity = dict(model={'width': 16}, cache='abc', batch_size=8,
                    body_parts={'loss_protocol': OCCUPANCY_LOSS_PROTOCOL})
    saved = dict(protocol='radar_rd_angle_v2', identity=identity | {'body_parts': {'candidate_pool': 'old'}})
    _check_resume_identity(saved, identity, True)
    with pytest.raises(ValueError):
        _check_resume_identity(saved, identity, False)
    changed = copy.deepcopy(identity)
    changed['batch_size'] = 4
    with pytest.raises(ValueError):
        _check_resume_identity(saved, changed, True)


def test_resume_rejects_a_checkpoint_trained_without_the_arm_gate():
    identity = dict(model={'width': 16}, cache='abc', batch_size=8,
                    body_parts={'loss_protocol': OCCUPANCY_LOSS_PROTOCOL, 'arm_gate': ARM_GATE_PROTOCOL})
    saved = dict(protocol='radar_rd_angle_v2',
                 identity=identity | {'body_parts': {'loss_protocol': OCCUPANCY_LOSS_PROTOCOL}})
    with pytest.raises(ValueError):
        _check_resume_identity(saved, identity, False)
    _check_resume_identity(saved, identity, True)


def test_unmatched_soft_targets_supervise_cells_without_a_one_to_one_target():
    torch.manual_seed(3)
    model = RadarRDAngleModel(RDAngleConfig(8, 4, 1., width=16, mode='logits'))
    batch, detector, _ = _angle_batch()
    cell = 30 * RD_DOPPLER_BINS
    ids = torch.tensor([[[cell + 10, cell + 12], [cell + 10, cell + 12]]])
    batch['gt_ids'] = torch.tensor([[[cell + 11], [cell + 11]]])
    point = torch.tensor([.1, .05, 1.]).expand(1, 2, 1, 3)
    batch['gt_xyzv'] = torch.cat((point, torch.zeros(1, 2, 1, 1)), -1)
    target_mask = torch.tensor([[[True, False], [True, False]]])
    plain = model(batch, detector, ids, target_xyz=point.expand(-1, -1, 2, -1), target_mask=target_mask)
    soft = model(batch, detector, ids, target_xyz=point.expand(-1, -1, 2, -1), target_mask=target_mask,
                 unmatched_soft_weight=.5)
    assert 'unmatched_soft_az_ce' not in plain['losses']
    assert soft['unmatched_soft_cells'] == 2
    assert soft['losses']['unmatched_soft_az_ce'] > 0 and soft['losses']['unmatched_soft_el_ce'] > 0
    assert torch.isfinite(soft['losses']['loss']) and soft['losses']['loss'] > plain['losses']['loss']
    soft['losses']['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.azimuth_head.parameters() if p.grad is not None)
    # A cell far from every measured return keeps no soft target.
    far = model(batch, detector, ids, target_xyz=point.expand(-1, -1, 2, -1), target_mask=target_mask,
                unmatched_soft_weight=.5, unmatched_soft_min_mass=2.)
    assert 'unmatched_soft_az_ce' not in far['losses']


def test_unmatched_soft_targets_stay_finite_for_bins_invalid_under_the_conditioning_azimuth():
    torch.manual_seed(3)
    model = RadarRDAngleModel(RDAngleConfig(8, 4, 1., width=16, mode='logits'))
    batch, detector, _ = _angle_batch()
    cell = 30 * RD_DOPPLER_BINS
    ids = torch.tensor([[[cell + 10, cell + 11], [cell + 10, cell + 11]]])
    batch['gt_ids'] = torch.tensor([[[cell + 11, cell + 13], [cell + 11, cell + 13]]])
    origin = batch['radar_origin'][0]
    # (azimuth 40, elevation 10) dominates; (azimuth 10, elevation 55) is valid on its own but
    # invalid once the elevation head is conditioned on azimuth 40.
    near = origin + 1.5 * torch.tensor([.643, .174, -.746])
    far = origin + 1.5 * torch.tensor([.174, .819, -.547])
    gt = torch.stack((near, far))[None, None].expand(1, 2, 2, 3).contiguous()
    batch['gt_xyzv'] = torch.cat((gt, torch.zeros(1, 2, 2, 1)), -1)
    target_mask = torch.tensor([[[True, False], [True, False]]])
    out = model(batch, detector, ids, target_xyz=gt[:, :, :1].expand(-1, -1, 2, -1), target_mask=target_mask,
                unmatched_soft_weight=.5)
    assert out['unmatched_soft_cells'] == 2
    assert torch.isfinite(out['losses']['unmatched_soft_el_ce'])
    assert torch.isfinite(out['losses']['loss'])


def test_empty_gt_metrics_count_false_positives_conditionally():
    report = BodyPartCoverage()
    torso = PART_NAMES.index('torso')
    point = torch.zeros(1, 3)
    label = torch.tensor([torso])
    report.add('sequence', point, label, point[:0], label[:0])
    report.add('sequence', point, label, point, label)
    row = report.report()['per_part']['torso']['sequence_macro']
    assert row['empty_gt_pred_points']['mean'] == 1.
    assert row['empty_gt_false_positive_rate']['mean'] == 1.


def _arm_skeleton(raised):
    joints = torch.zeros(1, 1, 24, 3)
    joints[0, 0, 15] = torch.tensor([0., 0., 1.6])
    joints[0, 0, [16, 17]] = torch.tensor([[-.2, 0., 1.4], [.2, 0., 1.4]])
    wrist_z, hand_z = (1.9, 2.0) if raised else (.9, .85)
    joints[0, 0, [20, 21]] = torch.tensor([[-.2, 0., wrist_z], [.2, 0., wrist_z]])
    joints[0, 0, [22, 23]] = torch.tensor([[-.2, 0., hand_z], [.2, 0., hand_z]])
    return joints


def test_arm_gate_flags_raised_arms_that_miss_the_highest_returns():
    joints = _arm_skeleton(raised=True)
    far = torch.zeros(1, 1, 10, 3)
    far[..., 2] = 1.
    mask = torch.ones(1, 1, 10, dtype=torch.bool)
    flags, stats = arm_consistency_flags(far, mask, joints)
    assert flags.item() and stats['arm_elevation_deg'].item() > 20
    assert stats['top_to_hand_m'].item() > .35

    near = far.clone()
    near[0, 0, -1] = torch.tensor([.2, 0., 2.])
    assert not arm_consistency_flags(near, mask, joints)[0].item()


def test_arm_gate_flags_returns_above_the_head_when_the_arms_are_down():
    joints = _arm_skeleton(raised=False)
    points = torch.zeros(1, 1, 12, 3)
    points[..., 2] = 2.
    flags, stats = arm_consistency_flags(points, torch.ones(1, 1, 12, dtype=torch.bool), joints)
    assert flags.item() and stats['points_above_head'].item() == 12
    assert not arm_consistency_flags(points[..., :5, :], torch.ones(1, 1, 5, dtype=torch.bool), joints)[0].item()
    assert not arm_consistency_flags(points, torch.zeros(1, 1, 12, dtype=torch.bool), joints)[0].item()


def test_gated_frames_leave_the_part_losses():
    skeleton = _skeleton().repeat(2, 1, 1, 1)
    torso = PART_NAMES.index('torso')
    truth = torch.zeros(2, 1, 4, 3)
    truth[..., 2] = .42
    truth_mask = torch.ones(2, 1, 4, dtype=torch.bool)
    query_mask = torch.ones(2, 1, 6, dtype=torch.bool)
    parts = torch.zeros(2, 1, 6, len(PART_NAMES))
    parts[0, ..., torso] = 1.
    parts[1, ..., PART_NAMES.index('left_hand')] = 1.
    existence = torch.ones(2, 1, 6)
    residual = torch.zeros(2, 1)
    first = occupancy_losses(parts[:1], existence[:1], query_mask[:1], residual[:1],
                             truth[:1], truth_mask[:1], skeleton[:1])
    gated = occupancy_losses(parts, existence, query_mask, residual, truth, truth_mask, skeleton,
                             frame_weight=torch.tensor([[1.], [0.]]))
    torch.testing.assert_close(gated['part_count'], first['part_count'])
    torch.testing.assert_close(gated['part_mass'], first['part_mass'])

    errors = torch.tensor([[[1., 1.]], [[9., 9.]]])
    labels = torch.tensor([[[0, 0]], [[0, 0]]])
    mask = torch.ones_like(labels, dtype=torch.bool)
    assert balanced_part_mean(errors, mask, labels) == 5.
    assert balanced_part_mean(errors, mask, labels, torch.tensor([[True], [False]])) == 1.
    assert balanced_part_mean(errors, mask, labels, torch.tensor([[False], [False]])) == 0.


def test_model_forward_accepts_a_part_frame_mask():
    torch.manual_seed(3)
    model = RadarRDAngleModel(RDAngleConfig(8, 4, 1., width=16, mode='logits'))
    batch, detector, cells = _angle_batch()
    batch['gt_ids'] = cells
    batch['gt_xyzv'] = torch.cat((batch['center'][:, :, None], torch.zeros(1, 2, 1, 1)), -1)
    target = batch['center'][:, :, None]
    full = model(batch, detector, cells, target_xyz=target, part_balanced_ce=True)
    gated = model(batch, detector, cells, target_xyz=target, part_balanced_ce=True,
                  part_frame_mask=torch.zeros(1, 2, dtype=torch.bool))
    assert full['losses']['loss'] > 0
    assert gated['losses']['loss'] == 0.
