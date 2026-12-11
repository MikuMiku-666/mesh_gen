import math
from pathlib import Path

import numpy as np
import pytest
import torch

from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.rd_angle_data import aligned_points, lookup_cells, match_angle_targets, pack_query_cells
from radar_diffusion.rd_angle_model import (
    ANGLE_MAX_DEGREES, RadarRDAngleCVAE, RadarRDAngleModel, RDAngleConfig, lower_direction,
    refine_direction,
)
from radar_diffusion.rd_init import RD_TOTAL_CELLS, RD_DOPPLER_BINS, RD_ZERO_DOPPLER


def test_exact_alignment_keeps_raw_rows_and_rejects_ambiguous_cells():
    origin = np.array([0., 0., 2.404])
    close = [0., 0., origin[2] - 10 * RANGE_STEP, 0.]
    far = [0., 0., origin[2] - 20 * RANGE_STEP, -3 * VELOCITY_STEP]
    ids = np.array([10, 20]) * RD_DOPPLER_BINS + np.array([RD_ZERO_DOPPLER, RD_ZERO_DOPPLER - 3])
    np.testing.assert_allclose(aligned_points([far, [0.] * 4, close], origin, ids), [close, far])
    with pytest.raises(ValueError, match='one-to-one'):
        aligned_points([far, close, close], origin, ids)


def test_epoch_budget_keeps_partial_batches_and_three_joint_pred_epochs():
    from tools.run_rd_angle_parts_epochs import epoch_budget
    from radar_diffusion.sampling import FullEpochBatchSampler

    budget = epoch_budget(5, 2, 1, 1, 3)
    assert budget['steps_per_epoch'] == 3
    assert budget['gt_steps'] == budget['ramp_steps'] == 3
    assert budget['joint_start_step'] == 6
    assert budget['total_steps'] == 15
    sampler = FullEpochBatchSampler(5, 2, seed=1234)
    seen = 0
    for _ in range(5):
        for batch in sampler:
            seen += len(batch)
            sampler.advance()
    assert seen == 25
    assert sampler.epoch == 5
    assert epoch_budget(311157, 2, 1, 1, 3)['total_steps'] == 777895


def test_sparse_queries_keep_empty_frames_and_mask_misses():
    grid = torch.zeros(1, 2, 128, 128, dtype=torch.bool)
    grid[0, 0, 1, 2] = True
    query = pack_query_cells(grid)
    assert query.tolist() == [[[130], [RD_TOTAL_CELLS]]]
    rows, found = lookup_cells(query, torch.ones(1, 2, 1, 4), query)
    assert found.tolist() == [[[True], [False]]]
    assert rows[0, 1].sum() == 0


def test_predicted_queries_reserve_exact_matches_and_mask_unmatched():
    from radar_diffusion.train_rd_angle import _training_queries

    n = RD_DOPPLER_BINS
    # The first prediction cannot steal the following prediction's exact target.
    truth = torch.tensor([[[n + 5, 2 * n + 5, 3 * n, RD_TOTAL_CELLS], [RD_TOTAL_CELLS] * 4]])
    xyzv = torch.arange(32, dtype=torch.float32).reshape(1, 2, 4, 4)
    pred = torch.zeros(1, 2, n, n)
    pred[0, 0, 0, 5] = pred[0, 0, 1, 5] = pred[0, 0, 2, 6] = .5
    pred[0, 0, 2, n - 1] = .5  # A flat-index neighbor would incorrectly wrap to 3 * n.
    pred[0, 1, 1, 1] = .5
    batch = dict(gt_ids=truth, gt_xyzv=xyzv)
    cells, xyz, mask, stats = _training_queries(batch, dict(probs=pred), 1., .25)
    assert cells[0, 0].tolist() == [5, n + 5, 2 * n + 6, 3 * n - 1]
    assert mask.tolist() == [[[False, True, True, False], [False] * 4]]
    torch.testing.assert_close(xyz[0, 0, 1:3], xyzv[0, 0, :2, :3])
    assert xyz[~mask].count_nonzero() == 0
    assert stats['rd_pred_exact'] == 1
    assert stats['rd_pred_displaced'] == 1
    assert stats['rd_pred_unmatched'] == 3

    gt_cells, _, gt_mask, _ = _training_queries(batch, dict(probs=pred), 0., .25)
    torch.testing.assert_close(gt_cells, truth)
    torch.testing.assert_close(gt_mask, truth < RD_TOTAL_CELLS)


def test_adjacent_predictions_cannot_share_one_target():
    n = RD_DOPPLER_BINS
    gt = torch.tensor([[[2 * n + 5]]])
    pred = torch.tensor([[[n + 5, 3 * n + 5]]])
    _, match, exact = match_angle_targets(pred, gt, torch.ones(1, 1, 1, 4))
    assert match.tolist() == [[[False, True]]]
    assert not exact.any()


def test_local_rotation_stays_on_valid_sphere_and_has_finite_gradients():
    raw = torch.tensor([[0., 0.], [9., 9.], [-12., 0.], [.2, -.5]], requires_grad=True)
    correction = torch.tensor([[0., 0.], [5., 5.], [-3., -3.], [9., 9.]], requires_grad=True)
    coarse = lower_direction(raw)
    fine = refine_direction(coarse, correction, 4.)
    torch.testing.assert_close(fine.norm(dim=-1), torch.ones(4))
    assert (fine[..., 2] < 0).all()
    assert (fine[..., :2].abs() <= math.sin(math.radians(80)) + 1e-6).all()
    assert ((fine - coarse).norm(dim=-1) <= 2 * math.sin(math.radians(2)) + 1e-6).all()
    fine.sum().backward()
    assert raw.grad.isfinite().all() and correction.grad.isfinite().all()


def _angle_batch(doppler_bin=RD_ZERO_DOPPLER):
    identifier = 30 * RD_DOPPLER_BINS + doppler_bin
    cells = torch.tensor([[[identifier], [RD_TOTAL_CELLS]]])
    batch = dict(
        surface_features=torch.zeros(1, 2, 48, 22), joint_features=torch.zeros(1, 2, 1, 24, 17),
        physics_region_features=torch.zeros(1, 2, 48, 13), features=torch.zeros(1, 2, 1, 8),
        center=torch.ones(1, 2, 3), radar_origin=torch.tensor([[0., 0., 2.404]]),
        rd_init=torch.zeros(1, 2, 8, 128, 128), rd_init_cells=torch.full_like(cells, RD_TOTAL_CELLS),
        rd_init_anchors=torch.zeros(1, 2, 1, 4),
    )
    detector = dict(rd_features=900. * torch.randn(1, 2, 4, 128, 128), probs=torch.full((1, 2, 128, 128), .5))
    return batch, detector, cells


def test_large_rd_features_do_not_saturate_coarse_angle_or_cell_prior():
    torch.manual_seed(1)
    model = RadarRDAngleCVAE(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16))
    batch, detector, cells = _angle_batch()
    result = model(batch, detector, cells, target_xyz=batch['center'][:, :, None],
                   target_mask=cells < RD_TOTAL_CELLS, beta=.02)
    assert result['mask'].tolist() == [[[True], [False]]]
    assert result['coarse_direction'][0, 0, 0, 2] < -.25
    assert result['losses']['cell_kl'] < 5.
    result['losses']['loss'].backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


def test_logits_teacher_forcing_and_valid_directions():
    model = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='logits'))
    batch, detector, cells = _angle_batch(RD_ZERO_DOPPLER + 12)
    direction = torch.tensor([math.sin(math.radians(80)), 0., -math.cos(math.radians(80))])
    origin = batch['radar_origin'][:, None, None, :]
    target = (origin + 30 * RANGE_STEP * direction).expand(1, 2, 1, 3)
    valid = cells < RD_TOTAL_CELLS
    result = model(batch, detector, cells, target_xyz=target, target_mask=valid)
    assert result['losses']['loss'].isfinite()
    result['losses']['loss'].backward()
    assert model.azimuth_head.weight.grad.isfinite().all()
    assert model.elevation_head[-1].weight.grad.isfinite().all()

    with torch.no_grad():
        model.azimuth_head.weight.zero_()
        model.azimuth_head.bias[-1] = 100.
        model.elevation_head[-1].weight.zero_()
        model.elevation_head[-1].bias[ANGLE_MAX_DEGREES] = 50.
        model.elevation_head[-1].bias[-1] = 100.  # Both axes at 80 degrees is outside the unit disk.
        for sample in (False, True):
            result = model(batch, detector, cells, sample_angles=sample,
                           generator=torch.Generator().manual_seed(2))
            assert torch.equal(result['mask'], valid)
            torch.testing.assert_close(result['direction'][valid], direction[None])
            torch.testing.assert_close(result['xyz'][valid], target[valid])
            torch.testing.assert_close(result['velocity'][valid], torch.tensor([12 * VELOCITY_STEP]))


def test_part_candidate_weights_reach_both_angle_heads_without_a_matched_label():
    torch.manual_seed(9)
    model = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='logits'))
    batch, detector, cells = _angle_batch()
    output = model(batch, detector, cells, target_xyz=batch['center'][:, :, None],
                   target_mask=torch.zeros_like(cells, dtype=torch.bool), return_angle_candidates=True)
    assert output['losses']['loss'] == 0.
    candidates = output['angle_candidates'][output['mask']]
    weights = output['angle_weights'][output['mask']]
    assert output['angle_candidate_mask'][output['mask']].all()
    assert (weights.sum(-1) > 0.).all() and (weights.sum(-1) <= 1. + 1e-6).all()
    direction = candidates - batch['radar_origin'][:, None, :]
    torch.testing.assert_close(direction.norm(dim=-1), torch.full_like(weights, 30 * RANGE_STEP))
    (weights * (direction @ direction.new_tensor([.3, 1., .1]))).sum().backward()
    for head in (model.azimuth_head, model.elevation_head[-1]):
        assert head.bias.grad.isfinite().all()
        assert head.bias.grad.abs().sum() > 0.


def test_gt_part_candidates_rescue_sharp_peak_without_duplicate_double_counting():
    from radar_diffusion.rd_angle_parts import PART_NAMES, distribution_losses, part_membership

    torch.manual_seed(4)
    model = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='logits'))
    with torch.no_grad():
        model.azimuth_head.weight.zero_()
        model.azimuth_head.bias.zero_()
        model.azimuth_head.bias[ANGLE_MAX_DEGREES - 3:ANGLE_MAX_DEGREES + 1] = torch.tensor([3., 4., 5., 6.])
        model.elevation_head[-1].weight.zero_()
        model.elevation_head[-1].bias.zero_()
        model.elevation_head[-1].bias[ANGLE_MAX_DEGREES - 3:ANGLE_MAX_DEGREES + 1] = torch.tensor([2.8, 3., 3.5, 4.])
        model.elevation_head[-1].bias[25 + ANGLE_MAX_DEGREES] = 2.5

    batch, detector, cells = _angle_batch()
    origin = batch['radar_origin'][:, None, None, :]
    r_query = 30 * RANGE_STEP
    torso_dir = torch.tensor([0., 0., -1.])
    hand_az_deg, hand_el_deg = -45, 25
    hand_az_id = hand_az_deg + ANGLE_MAX_DEGREES
    hand_el_id = hand_el_deg + ANGLE_MAX_DEGREES
    sx, sy = math.sin(math.radians(hand_az_deg)), math.sin(math.radians(hand_el_deg))
    hand_dir = torch.tensor([sx, sy, -math.sqrt(1. - sx * sx - sy * sy)])

    torso_xyz = origin[0, 0, 0] + r_query * torso_dir
    hand_xyz = origin[0, 0, 0] + (32 * RANGE_STEP) * hand_dir
    far_xyz = origin[0, 0, 0] + (35 * RANGE_STEP) * torch.tensor([math.sin(math.radians(55)), 0., -math.cos(math.radians(55))])

    gt_ids = torch.tensor([[
        [30 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER,
         32 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER + 3,
         35 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER],
        [RD_TOTAL_CELLS, RD_TOTAL_CELLS, RD_TOTAL_CELLS],
    ]])
    gt_xyz = torch.stack((torso_xyz, hand_xyz, far_xyz)).expand(1, 2, 3, 3)
    batch['gt_ids'] = gt_ids
    batch['gt_xyzv'] = torch.cat((gt_xyz, torch.zeros(1, 2, 3, 1)), dim=-1)

    joints = torch.full((1, 2, 24, 3), 10.)
    joints[:, :, 3] = torso_xyz + torch.tensor([0., 0., -.2])
    joints[:, :, 12] = torso_xyz + torch.tensor([0., 0., .2])
    joints[:, :, [20, 22]] = torch.stack((hand_xyz + torch.tensor([-.08, 0., 0.]), hand_xyz + torch.tensor([.08, 0., 0.])))
    assert PART_NAMES[int(part_membership(hand_xyz[None, None, None], joints).argmax(-1)[0, 0, 0])] == 'left_hand'

    output = model(batch, detector, cells, target_xyz=batch['center'][:, :, None],
                   target_mask=torch.zeros_like(cells, dtype=torch.bool), return_angle_candidates=True)
    cand_mask = output['angle_candidate_mask'][0, 0, 0]
    cand_xyz = output['angle_candidates'][0, 0, 0]
    cand_weights = output['angle_weights'][0, 0, 0]
    assert cand_weights.sum() <= 1. + 1e-6
    assert torch.equal(cand_weights[~cand_mask], torch.zeros_like(cand_weights[~cand_mask]))

    cand_dir = torch.nn.functional.normalize(cand_xyz - origin[0, 0, 0], dim=-1)
    # Peak (0, 0) appears in model Top-4x4; duplicate GT (0, 0) must be masked out.
    is_peak = cand_dir.sub(torso_dir).norm(dim=-1) < 1e-4
    assert int((is_peak & cand_mask).sum()) == 1
    # Nearby GT hand angle enters with exact unnormalized joint probability.
    is_hand = cand_dir.sub(hand_dir).norm(dim=-1) < 1e-4
    assert int((is_hand & cand_mask).sum()) == 1
    # Out-of-window GT (|dr| = 5 > 3) is excluded.
    far_dir = torch.nn.functional.normalize(far_xyz - origin[0, 0, 0], dim=-1)
    assert not ((cand_dir.sub(far_dir).norm(dim=-1) < 1e-4) & cand_mask).any()

    az_prob = model.azimuth_head.bias.float().softmax(-1)[hand_az_id]
    feat = torch.zeros(1, 1, 1, 16)
    el_prob = model._elevation_logits(feat, torch.tensor([[[hand_az_id]]])).float().softmax(-1)[0, 0, 0, hand_el_id]
    torch.testing.assert_close(cand_weights[is_hand & cand_mask][0], az_prob * el_prob)

    output['angle_weights'].retain_grad()
    losses = distribution_losses(
        output['angle_candidates'], output['angle_weights'], output['mask'],
        batch['gt_xyzv'][..., :3], batch['gt_ids'] < RD_TOTAL_CELLS,
        joints, coverage=True, candidate_mask=output['angle_candidate_mask'])
    sum(losses.values()).backward()
    assert model.azimuth_head.bias.grad.isfinite().all()
    assert model.elevation_head[-1].bias.grad.isfinite().all()
    assert model.azimuth_head.bias.grad[hand_az_id] < 0.
    # The elevation bias is shared across azimuths, including competing torso candidates.
    # Check the rescued hand probability directly and both heads' gradient connection.
    assert output['angle_weights'].grad[0, 0, 0, is_hand & cand_mask].item() < 0.
    assert model.elevation_head[-1].weight.grad.abs().sum() > 0.


def test_unnormalized_part_weights_preserve_mass_count_sign_and_raw_coverage():
    from radar_diffusion.rd_angle_parts import PART_NAMES, distribution_losses, part_membership

    joints = torch.full((1, 1, 24, 3), 10.)
    joints[0, 0, [3, 12]] = torch.tensor([[0., 0., .2], [0., 0., .6]])
    joints[0, 0, [20, 22]] = torch.tensor([[-.6, 0., .42], [-.75, 0., .42]])
    torso = torch.tensor([0., 0., .42])
    hand = torch.tensor([-.70, 0., .42])
    labels = part_membership(torch.stack((torso, hand))[None, None], joints).argmax(-1)[0, 0]
    assert [PART_NAMES[i] for i in labels.tolist()] == ['torso', 'left_hand']

    # GT: 1 torso, 2 hand (shares 1/3 torso, 2/3 hand).
    reference = torch.stack((torso, hand, hand))[None, None]
    reference_mask = torch.ones(1, 1, 3, dtype=torch.bool)
    # 3 queries, each capturing 0.4 total unnormalized probability (0.35 torso + 0.05 hand -> 7/8 torso, 1/8 hand).
    candidates = torch.stack((torso, hand)).expand(1, 1, 3, 2, 3)
    raw = torch.tensor([[[[0.35, 0.05], [0.35, 0.05], [0.35, 0.05]]]], requires_grad=True)
    losses = distribution_losses(candidates, raw, torch.ones(1, 1, 3, dtype=torch.bool),
                                 reference, reference_mask, joints, coverage=True)

    # Mass and count must push over-represented torso DOWN (+grad) and under-represented hand UP (-grad).
    mass_grad, = torch.autograd.grad(losses['part_mass'], raw, retain_graph=True)
    count_grad, = torch.autograd.grad(losses['part_count'], raw, retain_graph=True)
    assert (mass_grad[0, 0, :, 0] > 0.).all() and (mass_grad[0, 0, :, 1] < 0.).all()
    assert (count_grad[0, 0, :, 0] > 0.).all() and (count_grad[0, 0, :, 1] < 0.).all()

    # Coverage must use raw unnormalized weights (not normalized to 1.0).
    expected_cov = (1. * torch.exp(torch.tensor(-3 * 0.35)) + 3. * torch.exp(torch.tensor(-3 * 0.05))) / 4.
    torch.testing.assert_close(losses['part_coverage'], expected_cov)


def test_part_losses_reward_hand_returns_and_ignore_padding():
    from radar_diffusion.rd_angle_parts import BodyPartCoverage, PART_NAMES, distribution_losses, part_membership

    joints = torch.full((1, 2, 24, 3), 10.)
    joints[..., [16, 18, 20, 22], :] = torch.tensor([[-.8, 0., 0.], [-.6, 0., 0.], [-.4, 0., 0.], [-.2, 0., 0.]])
    hand = torch.tensor([-.25, 0., 0.])
    far = torch.tensor([0., 0., -1.])
    reference = hand.expand(1, 2, 1, 3)
    candidates = torch.stack((far, hand)).expand(1, 2, 2, 2, 3)
    query_mask = torch.tensor([[[True, False], [False, False]]])
    reference_mask = torch.ones(1, 2, 1, dtype=torch.bool)
    scores = torch.zeros(1, 2, 2, 2, requires_grad=True)
    losses = distribution_losses(candidates, scores.softmax(-1), query_mask, reference, reference_mask,
                                 joints, coverage=True)
    improved = distribution_losses(candidates, torch.tensor([.1, .9]).expand_as(scores), query_mask,
                                   reference, reference_mask, joints, coverage=True)
    assert all(improved[key] < value for key, value in losses.items())
    count_grad, = torch.autograd.grad(losses['part_count'], scores, retain_graph=True)
    assert count_grad[0, 0, 0, 1] < 0.
    assert count_grad[~query_mask].count_nonzero() == 0
    sum(losses.values()).backward()
    assert scores.grad[0, 0, 0, 1] < 0.
    assert scores.grad[~query_mask].count_nonzero() == 0

    label = part_membership(reference, joints).argmax(-1)[0, 0]
    assert PART_NAMES[int(label)] == 'left_hand'
    report = BodyPartCoverage()
    report.add('empty_prediction', far[None][:0], label[:0], hand[None], label)
    report.add('hit_and_empty_gt', hand[None], label, hand[None], label)
    report.add('hit_and_empty_gt', far[None][:0], label[:0], hand[None][:0], label[:0])
    assert report.report()['distal_recall_10cm'] == .5


def test_part_count_detects_excess_points_at_matching_shares():
    from radar_diffusion.rd_angle_parts import PART_NAMES, distribution_losses

    joints = torch.full((1, 1, 24, 3), 10.)
    joints[..., [20, 22], :] = torch.tensor([[-.4, 0., 0.], [-.2, 0., 0.]])
    hand = torch.tensor([-.25, 0., 0.])
    reference = hand.expand(1, 1, 1, 3)
    candidates = hand.expand(1, 1, 2, 1, 3)
    weights = torch.ones(candidates.shape[:-1])
    reference_mask = torch.ones(reference.shape[:-1], dtype=torch.bool)

    matched = distribution_losses(candidates, weights, torch.tensor([[[True, False]]]),
                                  reference, reference_mask, joints, coverage=False)
    excess = distribution_losses(candidates, weights, torch.tensor([[[True, True]]]),
                                 reference, reference_mask, joints, coverage=False)
    torch.testing.assert_close(excess['part_mass'], matched['part_mass'])
    assert matched['part_count'] == 0.
    torch.testing.assert_close(excess['part_count'], torch.tensor(1. / len(PART_NAMES)))


def test_part_coverage_weights_hand_pelvis_arms_legs_and_torso():
    from radar_diffusion.rd_angle_parts import BodyPartCoverage, PART_NAMES, distribution_losses, part_membership

    joints = torch.full((1, 1, 24, 3), 10.)
    joints[0, 0, [0, 1, 2, 3, 12, 15]] = torch.tensor([
        [0., 0., 0.], [-.12, 0., 0.], [.12, 0., 0.], [0., 0., .20], [0., 0., .60], [0., 0., .8],
    ])
    joints[0, 0, [4, 5, 16, 18, 20, 22]] = torch.tensor([
        [-.12, 0., -.40], [.12, 0., -.40], [-.2, 0., .50], [-.4, 0., .45], [-.6, 0., .42], [-.75, 0., .42],
    ])
    joints[0, 0, [7, 8, 10, 11]] = torch.tensor([
        [-.12, 0., -.80], [.12, 0., -.80], [-.12, .08, -.82], [.12, .08, -.82],
    ])
    points = torch.tensor([
        [-.7, 0., .42], [0., -.07, 0.], [0., 0., .42], [-.50, 0., .435],
        [-.30, 0., .475], [-.12, 0., -.20], [-.12, 0., -.60],
    ])
    labels = part_membership(points[None, None], joints).argmax(-1)[0, 0]
    assert [PART_NAMES[i] for i in labels.tolist()] == [
        'left_hand', 'pelvis', 'torso', 'left_forearm', 'left_upper_arm', 'left_thigh', 'left_shin',
    ]

    # One GT point in each sparse part, ten torso points, and one eligible candidate per part.
    reference = points.repeat_interleave(torch.tensor([1, 1, 10, 1, 1, 1, 1]), dim=0)[None, None]
    candidates = torch.stack((points, torch.full_like(points, -3.)), dim=1)[None, None]
    probs = torch.tensor([.1, .5, .9, .2, .3, .4, .6])
    weights = torch.stack((probs, 1. - probs), dim=-1)[None, None]
    losses = distribution_losses(candidates, weights, torch.ones(candidates.shape[:3], dtype=torch.bool),
                                 reference, torch.ones(reference.shape[:3], dtype=torch.bool), joints, coverage=True)
    part_weights = torch.tensor([3., 2., 1., 1.5, 1.25, 1.25, 1.5])
    torch.testing.assert_close(losses['part_coverage'], ((-probs).exp() * part_weights).sum() / part_weights.sum())

    report = BodyPartCoverage()
    report.add('mixed', points[1:5], labels[1:5], points, labels)
    summary = report.report()
    assert summary['per_part']['pelvis']['sequence_macro']['recall_10cm']['mean'] == 1.
    assert summary['priority_parts_with_gt'] == 6
    assert summary['priority_recall_10cm'] == (2. + 1.5 + 1.25) / (3. + 2. + 1.5 + 1.25 + 1.25 + 1.5)


def test_logits_angle_temperature_bounds_and_cli_validation():
    from radar_diffusion.evaluate_rd_angle import main as eval_angle_main

    model = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='logits'))
    batch, detector, cells = _angle_batch(RD_ZERO_DOPPLER + 12)
    valid = cells < RD_TOTAL_CELLS
    with torch.no_grad():
        for temp in (0.5, 2.0):
            result = model(batch, detector, cells, sample_angles=True, angle_temperature=temp,
                           generator=torch.Generator().manual_seed(3))
            direction = result['direction'][valid]
            torch.testing.assert_close(direction.norm(dim=-1), torch.ones(1))
            assert (direction[..., 2] < 0).all()
            assert (direction[..., :2].abs() <= math.sin(math.radians(ANGLE_MAX_DEGREES)) + 1e-6).all()
        for bad_temp in (0.0, -0.5, float('nan'), float('inf')):
            with pytest.raises(ValueError, match='angle_temperature'):
                model(batch, detector, cells, sample_angles=True, angle_temperature=bad_temp)

    for bad_cli in (
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--angle-temperature', '0'],
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--angle-temperature', '0.7'],
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--threshold', '0'],
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--threshold', '1'],
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--threshold', '-0.1'],
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--threshold', 'nan'],
        ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--checkpoint', 'k', '--output', 'o',
         '--threshold', 'inf'],
    ):
        with pytest.raises(SystemExit):
            eval_angle_main(bad_cli)


def test_joint_detector_keeps_the_angle_gradient_through_soft_features():
    from radar_diffusion.train_rd_angle import _joint_features

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logit = torch.nn.Parameter(torch.zeros(()))
            self.feature = torch.nn.Parameter(torch.zeros(4))

        def forward(self, batch, *, return_features):
            assert return_features
            assert batch['rd_gt'].sum() == 1
            return dict(logits=self.logit.expand(1, 2, 128, 128),
                        rd_features=self.feature[None, None, :, None, None].expand(1, 2, 4, 128, 128))

    model = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='logits'))
    batch, _, cells = _angle_batch()
    detector = Detector()
    batch['gt_ids'] = cells
    rd = _joint_features(detector, batch)
    model(batch, rd, cells, target_xyz=batch['center'][:, :, None])['losses']['loss'].backward()
    for parameter in detector.parameters():
        assert parameter.grad.isfinite().all()
        assert parameter.grad.abs().sum() > 0


def test_delayed_joint_unfreeze_and_cli_validation():
    from radar_diffusion.train_rd_angle import _arguments

    base = ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--output', 'o', '--steps', '20', '--mode', 'logits']
    args = _arguments([
        *base, '--rd-pred-start', '0', '--rd-pred-end', '1', '--rd-pred-ramp-steps', '10',
        '--joint-detector-lr', '1e-5', '--part-count-weight', '0.1',
    ])
    assert args.joint_detector_start_step == -1
    assert args.joint_detector_scope == 'full'
    assert args.part_count_weight == .1

    for bad in (
        [*base, '--rd-pred-start', '0', '--rd-pred-end', '1', '--rd-pred-ramp-steps', '0'],
        [*base, '--joint-detector-lr', '1e-5'],
        [*base, '--joint-detector-start-step', '5'],
        [*base, '--rd-pred-end', '0.8', '--rd-pred-ramp-steps', '10', '--joint-detector-lr', '1e-5'],
        [*base, '--rd-gt-only-steps', '5', '--rd-pred-end', '1', '--rd-pred-ramp-steps', '16'],
        [*base, '--rd-gt-only-steps', '5', '--rd-pred-end', '1', '--rd-pred-ramp-steps', '10',
         '--joint-detector-lr', '1e-5', '--joint-detector-start-step', '14'],
        [*base, '--rd-pred-start', '0', '--rd-pred-end', '1', '--rd-pred-ramp-steps', '20',
         '--joint-detector-lr', '1e-5'],
        [*base, '--val-angle-temperature', '0.5'],
        [*base, '--val-samples', '2'],
        [*base, '--part-count-weight', '-.1'],
        [*base, '--mode', 'body', '--part-count-weight', '0.1'],
    ):
        with pytest.raises(SystemExit):
            _arguments(bad)


@pytest.mark.parametrize('part_version', ['legacy', 'occupancy'])
def test_logits_curriculum_delayed_joint_train_and_eval_end_to_end(tmp_path: Path, part_version):
    import json
    from radar_diffusion.evaluate_rd_angle import main as eval_angle_main
    from radar_diffusion.evaluate_rd_detector import main as eval_rd_main
    from radar_diffusion.physics_condition import digest, prepare_training_cache
    from radar_diffusion.prepare import prepare_cache
    from radar_diffusion.prepare_v2 import augment_cache
    from radar_diffusion.train import load_checkpoint_file
    from radar_diffusion.train_rd_angle import main as train_angle_main
    from radar_diffusion.train_rd_detector import main as train_rd_main
    from test_data import build_fake_dataset
    from test_geometry import _synthetic_smpl_asset
    from test_rd_detection import _write_test_origins
    from tools.prepare_physics_cache import main as prepare_physics_main
    from tools.prepare_rd_cache import main as prepare_rd_main

    root, base, split_path = build_fake_dataset(tmp_path / 'work')
    for seq_name in (
        'normal_a_people1_fast_move_walk_001',
        'normal_b_people1_fast_move_walk_001',
        'normal_c_people1_fast_move_walk_001',
    ):
        r1, r2 = 20 * RANGE_STEP, 22 * RANGE_STEP
        x1 = 0.0
        y1 = r1 * math.sin(math.radians(5))
        z1 = 2.404 - r1 * math.cos(math.radians(5))
        v1 = 0.0
        x2 = r2 * math.sin(math.radians(-4))
        y2 = 0.0
        z2 = 2.404 - r2 * math.cos(math.radians(-4))
        v2 = VELOCITY_STEP
        rows = ''.join(f'{i * 0.1},{x1:.6f},{x2:.6f},{y1:.6f},{y2:.6f},{z1:.6f},{z2:.6f},{v1:.6f},{v2:.6f},\n' for i in range(9))
        (root / seq_name / 'pointcloud/pcdata_aligned.csv').write_text(rows, encoding='utf-8')

    prepare_cache(root, split_path, base)
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(smpl_model, columns=8)
    geo = tmp_path / 'geometry'
    augment_cache(base, root, smpl_model, geo, surface_points=6, surface_velocity=True)
    physics = tmp_path / 'visibility'
    assert prepare_physics_main([
        '--base-cache', str(base), '--root', str(root), '--smpl-model', str(smpl_model),
        '--geometry-cache', str(geo), '--output', str(physics),
        '--surface-points', '6', '--supersample', '1',
    ]) == 0
    cache = tmp_path / 'training'
    index = prepare_training_cache(geo, physics, cache)
    origins = _write_test_origins(index, tmp_path / 'origins.csv')
    rd_cache = tmp_path / 'rd_cache'
    assert prepare_rd_main([
        '--cache', str(cache), '--data-root', str(root),
        '--smpl-model', str(smpl_model), '--origins', str(origins),
        '--split', 'train', 'val', 'test', '--supersample', '1', '--workers', '1',
        '--raster-backend', 'numpy', '--output', str(rd_cache),
    ]) == 0

    det_dir = tmp_path / 'detector'
    assert train_rd_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--output', str(det_dir),
        '--device', 'cpu', '--allow-partial-rd', '--clip-frames', '2', '--context-frames', '0',
        '--cond-width', '24', '--cond-heads', '3', '--base-channels', '16',
        '--channel-mults', '1', '1', '2', '2', '--norm-groups', '8', '--bottleneck-heads', '4',
        '--batch-size', '2', '--validation-clips', '2', '--lr-schedule', 'constant',
        '--warmup-steps', '0', '--eval-every', '2', '--save-every', '2', '--steps', '2',
    ]) == 0
    det_ckpt = det_dir / 'last.pt'
    det_hash_before = digest(det_ckpt)

    init_dir = tmp_path / 'angle_init'
    common = [
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--detector', str(det_ckpt),
        '--device', 'cpu', '--allow-partial-rd', '--mode', 'logits',
        '--width', '16', '--heads', '4', '--batch-size', '2', '--validation-clips', '2',
        '--lr-schedule', 'constant', '--warmup-steps', '0', '--eval-every', '2', '--save-every', '2',
        '--log-every', '1', '--threshold', '0.01',
    ]
    if part_version == 'occupancy':
        common.extend(['--part-loss-version', 'occupancy', '--part-pool-topk', '2',
                       '--part-mass-weight', '1', '--part-count-weight', '.1', '--part-coverage-weight', '1'])
    assert train_angle_main([*common, '--output', str(init_dir), '--steps', '2']) == 0

    curr_dir = tmp_path / 'angle_curr'
    assert train_angle_main([
        *common, '--init-angle', str(init_dir / 'last.pt'), '--output', str(curr_dir),
        '--steps', '7', '--rd-gt-only-steps', '2', '--rd-pred-end', '1.0', '--rd-pred-ramp-steps', '2',
        '--joint-detector-lr', '1e-4', '--joint-detector-start-step', '5', '--joint-detector-warmup-steps', '1',
        '--joint-detector-scope', 'last-block', '--milestone-validation-every', '6',
        '--milestone-validation-fraction', '1.0', '--val-sample-angles', '--val-angle-temperature', '0.5',
    ]) == 0

    assert digest(det_ckpt) == det_hash_before
    logs = [json.loads(line) for line in (curr_dir / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['step'] for row in logs] == list(range(1, 8))
    assert [row['detector_active'] for row in logs] == [0.0] * 5 + [1.0] * 2
    assert all(row['detector_lr'] == 0.0 for row in logs[:5])
    assert all(row['detector_lr'] > 0.0 for row in logs[5:])
    assert [row['rd_pred_probability'] for row in logs] == pytest.approx([0., 0., 1/3, 2/3, 1., 1., 1.])

    for step in (2, 4, 5, 6, 7):
        milestone = load_checkpoint_file(curr_dir / f'milestone_{step}.pt')
        assert ('detector_model' in milestone) == (step > 5)
        assert (curr_dir / f'validation_{step}.json').is_file()
    assert (curr_dir / 'detector_finetuned_last.pt').is_file()
    assert (curr_dir / 'best_pred_f1_10cm.pt').is_file()
    best_joint = load_checkpoint_file(curr_dir / 'best_joint_pred_f1_10cm.pt')
    best_detector = load_checkpoint_file(curr_dir / 'detector_finetuned_best_joint.pt')
    assert best_detector['finetuned_from_rd_angle_step'] == best_joint['step'] > 5

    det_eval = tmp_path / 'det_eval.json'
    assert eval_rd_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache),
        '--checkpoint', str(curr_dir / 'detector_finetuned_last.pt'),
        '--split', 'val', '--max-clips', '0', '--batch-size', '2',
        '--device', 'cpu', '--allow-partial-rd', '--output', str(det_eval),
    ]) == 0

    ang_eval = tmp_path / 'ang_eval.json'
    assert eval_angle_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--detector', str(det_ckpt),
        '--checkpoint', str(curr_dir / 'last.pt'), '--split', 'val', '--validation-fraction', '1.0',
        '--batch-size', '2', '--device', 'cpu', '--sample-angles', '--angle-temperature', '0.5',
        '--samples', '1', '--output', str(ang_eval),
    ]) == 0
    rep = json.loads(ang_eval.read_text(encoding='utf-8'))
    assert rep['detector_finetuned'] is True
    assert rep['threshold'] == pytest.approx(0.01)
    assert rep['checkpoint_threshold'] == pytest.approx(0.01)
    assert 'rd_exact_f1' in rep['predicted']

    ang_eval_ov = tmp_path / 'ang_eval_override.json'
    assert eval_angle_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--detector', str(det_ckpt),
        '--checkpoint', str(curr_dir / 'last.pt'), '--split', 'val', '--validation-fraction', '1.0',
        '--batch-size', '2', '--device', 'cpu', '--sample-angles', '--angle-temperature', '0.5',
        '--samples', '1', '--threshold', '0.99', '--output', str(ang_eval_ov),
    ]) == 0
    rep_ov = json.loads(ang_eval_ov.read_text(encoding='utf-8'))
    assert rep_ov['threshold'] == pytest.approx(0.99)
    assert rep_ov['checkpoint_threshold'] == pytest.approx(0.01)
    assert rep_ov['predicted']['total_points'] <= rep['predicted']['total_points']

    migrated_dir = tmp_path / 'migrated'
    source_state = load_checkpoint_file(curr_dir / 'last.pt')
    source_hash = digest(curr_dir / 'last.pt')
    assert train_angle_main([
        *common, '--part-loss-version', 'occupancy', '--part-pool-topk', '2',
        '--part-mass-weight', '1', '--part-count-weight', '.1', '--part-coverage-weight', '1',
        '--resume-with-new-part-loss', str(curr_dir / 'last.pt'), '--output', str(migrated_dir),
        '--steps', '8', '--rd-gt-only-steps', '2', '--rd-pred-end', '1.0', '--rd-pred-ramp-steps', '2',
        '--joint-detector-lr', '1e-4', '--joint-detector-start-step', '5', '--joint-detector-warmup-steps', '1',
        '--joint-detector-scope', 'last-block', '--milestone-validation-every', '6',
        '--milestone-validation-fraction', '1.0', '--val-sample-angles', '--val-angle-temperature', '0.5',
    ]) == 0
    migrated = load_checkpoint_file(migrated_dir / 'last.pt')
    assert migrated['step'] == source_state['step'] + 1
    assert migrated['schedule_steps'] == source_state['schedule_steps']
    assert migrated['loss_migration']['step'] == 7
    assert digest(curr_dir / 'last.pt') == source_hash
    for key, before in source_state['optimizer']['state'].items():
        after = migrated['optimizer']['state'][key]
        assert int(after['step']) == int(before['step']) + 1
    assert (migrated_dir / 'best_pred_part_count_mae.pt').exists()


def test_training_queries_avoids_gt_padding_when_all_pred_and_trims_mixed():
    from radar_diffusion.train_rd_angle import _training_queries

    n = RD_DOPPLER_BINS
    gt_ids = torch.full((2, 2, 32), RD_TOTAL_CELLS, dtype=torch.long)
    gt_ids[0, 0] = torch.arange(10, 42) * n + RD_ZERO_DOPPLER
    gt_ids[0, 1, 0] = 15 * n + RD_ZERO_DOPPLER
    gt_ids[1, 0, :2] = torch.tensor([20 * n + RD_ZERO_DOPPLER, 21 * n + RD_ZERO_DOPPLER])

    gt_xyzv = torch.zeros(2, 2, 32, 4)
    valid_gt = gt_ids < RD_TOTAL_CELLS
    gt_xyzv[valid_gt] = torch.arange(1, int(valid_gt.sum()) * 4 + 1, dtype=torch.float32).reshape(-1, 4)

    pred_probs = torch.zeros(2, 2, 128, 128)
    pred_probs[0, 0, 10, RD_ZERO_DOPPLER] = 0.8
    pred_probs[0, 0, 12, RD_ZERO_DOPPLER + 1] = 0.8
    pred_probs[1, 0, 20, RD_ZERO_DOPPLER] = 0.8
    batch = dict(gt_ids=gt_ids, gt_xyzv=gt_xyzv)

    # All-pred case (probability=1.0): must not pad to gt_ids width 32.
    cells, xyz, mask, stats = _training_queries(batch, dict(probs=pred_probs), 1.0, 0.25)
    assert cells.shape == (2, 2, 2)
    pred_ids = pack_query_cells(pred_probs >= 0.25)
    ref_xyz, ref_mask, ref_exact = match_angle_targets(pred_ids, gt_ids, gt_xyzv)
    torch.testing.assert_close(cells, pred_ids)
    torch.testing.assert_close(xyz, ref_xyz)
    torch.testing.assert_close(mask, ref_mask)
    assert stats['rd_pred_exact'] == ref_exact.sum()
    assert stats['rd_pred_displaced'] == (ref_mask & ~ref_exact).sum()
    assert stats['rd_pred_unmatched'] == ((pred_ids < RD_TOTAL_CELLS) & ~ref_mask).sum()

    # Mixed case where the large-GT clip (0) uses pred and the small-GT clip (1) uses gt.
    chosen_seed = None
    for seed in range(64):
        torch.manual_seed(seed)
        draw = torch.rand((2, 1, 1)) < 0.5
        if draw[:, 0, 0].tolist() == [True, False]:
            chosen_seed = seed
            break
    assert chosen_seed is not None

    torch.manual_seed(chosen_seed)
    cells_mix, xyz_mix, mask_mix, stats_mix = _training_queries(batch, dict(probs=pred_probs), 0.5, 0.25)
    assert cells_mix.shape == (2, 2, 2)

    torch.manual_seed(chosen_seed)
    use_pred = torch.rand((2, 1, 1)) < 0.5
    width = max(gt_ids.shape[-1], pred_ids.shape[-1])
    ref_cells = torch.where(
        use_pred,
        torch.nn.functional.pad(pred_ids, (0, width - pred_ids.shape[-1]), value=RD_TOTAL_CELLS),
        torch.nn.functional.pad(gt_ids, (0, width - gt_ids.shape[-1]), value=RD_TOTAL_CELLS),
    )
    ref_xyz_m, ref_mask_m, ref_exact_m = match_angle_targets(ref_cells, gt_ids, gt_xyzv)
    assert (ref_cells[..., 2:] == RD_TOTAL_CELLS).all()
    torch.testing.assert_close(cells_mix, ref_cells[..., :2])
    torch.testing.assert_close(xyz_mix, ref_xyz_m[..., :2, :])
    torch.testing.assert_close(mask_mix, ref_mask_m[..., :2])
    assert stats_mix['rd_pred_fraction'] == pytest.approx(0.5)
    assert stats_mix['rd_pred_exact'] == (use_pred & ref_exact_m).sum()
    assert stats_mix['rd_pred_displaced'] == (use_pred & ref_mask_m & ~ref_exact_m).sum()
    assert stats_mix['rd_pred_unmatched'] == (use_pred & (ref_cells < RD_TOTAL_CELLS) & ~ref_mask_m).sum()


def test_logits_and_cvae_forward_backward_are_padding_invariant_and_match_reference():
    import copy
    from radar_diffusion.rd_angle_model import CellAttention

    torch.manual_seed(7)
    # 1) CellAttention equivalence against the unfactored reference formula.
    attn = CellAttention(width=16, heads=4)
    attn_ref = copy.deepcopy(attn)
    x = torch.randn(2, 2, 5, 16, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    mask = torch.tensor([
        [[True, True, True, False, False], [False, False, False, False, False]],
        [[True, True, False, False, False], [True, True, True, True, False]],
    ])
    bias = torch.randn(2, 2, 5, 5, requires_grad=True)
    bias_ref = bias.detach().clone().requires_grad_(True)

    out = attn(x, mask, bias)
    b, f, n, w = x_ref.shape
    ch = w // attn_ref.heads
    q, k, v = attn_ref.qkv(attn_ref.norm(x_ref)).reshape(b, f, n, 3, attn_ref.heads, ch).unbind(3)
    q, k, v = (t.transpose(-3, -2) for t in (q, k, v))
    logits_ref = (q @ k.transpose(-1, -2)) * ch ** -.5 + bias_ref.unsqueeze(-3)
    probs_ref = logits_ref.masked_fill(~mask[:, :, None, None, :], -1e4).softmax(-1)
    attended_ref = (probs_ref @ v).transpose(-3, -2).reshape(b, f, n, w)
    xr = x_ref + attn_ref.out(attended_ref)
    out_ref = (xr + attn_ref.ff(xr)).masked_fill(~mask[..., None], 0)

    torch.testing.assert_close(out, out_ref, atol=1e-6, rtol=1e-5)
    out.sum().backward()
    out_ref.sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(bias.grad, bias_ref.grad, atol=1e-6, rtol=1e-5)
    for p, p_ref in zip(attn.parameters(), attn_ref.parameters()):
        torch.testing.assert_close(p.grad, p_ref.grad, atol=1e-6, rtol=1e-5)

    # 2) Full logits model: compact cells vs trailing-padding cells (forward & backward).
    cells_compact = torch.tensor([
        [[25 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER, 30 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER + 4, RD_TOTAL_CELLS],
         [RD_TOTAL_CELLS, RD_TOTAL_CELLS, RD_TOTAL_CELLS]],
        [[28 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER - 3, 32 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER + 2,
          35 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER],
         [26 * RD_DOPPLER_BINS + RD_ZERO_DOPPLER + 1, RD_TOTAL_CELLS, RD_TOTAL_CELLS]],
    ], dtype=torch.long)
    cells_padded = torch.nn.functional.pad(cells_compact, (0, 12), value=RD_TOTAL_CELLS)

    def make_inputs(cells):
        batch = dict(
            surface_features=torch.randn(2, 2, 48, 22),
            joint_features=torch.randn(2, 2, 1, 24, 17),
            physics_region_features=torch.randn(2, 2, 48, 13),
            features=torch.randn(2, 2, 1, 8),
            center=torch.randn(2, 2, 3),
            radar_origin=torch.tensor([[0., 0., 2.404], [0.2, -0.1, 2.34]]),
            rd_init=torch.randn(2, 2, 8, 128, 128),
            rd_init_cells=torch.full_like(cells, RD_TOTAL_CELLS),
            rd_init_anchors=torch.zeros(*cells.shape, 4),
        )
        detector = dict(rd_features=torch.randn(2, 2, 4, 128, 128), probs=torch.rand(2, 2, 128, 128))
        direction = torch.tensor([math.sin(math.radians(12)), math.sin(math.radians(-8)), -0.96])
        direction = direction / direction.norm()
        r = (cells.clamp_max(RD_TOTAL_CELLS - 1) // RD_DOPPLER_BINS).float() * RANGE_STEP
        target_xyz = batch['radar_origin'][:, None, None, :] + r[..., None] * direction
        target_mask = cells < RD_TOTAL_CELLS
        return batch, detector, target_xyz, target_mask

    torch.manual_seed(11)
    batch_c, det_c, tgt_c, m_c = make_inputs(cells_compact)
    torch.manual_seed(11)
    batch_p, det_p, tgt_p, m_p = make_inputs(cells_padded)

    model_c = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='logits'))
    model_p = copy.deepcopy(model_c)

    res_c = model_c(batch_c, det_c, cells_compact, target_xyz=tgt_c, target_mask=m_c)
    res_p = model_p(batch_p, det_p, cells_padded, target_xyz=tgt_p, target_mask=m_p)
    for k in ('loss', 'azimuth_ce', 'elevation_ce'):
        torch.testing.assert_close(res_c['losses'][k], res_p['losses'][k], atol=1e-6, rtol=1e-5)

    res_c['losses']['loss'].backward()
    res_p['losses']['loss'].backward()
    for (name, p_c), (_, p_p) in zip(model_c.named_parameters(), model_p.named_parameters()):
        if p_c.grad is None:
            assert p_p.grad is None, name
        else:
            torch.testing.assert_close(p_c.grad, p_p.grad, atol=1e-6, rtol=1e-5)

    # 3) CVAE (two_level) still preserves psf for refine_attention with finite grads.
    model_cvae = RadarRDAngleModel(RDAngleConfig(feature_dim=8, rd_width=4, xyz_scale=1., width=16, mode='two_level'))
    res_cvae = model_cvae(batch_c, det_c, cells_compact, target_xyz=tgt_c, target_mask=m_c,
                          beta=0.02, generator=torch.Generator().manual_seed(5))
    assert res_cvae['losses']['loss'].isfinite()
    res_cvae['losses']['loss'].backward()
    assert all(p.grad.isfinite().all() for p in model_cvae.parameters() if p.grad is not None)


def test_num_workers_flag_defaults_to_main_process_and_rejects_negatives():
    from radar_diffusion.train_rd_angle import _arguments

    required = ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--output', 'o', '--steps', '10']
    assert _arguments(required).num_workers == 0
    assert _arguments([*required, '--num-workers', '4']).num_workers == 4
    with pytest.raises(SystemExit):
        _arguments([*required, '--num-workers', '-1'])


def test_rd_angle_clips_skips_unused_work_and_multiworker_train_matches_main_process(tmp_path: Path, monkeypatch):
    import json
    from torch.utils.data import DataLoader as TorchDataLoader
    import radar_diffusion.data_v5 as data_v5_mod
    import radar_diffusion.train_rd_angle as train_angle_mod
    from radar_diffusion.data_v5 import RadarClipDataset
    from radar_diffusion.physics_condition import prepare_training_cache
    from radar_diffusion.prepare import prepare_cache
    from radar_diffusion.prepare_v2 import augment_cache
    from radar_diffusion.rd_angle_data import RDAngleClips
    from radar_diffusion.rd_detector import RadarRDDetectorConfig
    from radar_diffusion.rd_init import PairedRDClips
    from radar_diffusion.train import load_checkpoint_file
    from radar_diffusion.train_rd_detector import main as train_rd_main
    from test_data import build_fake_dataset
    from test_geometry import _synthetic_smpl_asset
    from test_rd_detection import _write_test_origins
    from tools.prepare_physics_cache import main as prepare_physics_main
    from tools.prepare_rd_cache import main as prepare_rd_main

    root, base, split_path = build_fake_dataset(tmp_path / 'work')
    for seq_name in (
        'normal_a_people1_fast_move_walk_001',
        'normal_b_people1_fast_move_walk_001',
        'normal_c_people1_fast_move_walk_001',
    ):
        r1, r2 = 20 * RANGE_STEP, 22 * RANGE_STEP
        x1, y1, z1, v1 = 0.0, r1 * math.sin(math.radians(5)), 2.404 - r1 * math.cos(math.radians(5)), 0.0
        x2, y2, z2, v2 = r2 * math.sin(math.radians(-4)), 0.0, 2.404 - r2 * math.cos(math.radians(-4)), VELOCITY_STEP
        rows = ''.join(f'{i * 0.1},{x1:.6f},{x2:.6f},{y1:.6f},{y2:.6f},{z1:.6f},{z2:.6f},{v1:.6f},{v2:.6f},\n' for i in range(9))
        (root / seq_name / 'pointcloud/pcdata_aligned.csv').write_text(rows, encoding='utf-8')

    prepare_cache(root, split_path, base)
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(smpl_model, columns=8)
    geo = tmp_path / 'geometry'
    augment_cache(base, root, smpl_model, geo, surface_points=6, surface_velocity=True)
    physics = tmp_path / 'visibility'
    assert prepare_physics_main([
        '--base-cache', str(base), '--root', str(root), '--smpl-model', str(smpl_model),
        '--geometry-cache', str(geo), '--output', str(physics),
        '--surface-points', '6', '--supersample', '1',
    ]) == 0
    cache = tmp_path / 'training'
    index = prepare_training_cache(geo, physics, cache)
    origins = _write_test_origins(index, tmp_path / 'origins.csv')
    rd_cache = tmp_path / 'rd_cache'
    assert prepare_rd_main([
        '--cache', str(cache), '--data-root', str(root),
        '--smpl-model', str(smpl_model), '--origins', str(origins),
        '--split', 'train', 'val', '--supersample', '1', '--workers', '1',
        '--raster-backend', 'numpy', '--output', str(rd_cache),
    ]) == 0

    det_dir = tmp_path / 'detector'
    assert train_rd_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--output', str(det_dir),
        '--device', 'cpu', '--allow-partial-rd', '--clip-frames', '2', '--context-frames', '0',
        '--cond-width', '24', '--cond-heads', '3', '--base-channels', '16',
        '--channel-mults', '1', '1', '2', '2', '--norm-groups', '8', '--bottleneck-heads', '4',
        '--batch-size', '2', '--validation-clips', '2', '--lr-schedule', 'constant',
        '--warmup-steps', '0', '--eval-every', '2', '--save-every', '2', '--steps', '2',
    ]) == 0
    det_ckpt = det_dir / 'last.pt'

    # 1) RDAngleClips skips canonical point resampling & rd_gt scatter, avoids LRU mutation
    #    after preload, and matches the full RadarClipDataset+PairedRDClips output exactly.
    rd_cfg = RadarRDDetectorConfig(feature_dim=index['feature_dim'], window=index['window'],
                                   clip_frames=2, context_frames=0)
    ref_clips = RadarClipDataset(cache, 'train', frames=2, stride=1, seed=1234, preload=True,
                                 context_frames=0, include_points=True)
    ref_paired = PairedRDClips(ref_clips, rd_cache, preload=True, allow_partial=True,
                               include_anchors=True, include_rd_gt=True)
    ref_item = ref_paired[0]

    def _forbid_canonical(*_a, **_kw):
        raise AssertionError('RDAngleClips must not invoke canonical_indices')

    with monkeypatch.context() as mp:
        mp.setattr(data_v5_mod, 'canonical_indices', _forbid_canonical)
        angle_ds = RDAngleClips(cache, rd_cache, 'train', rd_cfg, seed=1234, stride=1,
                                preload=True, allow_partial=True, preload_targets=True)
        assert angle_ds.clips.include_points is False
        assert angle_ds.include_rd_gt is False
        assert angle_ds._fully_preloaded is True
        assert angle_ds.clips.base._fully_preloaded is True
        base_order = list(angle_ds.clips.base.loaded.keys())
        rd_order = list(angle_ds.loaded.keys())
        fast_item = angle_ds[0]
        assert list(angle_ds.clips.base.loaded.keys()) == base_order
        assert list(angle_ds.loaded.keys()) == rd_order

    for key in ('features', 'joint_features', 'surface_features', 'physics_region_features',
                'physics_global_features', 'center', 'radar_origin', 'rd_init', 'frame_index'):
        if key in ref_item:
            torch.testing.assert_close(fast_item[key], ref_item[key])
    assert fast_item['sequence'] == ref_item['sequence']
    for k in ('rd_init_cells', 'rd_init_anchors'):
        for a, b in zip(fast_item[k], ref_item[k]):
            torch.testing.assert_close(a, b)

    # 2) End-to-end training with --num-workers 2 matches --num-workers 0, keeps val/milestone
    #    loaders on the main process (num_workers == 0), and supports resuming nw=0 -> nw=2.
    common = [
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--detector', str(det_ckpt),
        '--device', 'cpu', '--allow-partial-rd', '--mode', 'logits', '--preload-angle-targets',
        '--width', '16', '--heads', '4', '--batch-size', '2', '--validation-clips', '2',
        '--lr-schedule', 'constant', '--warmup-steps', '0', '--eval-every', '2',
        '--milestone-validation-every', '3', '--milestone-validation-fraction', '1.0',
        '--save-every', '2', '--log-every', '1', '--threshold', '0.01',
    ]
    run_nw0 = tmp_path / 'angle_nw0'
    run_nw2 = tmp_path / 'angle_nw2'
    run_resume = tmp_path / 'angle_resume_nw0_to_nw2'

    assert train_angle_mod.main([*common, '--num-workers', '0', '--output', str(run_nw0), '--steps', '4']) == 0

    created_workers: list[tuple[bool, int]] = []
    def _spy_dataloader(*dl_args, **dl_kwargs):
        dl = TorchDataLoader(*dl_args, **dl_kwargs)
        created_workers.append(('batch_sampler' in dl_kwargs, dl.num_workers))
        return dl

    with monkeypatch.context() as mp:
        mp.setattr(train_angle_mod, 'DataLoader', _spy_dataloader)
        assert train_angle_mod.main([*common, '--num-workers', '2', '--output', str(run_nw2), '--steps', '4']) == 0

    # Only the training DataLoader (with batch_sampler) uses workers; val/milestone stay at 0.
    assert created_workers == [(False, 0), (False, 0), (True, 2)]

    # Resume a nw=0 checkpoint seamlessly with --num-workers 2.
    assert train_angle_mod.main([*common, '--num-workers', '0', '--output', str(run_resume), '--steps', '2']) == 0
    assert train_angle_mod.main([
        *common, '--num-workers', '2', '--output', str(run_resume),
        '--resume', str(run_resume / 'last.pt'), '--steps', '4',
    ]) == 0

    logs_0 = [json.loads(line) for line in (run_nw0 / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    logs_2 = [json.loads(line) for line in (run_nw2 / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    logs_r = [json.loads(line) for line in (run_resume / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [r['step'] for r in logs_0] == [1, 2, 3, 4]
    assert [r['step'] for r in logs_2] == [1, 2, 3, 4]
    assert [r['step'] for r in logs_r] == [1, 2, 3, 4]
    for r0, r2, rr in zip(logs_0, logs_2, logs_r):
        assert r2['loss'] == pytest.approx(r0['loss'], abs=1e-5)
        assert rr['loss'] == pytest.approx(r0['loss'], abs=1e-5)

    state_0 = load_checkpoint_file(run_nw0 / 'last.pt')['model']
    state_2 = load_checkpoint_file(run_nw2 / 'last.pt')['model']
    state_r = load_checkpoint_file(run_resume / 'last.pt')['model']
    for name in state_0:
        torch.testing.assert_close(state_2[name], state_0[name], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(state_r[name], state_0[name], atol=1e-5, rtol=1e-5)


def _ddp_angle_worker(rank: int, init_file: str, base_argv: list[str], out_dir: str):
    from datetime import timedelta
    import torch.distributed as dist
    from radar_diffusion.train_rd_angle import _arguments, train

    torch.set_num_threads(1)
    dist.init_process_group(
        'gloo',
        init_method=Path(init_file).resolve().as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        runtime = dict(device=torch.device('cpu'), rank=rank, world_size=2, local_rank=rank, backend='gloo')
        # Stage 1: train steps 0 -> 6 (GT-only 2 steps + ramp 2 steps + frozen pred + joint unfreeze at step 5).
        args1 = _arguments([*base_argv, '--output', out_dir, '--steps', '6'])
        assert train(args1, runtime) == 0
        # Stage 2: resume on 2 ranks inside the active joint phase (step 6 -> 8).
        args2 = _arguments([
            *base_argv, '--output', out_dir, '--resume', str(Path(out_dir) / 'last.pt'), '--steps', '8',
        ])
        assert train(args2, runtime) == 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_rd_angle_ddp_two_ranks_preserves_curriculum_joint_unfreeze_and_resume(tmp_path: Path):
    import json
    import time
    import torch.distributed as dist
    import torch.multiprocessing as mp
    from radar_diffusion.physics_condition import digest, prepare_training_cache
    from radar_diffusion.prepare import prepare_cache
    from radar_diffusion.prepare_v2 import augment_cache
    from radar_diffusion.train import load_checkpoint_file
    from radar_diffusion.train_rd_angle import main as train_angle_main
    from radar_diffusion.train_rd_detector import main as train_rd_main
    from test_data import build_fake_dataset
    from test_geometry import _synthetic_smpl_asset
    from test_rd_detection import _write_test_origins
    from tools.prepare_physics_cache import main as prepare_physics_main
    from tools.prepare_rd_cache import main as prepare_rd_main

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip('Requires torch.distributed Gloo backend')

    root, base, split_path = build_fake_dataset(tmp_path / 'work')
    for seq_name in (
        'normal_a_people1_fast_move_walk_001',
        'normal_b_people1_fast_move_walk_001',
        'normal_c_people1_fast_move_walk_001',
    ):
        r1, r2 = 20 * RANGE_STEP, 22 * RANGE_STEP
        x1, y1, z1, v1 = 0.0, r1 * math.sin(math.radians(5)), 2.404 - r1 * math.cos(math.radians(5)), 0.0
        x2, y2, z2, v2 = r2 * math.sin(math.radians(-4)), 0.0, 2.404 - r2 * math.cos(math.radians(-4)), VELOCITY_STEP
        rows = ''.join(f'{i * 0.1},{x1:.6f},{x2:.6f},{y1:.6f},{y2:.6f},{z1:.6f},{z2:.6f},{v1:.6f},{v2:.6f},\n' for i in range(9))
        (root / seq_name / 'pointcloud/pcdata_aligned.csv').write_text(rows, encoding='utf-8')

    prepare_cache(root, split_path, base)
    smpl_model = tmp_path / 'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(smpl_model, columns=8)
    geo = tmp_path / 'geometry'
    augment_cache(base, root, smpl_model, geo, surface_points=6, surface_velocity=True)
    physics = tmp_path / 'visibility'
    assert prepare_physics_main([
        '--base-cache', str(base), '--root', str(root), '--smpl-model', str(smpl_model),
        '--geometry-cache', str(geo), '--output', str(physics),
        '--surface-points', '6', '--supersample', '1',
    ]) == 0
    cache = tmp_path / 'training'
    index = prepare_training_cache(geo, physics, cache)
    origins = _write_test_origins(index, tmp_path / 'origins.csv')
    rd_cache = tmp_path / 'rd_cache'
    assert prepare_rd_main([
        '--cache', str(cache), '--data-root', str(root),
        '--smpl-model', str(smpl_model), '--origins', str(origins),
        '--split', 'train', 'val', '--supersample', '1', '--workers', '1',
        '--raster-backend', 'numpy', '--output', str(rd_cache),
    ]) == 0

    det_dir = tmp_path / 'detector'
    assert train_rd_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--output', str(det_dir),
        '--device', 'cpu', '--allow-partial-rd', '--clip-frames', '2', '--context-frames', '0',
        '--cond-width', '24', '--cond-heads', '3', '--base-channels', '16',
        '--channel-mults', '1', '1', '2', '2', '--norm-groups', '8', '--bottleneck-heads', '4',
        '--batch-size', '2', '--validation-clips', '2', '--lr-schedule', 'constant',
        '--warmup-steps', '0', '--eval-every', '2', '--save-every', '2', '--steps', '2',
    ]) == 0
    det_ckpt = det_dir / 'last.pt'
    det_hash_before = digest(det_ckpt)
    det_init_state = load_checkpoint_file(det_ckpt)['model_state_dict']

    ddp_dir = tmp_path / 'angle_ddp'
    base_argv = [
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--detector', str(det_ckpt),
        '--device', 'cpu', '--allow-partial-rd', '--mode', 'logits', '--preload-angle-targets',
        '--width', '16', '--heads', '4', '--batch-size', '1', '--validation-clips', '2',
        '--lr-schedule', 'constant', '--warmup-steps', '0', '--eval-every', '2', '--save-every', '2',
        '--log-every', '1', '--threshold', '0.01',
        '--rd-gt-only-steps', '2', '--rd-pred-start', '0', '--rd-pred-end', '1.0', '--rd-pred-ramp-steps', '2',
        '--joint-detector-lr', '1e-4', '--joint-detector-start-step', '5', '--joint-detector-warmup-steps', '1',
        '--joint-detector-scope', 'last-block', '--joint-rd-weight', '1.0',
        '--part-loss-version', 'occupancy', '--part-pool-topk', '2',
        '--part-mass-weight', '1', '--part-count-weight', '.1', '--part-coverage-weight', '1',
        '--unmatched-soft-weight', '0.1',
        '--milestone-validation-every', '6', '--milestone-validation-fraction', '1.0',
    ]

    context = mp.spawn(
        _ddp_angle_worker,
        args=(str(tmp_path / 'gloo_angle_init'), base_argv, str(ddp_dir)),
        nprocs=2,
        join=False,
    )
    deadline = time.monotonic() + 120
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail('Two-rank RD angle DDP test timed out')
    finally:
        for proc in context.processes:
            if proc.is_alive():
                proc.terminate()
        for proc in context.processes:
            proc.join(timeout=5)

    assert digest(det_ckpt) == det_hash_before
    logs = [json.loads(line) for line in (ddp_dir / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [row['step'] for row in logs] == list(range(1, 9))
    assert [row['rd_pred_probability'] for row in logs] == pytest.approx([0., 0., 1/3, 2/3, 1., 1., 1., 1.])
    assert [row['detector_active'] for row in logs] == [0.0] * 5 + [1.0] * 3
    assert all(row['detector_lr'] == 0.0 for row in logs[:5])
    assert all(row['detector_lr'] > 0.0 for row in logs[5:])

    for step in (2, 4, 5, 6, 8):
        milestone = load_checkpoint_file(ddp_dir / f'milestone_{step}.pt')
        assert milestone['identity']['world_size'] == 2
        assert len(milestone['rank_rng_states']) == 2
        assert ('detector_model' in milestone) == (step > 5)
        assert (ddp_dir / f'validation_{step}.json').is_file()

    final_ckpt = load_checkpoint_file(ddp_dir / 'last.pt')
    assert final_ckpt['step'] == 8
    assert final_ckpt['identity']['world_size'] == 2
    assert (ddp_dir / 'detector_finetuned_last.pt').is_file()
    # last-block scope updates out_head while keeping enc0 frozen.
    det_final = final_ckpt['detector_model']
    assert not torch.equal(det_final['out_head.weight'], det_init_state['out_head.weight'])
    assert torch.equal(det_final['enc0.0.conv1.weight'], det_init_state['enc0.0.conv1.weight'])

    # Resuming a 2-rank checkpoint in single-process mode must be rejected by world_size identity.
    with pytest.raises(ValueError, match='Resume requires identical'):
        train_angle_main([
            *base_argv, '--output', str(ddp_dir), '--resume', str(ddp_dir / 'last.pt'), '--steps', '9',
        ])

    # Warm-starting (--init-angle) a single-process run from a 2-rank checkpoint remains supported.
    warm_dir = tmp_path / 'angle_warm_1gpu'
    assert train_angle_main([
        '--cache', str(cache), '--rd-cache', str(rd_cache), '--detector', str(det_ckpt),
        '--device', 'cpu', '--allow-partial-rd', '--mode', 'logits',
        '--width', '16', '--heads', '4', '--batch-size', '1', '--validation-clips', '2',
        '--lr-schedule', 'constant', '--warmup-steps', '0',
        '--threshold', '0.01', '--init-angle', str(ddp_dir / 'last.pt'),
        '--output', str(warm_dir), '--steps', '1',
    ]) == 0
    assert load_checkpoint_file(warm_dir / 'last.pt')['step'] == 1


def test_threshold_defaults_to_detector_checkpoint_value():
    from radar_diffusion.train_rd_angle import _arguments, _resolve_threshold

    required = ['--cache', 'c', '--rd-cache', 'r', '--detector', 'd', '--output', 'o', '--steps', '10']
    assert _arguments(required).threshold is None
    assert _arguments([*required, '--threshold', '0.35']).threshold == 0.35
    with pytest.raises(SystemExit):
        _arguments([*required, '--threshold', '1.5'])

    assert _resolve_threshold(None, {'selected_threshold': 0.35}) == 0.35
    assert _resolve_threshold(0.25, {'selected_threshold': 0.35}) == 0.25
    assert _resolve_threshold(None, {}) == .25
