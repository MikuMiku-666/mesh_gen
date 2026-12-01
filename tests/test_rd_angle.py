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
        '--joint-detector-lr', '1e-5',
    ])
    assert args.joint_detector_start_step == -1
    assert args.joint_detector_scope == 'full'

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
    ):
        with pytest.raises(SystemExit):
            _arguments(bad)


def test_logits_curriculum_delayed_joint_train_and_eval_end_to_end(tmp_path: Path):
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
    assert 'rd_exact_f1' in rep['predicted']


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
