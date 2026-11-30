import math

import numpy as np
import pytest
import torch

from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.rd_angle_data import aligned_points, lookup_cells, pack_query_cells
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
