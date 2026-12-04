import pytest
import torch

from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.rd_flow_encoder import RDProbabilityEncoder
from radar_diffusion.train_latent_flow import _rd_probabilities, _rd_projection_metrics


def test_soft_map_encoder_retains_a_trainable_signal_from_weak_signed_doppler_bins():
    model = RDProbabilityEncoder(32, 24, 12)
    probability = torch.zeros(1, 2, 128, 128)
    probability[:, 0, 30, 87] = .03
    probability[:, 1, 30, 41] = .03
    probability.requires_grad_()
    anchor, context, mass = model(probability, torch.zeros(1, 2, 12))
    assert anchor.shape == (1, 2, 32) and context.shape == (1, 2, 24)
    torch.testing.assert_close(mass[0, 0], mass[0, 1])
    assert not torch.allclose(context[0, 0], context[0, 1])
    anchor.square().mean().backward()
    assert probability.grad.isfinite().all() and probability.grad.abs().sum() > 0


def test_detector_forward_receives_only_inference_fields_and_keeps_soft_output():
    def detector(values):
        assert set(values) == {'rd_init'}
        return {'logits': values['rd_init'][:, :, 0]}

    logits = torch.linspace(-4, 4, 9).reshape(9, 1, 1, 1).requires_grad_()
    p = _rd_probabilities(detector, {'rd_init': logits[..., None], 'rd_gt': torch.ones_like(logits)})
    torch.testing.assert_close(p, logits.detach().sigmoid())
    assert not p.requires_grad


def test_rd_projection_uses_raw_rd_cells_and_measured_high_speed_recall():
    radar = [0, 0, 2.4]
    points = torch.tensor([[0., 0., 2.4 - 20 * RANGE_STEP], [0., 0., 2.4 - 40 * RANGE_STEP]])
    v = torch.tensor([0., -20 * VELOCITY_STEP])
    gt = torch.zeros(128, 128)
    gt[20, 64] = gt[40, 44] = 1.
    values = _rd_projection_metrics(points, v, gt, radar)
    assert values == {'rd_exact_f1': 1., 'rd_fast_recall': 1., 'rd_doppler_mass_tv': 0.,
                      'rd_range_row_recall_0': 1., 'rd_range_row_recall_1': 1.,
                      'rd_range_row_measured_recall_1': 1.}


def test_range_row_recall_ignores_velocity_and_counts_out_of_grid_points_as_misses():
    radar = [0, 0, 2.4]
    # Range rows match measured cells but every velocity is wrong: exact-cell F1 collapses
    # while a post-hoc RD Doppler readout could still serve most points.
    points = torch.tensor([[0., 0., 2.4 - 20 * RANGE_STEP], [0., 0., 2.4 - 41 * RANGE_STEP],
                           [0., 0., 2.4 - 200 * RANGE_STEP]])
    v = torch.tensor([20 * VELOCITY_STEP, 20 * VELOCITY_STEP, 0.])
    gt = torch.zeros(128, 128)
    gt[20, 64] = gt[40, 44] = gt[127, 70] = 1.
    values = _rd_projection_metrics(points, v, gt, radar)
    assert values['rd_exact_f1'] == 0.
    assert values['rd_range_row_recall_0'] == pytest.approx(1 / 3)
    assert values['rd_range_row_recall_1'] == pytest.approx(2 / 3)
    assert values['rd_range_row_measured_recall_1'] == pytest.approx(2 / 3)


def test_range_row_metrics_handle_empty_inputs():
    gt = torch.zeros(128, 128)
    gt[20, 64] = 1.
    empty = _rd_projection_metrics(torch.zeros(0, 3), torch.zeros(0), gt, [0, 0, 2.4])
    assert empty['rd_range_row_recall_0'] is None and empty['rd_range_row_recall_1'] is None
    assert empty['rd_range_row_measured_recall_1'] == 0.
    blank = _rd_projection_metrics(torch.zeros(1, 3), torch.zeros(1), torch.zeros(128, 128), [0, 0, 2.4])
    assert all(value is None for value in blank.values())
