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
    assert values == {'rd_exact_f1': 1., 'rd_fast_recall': 1., 'rd_doppler_mass_tv': 0.}
