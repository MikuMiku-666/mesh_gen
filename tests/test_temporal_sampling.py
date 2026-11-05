"""Regression checks for paired noise sweeps. Run on the server with pytest."""
from argparse import Namespace

from scipy.special import ndtr
import torch

from radar_diffusion.model_v3 import ModelConfigV3, SingleFrameGeneratorV3
from tools.diagnose_temporal_continuity import ar_step, innovations, sampling_modes


def test_noise_sweep_preserves_counts_and_zero_rho_matches_independent():
    torch.manual_seed(42)
    model = SingleFrameGeneratorV3(ModelConfigV3(
        window=3, width=16, blocks=1, heads=4, inducing=3, surface_points=4,
        max_points=8, diffusion_steps=4)).eval()
    features = torch.randn(2, 3, 173)
    joints = torch.randn(2, 3, 24, 17)
    surface = torch.randn(2, 4, 22)
    configs = sampling_modes(Namespace(modes=['independent', 'noise'], rho=.8,
                                      noise_rhos=[0., .4, .8, .4]))
    assert len(configs) == 5
    states = {name: None for name in configs}
    for frame in range(3):
        count, points = innovations(42, 'validation_clip', frame, 2, 8)
        uniform = torch.from_numpy(ndtr(count))
        outputs = {}
        for name, config in configs.items():
            assert not config['count']
            noise = ar_step(states[name], points, config['rho']) if config['noise'] else points
            states[name] = noise
            outputs[name] = model.sample(
                features, steps=2, joint_features=joints, surface_features=surface,
                count_uniform=uniform, initial_noise=torch.from_numpy(noise))
        for result in outputs.values():
            torch.testing.assert_close(result['counts'], outputs['independent']['counts'])
        torch.testing.assert_close(outputs['noise_rho_0p0']['points'], outputs['independent']['points'])
        torch.testing.assert_close(outputs['noise_rho_0p8']['points'], outputs['noise']['points'])


def test_legacy_mode_configuration_keeps_separate_stream_controls():
    configs = sampling_modes(Namespace(modes=['count', 'noise', 'both'], rho=.8))
    assert list(configs) == ['independent', 'count', 'noise', 'both']
    assert configs['independent'] == dict(count=False, noise=False, rho=.8)
    assert configs['count'] == dict(count=True, noise=False, rho=.8)
    assert configs['noise'] == dict(count=False, noise=True, rho=.8)
    assert configs['both'] == dict(count=True, noise=True, rho=.8)
