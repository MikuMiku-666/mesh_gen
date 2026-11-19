import json

import pytest
import torch

from radar_diffusion.evaluate_vqvae2 import main as evaluate
from radar_diffusion.physics_condition import prepare_training_cache
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.train_vqvae2 import main as train
from radar_diffusion.vqvae2 import RadarVQVAE2, RadarVQVAEConfig
from test_physics_training_cache import fixture


@pytest.mark.parametrize('top_context', [True, False])
def test_codec_prequant_roundtrip_and_empty_frames(top_context):
    model = RadarVQVAE2(RadarVQVAEConfig(feature_dim=2, window=3, xyz_scale=1., clip_frames=2,
        context_frames=0, count_levels=(8,), width=12, heads=3, point_width=12, point_groups=3,
        point_depths=(1, 1, 1), neighbours=4, top_slots=2, bottom_slots=4, coarse_points=4,
        latent_dim=8, top_codes=8, bottom_codes=16, top_context=top_context))
    points = torch.randn(1, 2, 8, 3)
    mask = torch.tensor([True, False]).reshape(1, 2, 1).expand(1, 2, 8).clone()
    batch = dict(points=points, mask=mask, budget=torch.tensor([8]), features=torch.zeros(1, 2, 3, 2),
        joint_features=torch.zeros(1, 2, 3, 24, 17), surface_features=torch.zeros(1, 2, 4, 22),
        physics_region_features=torch.zeros(1, 2, 4, 13), physics_global_features=torch.zeros(1, 2, 8))
    output = model(batch)
    assert (output['i_top'][0, 0] >= 0).all() and (output['i_top'][0, 1] == -1).all()
    assert (output['i_bottom'][0, 1] == -1).all()
    output['losses']['loss'].backward()
    for layer in (model.encoder.stem, model.top_projection, model.bottom_projection, model.decoder.coarse_xyz):
        assert torch.count_nonzero(layer.weight.grad) > 0
        assert torch.isfinite(layer.weight.grad).all()
    model.update_codebooks(output)
    assert model.top_book.updates == 1 and model.bottom_book.updates == 1

    model.eval()
    with torch.no_grad():
        top, bottom = model.encode_prequant(batch)
        reconstructed, valid = model.decode_prequant(top, bottom, batch, mask.any(-1))
        expected = model(batch)
    torch.testing.assert_close(reconstructed, expected['points'])
    assert torch.equal(valid, mask)
    model.update_codebooks(expected)
    assert model.top_book.updates == 1 and model.bottom_book.updates == 1
    model.train()
    empty = model(dict(batch, mask=torch.zeros_like(mask)))
    empty['losses']['loss'].backward()
    model.update_codebooks(empty)
    assert empty['losses']['loss'] == 0 and not empty['mask'].any()
    assert model.top_book.updates == 1 and model.bottom_book.updates == 1


def test_train_vqvae2_resume_and_report(fixture, tmp_path):
    geometry, physics, cache = fixture
    prepare_training_cache(geometry, physics, cache)
    output = tmp_path / 'vqvae2'
    common = ['--cache', str(cache), '--output', str(output), '--device', 'cpu',
              '--eval-every', '1', '--save-every', '1']
    settings = ['--batch-size', '2', '--validation-clips', '1', '--clip-frames', '3',
                '--context-frames', '6', '--count-levels', '2', '4', '8', '--coarse-points', '4',
                '--width', '12', '--heads', '3', '--point-width', '12', '--point-groups', '3',
                '--point-depths', '1', '1', '1', '--top-slots', '2', '--bottom-slots', '4',
                '--latent-dim', '8', '--top-codes', '8', '--bottom-codes', '16']
    train([*common, *settings, '--steps', '1'])
    last = output / 'last.pt'
    checkpoint = load_checkpoint_file(last)
    assert checkpoint['step'] == checkpoint['optimizer_steps'] == 1
    assert checkpoint['model_state_dict']['top_book.updates'] == 1
    assert (output / 'best_reconstruction.pt').is_file()
    train([*common, '--steps', '2', '--resume', str(last)])
    checkpoint = load_checkpoint_file(last)
    assert checkpoint['step'] == checkpoint['optimizer_steps'] == 2
    assert checkpoint['model_state_dict']['top_book.updates'] == 2
    assert checkpoint['model_state_dict']['bottom_book.updates'] == 2

    comparison = tmp_path / 'uninterrupted'
    train(['--cache', str(cache), '--output', str(comparison), '--device', 'cpu',
           *settings, '--steps', '2'])
    uninterrupted = load_checkpoint_file(comparison / 'last.pt')
    for name, value in checkpoint['model_state_dict'].items():
        torch.testing.assert_close(value, uninterrupted['model_state_dict'][name], rtol=0, atol=0)

    report_path = output / 'report.json'
    evaluate(['--cache', str(cache), '--checkpoint', str(last), '--device', 'cpu',
              '--output', str(report_path), '--max-clips', '1'])
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['step'] == 2 and report['nonempty_frames'] > 0
    assert report['codebooks']['top']['assignments'] == 2 * report['nonempty_frames']
    rows = report['spatial']['reconstruction_vs_canonical']['sequence_macro']
    assert rows['f1_10cm']['mean'] is not None
    assert rows['voxel_mass_tv_10cm']['mean'] is not None
    assert report['reconstruction_by_budget']
