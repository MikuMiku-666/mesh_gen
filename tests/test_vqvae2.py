import json
from dataclasses import asdict

import pytest
import torch

from radar_diffusion.evaluate_vqvae2 import main as evaluate
from radar_diffusion.physics_condition import prepare_training_cache
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.train_vqvae2 import _arguments, _configuration, main as train
from radar_diffusion.vqvae2 import LIMB_BONES, RadarVQVAE2, RadarVQVAEConfig
from test_physics_training_cache import fixture


@pytest.mark.parametrize(('top_context', 'regional', 'layout'), [
    (True, False, 'whole9_v2'), (False, False, 'whole9_v2'),
    (True, True, 'whole9_v2'), (True, True, 'split12_v1')])
def test_codec_prequant_roundtrip_and_empty_frames(top_context, regional, layout):
    budget, coarse_points = (32, 32) if regional else (8, 4)
    model = RadarVQVAE2(RadarVQVAEConfig(feature_dim=2, window=3, xyz_scale=1., clip_frames=2,
        context_frames=0, count_levels=(budget,), width=12, heads=3, point_width=12, point_groups=3,
        point_depths=(1, 1, 1), neighbours=4, top_slots=2, bottom_slots=4, coarse_points=coarse_points,
        latent_dim=8, top_codes=8, bottom_codes=16, top_context=top_context,
        limb_region_queries=regional, limb_region_layout=layout))
    points = torch.randn(1, 2, budget, 3)
    mask = torch.tensor([True, False]).reshape(1, 2, 1).expand(1, 2, budget).clone()
    batch = dict(points=points, mask=mask, budget=torch.tensor([budget]), features=torch.zeros(1, 2, 3, 2),
        joint_features=torch.zeros(1, 2, 3, 24, 17), surface_features=torch.zeros(1, 2, 4, 22),
        physics_region_features=torch.zeros(1, 2, 4, 13), physics_global_features=torch.zeros(1, 2, 8))
    if regional:
        # Move the left upper arm with a known return near its proximal end.
        batch['joint_features'][0, 0, 1, 16, :3] = points[0, 0, 0] + torch.tensor([.05, 0., 0.])
        batch['joint_features'][0, 0, 1, 18, :3] = points[0, 0, 0] + torch.tensor([.55, 0., 0.])
        with torch.no_grad():
            conditions = model.condition(batch)
            segments, bias = model._limb_regions(batch, conditions)
        region_count = 9 if layout == 'whole9_v2' else 24
        assert segments.shape == (1, 2, region_count, 2, 3)
        assert model.decoder.region_queries == region_count
        if layout == 'whole9_v2':
            expected_segments = batch['joint_features'][:, :, 1, torch.tensor(LIMB_BONES), :3]
            torch.testing.assert_close(segments, expected_segments)
            assert not ({10, 11, 22, 23} & set(model.limb_bones.flatten().tolist()))
            torch.testing.assert_close(model.limb_bones[-1], torch.tensor([12, 15]))
        else:
            assert bias[0, 0, 0, 3 + 16] > bias[0, 0, 1, 3 + 16]
        assert (bias[..., :3] == 0).all() and (bias[..., -1] == 0).all()
    output = model(batch)
    assert (output['i_top'][0, 0] >= 0).all() and (output['i_top'][0, 1] == -1).all()
    assert (output['i_bottom'][0, 1] == -1).all()
    output['losses']['loss'].backward()
    for layer in (model.encoder.stem, model.top_projection, model.bottom_projection, model.decoder.coarse_xyz):
        assert torch.count_nonzero(layer.weight.grad) > 0
        assert torch.isfinite(layer.weight.grad).all()
    if regional:
        assert output['losses']['region_geometry'] > 0
        assert output['losses']['region_center'] > 0
        assert torch.isfinite(output['losses']['region_count'])
        assert torch.count_nonzero(model.decoder.region_count_head.weight.grad) > 0
        assert output['region_counts'].shape == (1, 2, region_count)
        assert (output['region_counts'][~mask.any(-1)] == 0).all()
    model.update_codebooks(output)
    assert model.top_book.updates == 1 and model.bottom_book.updates == 1

    model.eval()
    with torch.no_grad():
        top, bottom = model.encode_prequant(batch)
        conditions_only = {key: value for key, value in batch.items() if key not in ('points', 'mask')}
        reconstructed, valid = model.decode_prequant(top, bottom, conditions_only, mask.any(-1))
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
    # A checkpoint saved before the opt-in feature must still resume baseline training.
    for field in ('limb_region_queries', 'limb_region_layout', 'limb_region_radius_m', 'limb_region_weight'):
        del checkpoint['identity']['model'][field]
    torch.save(checkpoint, last)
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


def test_region_layout_defaults_and_legacy_checkpoint_identity():
    index = dict(feature_dim=2, window=15, normalization=dict(xyz_scale=1.))
    cli = ['--cache', 'cache', '--output', 'output', '--steps', '1', '--limb-region-queries']
    config, data = _configuration(_arguments(cli), index, None)
    assert config.limb_region_layout == 'whole9_v2'
    assert data['batch_size'] == 8
    _, explicit = _configuration(_arguments([*cli, '--batch-size', '2']), index, None)
    assert explicit['batch_size'] == 2

    old_model = asdict(config)
    del old_model['limb_region_layout']
    previous = dict(identity=dict(model=old_model, data=dict(data, batch_size=8)))
    restored, saved_data = _configuration(_arguments(cli), index, previous)
    assert restored.limb_region_layout == 'split12_v1'
    assert saved_data['batch_size'] == 8
    assert RadarVQVAEConfig.from_checkpoint(old_model) == restored
    # Explicit migration changes the manifest identity, even though parameter shapes match.
    migrated, _ = _configuration(_arguments([*cli, '--limb-region-layout', 'whole9_v2']), index, previous)
    assert asdict(migrated) != asdict(restored)
    with pytest.raises(ValueError, match='unknown limb region layout'):
        RadarVQVAEConfig(**(old_model | {'limb_region_layout': 'invalid'}))
