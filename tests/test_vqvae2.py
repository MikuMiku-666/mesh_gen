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
    assert output['coarse_points'].shape == (1, 2, coarse_points, 3)
    assert not output['coarse_mask'][0, 1].any()
    assert (output['coarse_points'][~output['coarse_mask']] == 0).all()
    assert output['losses']['coarse_chamfer'] > 0
    # The auxiliary loss reaches the coarse coordinate head without passing through folding.
    coarse_grad, = torch.autograd.grad(output['losses']['coarse_chamfer'],
                                      model.decoder.coarse_xyz.weight, retain_graph=True)
    assert torch.isfinite(coarse_grad).all() and torch.count_nonzero(coarse_grad) > 0
    base_loss = output['losses']['reconstruction'] + model.config.commitment_weight * (
        output['losses']['commit_top'] + output['losses']['commit_bottom'])
    if regional:
        base_loss = base_loss + model.config.limb_region_weight * sum(
            output['losses'][key] for key in ('region_count', 'region_geometry', 'region_center'))
    torch.testing.assert_close(output['losses']['loss'],
                               base_loss + model.config.coarse_weight * output['losses']['coarse_chamfer'])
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
    assert empty['losses']['coarse_chamfer'] == 0 and not empty['coarse_mask'].any()
    assert model.top_book.updates == 1 and model.bottom_book.updates == 1


@pytest.mark.parametrize('coarse_weight', [0., .1])
def test_train_vqvae2_resume_and_report(fixture, tmp_path, coarse_weight):
    geometry, physics, cache = fixture
    prepare_training_cache(geometry, physics, cache)
    output = tmp_path / 'vqvae2'
    common = ['--cache', str(cache), '--output', str(output), '--device', 'cpu',
              '--eval-every', '1', '--save-every', '1']
    settings = ['--batch-size', '2', '--validation-clips', '1', '--clip-frames', '3',
                '--context-frames', '6', '--count-levels', '2', '4', '8', '--coarse-points', '4',
                '--width', '12', '--heads', '3', '--point-width', '12', '--point-groups', '3',
                '--point-depths', '1', '1', '1', '--top-slots', '2', '--bottom-slots', '4',
                '--latent-dim', '8', '--top-codes', '8', '--bottom-codes', '16',
                '--coarse-weight', str(coarse_weight), '--lr-schedule', 'constant',
                '--warmup-steps', '0', '--min-lr', '0']
    train([*common, *settings, '--steps', '1'])
    last = output / 'last.pt'
    checkpoint = load_checkpoint_file(last)
    assert checkpoint['step'] == checkpoint['optimizer_steps'] == 1
    assert checkpoint['model_state_dict']['top_book.updates'] == 1
    assert (output / 'best_reconstruction.pt').is_file()
    # A checkpoint saved before the opt-in feature must still resume baseline training.
    del checkpoint['identity']['data']['budget_aug']
    del checkpoint['identity']['model']['latent_mode']
    del checkpoint['identity']['model']['vector_dim']
    del checkpoint['identity']['model']['doppler_weight']
    del checkpoint['identity']['model']['doppler_step_mps']
    for field in ('limb_region_queries', 'limb_region_layout', 'limb_region_radius_m', 'limb_region_weight'):
        del checkpoint['identity']['model'][field]
    if coarse_weight == 0:
        # Pre-supervision checkpoints must not silently enable a different objective.
        del checkpoint['identity']['model']['coarse_weight']
        from radar_diffusion.vqvae2_lr import LR_DEFAULTS
        for field in LR_DEFAULTS:
            del checkpoint['identity']['data'][field]
        del checkpoint['lr_scheduler_state_dict']
    torch.save(checkpoint, last)
    with pytest.raises(ValueError, match='same codec'):
        train([*common, '--steps', '2', '--resume', str(last), '--coarse-weight', '.3'])
    with pytest.raises(ValueError, match='same codec'):
        train([*common, '--steps', '2', '--resume', str(last), '--budget-aug', '4:2'])
    train([*common, '--steps', '2', '--resume', str(last)])
    checkpoint = load_checkpoint_file(last)
    assert checkpoint['step'] == checkpoint['optimizer_steps'] == 2
    assert checkpoint['model_state_dict']['top_book.updates'] == 2
    assert checkpoint['model_state_dict']['bottom_book.updates'] == 2
    assert checkpoint['identity']['model']['coarse_weight'] == coarse_weight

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
    assert report['losses']['coarse_chamfer'] >= 0
    if coarse_weight:
        assert report['losses']['coarse_chamfer'] > 0


def test_region_layout_defaults_and_legacy_checkpoint_identity():
    index = dict(feature_dim=2, window=15, normalization=dict(xyz_scale=1.))
    cli = ['--cache', 'cache', '--output', 'output', '--steps', '1', '--limb-region-queries']
    config, data = _configuration(_arguments(cli), index, None)
    assert config.limb_region_layout == 'whole9_v2'
    assert data['batch_size'] == 8
    assert config.coarse_weight == .1
    assert data['lr_schedule'] == 'cosine' and data['warmup_steps'] == 1000
    _, explicit = _configuration(_arguments([*cli, '--batch-size', '2']), index, None)
    assert explicit['batch_size'] == 2

    old_model = asdict(config)
    del old_model['limb_region_layout']
    del old_model['coarse_weight']
    previous = dict(identity=dict(model=old_model, data=dict(data, batch_size=8)))
    from radar_diffusion.vqvae2_lr import LR_DEFAULTS
    for field in LR_DEFAULTS:
        del previous['identity']['data'][field]
    restored, saved_data = _configuration(_arguments(cli), index, previous)
    assert restored.limb_region_layout == 'split12_v1'
    assert restored.coarse_weight == 0
    assert saved_data['batch_size'] == 8
    assert saved_data['lr_schedule'] == 'constant' and saved_data['warmup_steps'] == 0
    assert RadarVQVAEConfig.from_checkpoint(old_model) == restored
    # Explicit migration changes the manifest identity, even though parameter shapes match.
    migrated, _ = _configuration(_arguments([*cli, '--limb-region-layout', 'whole9_v2']), index, previous)
    assert asdict(migrated) != asdict(restored)
    with pytest.raises(ValueError, match='unknown limb region layout'):
        RadarVQVAEConfig(**(old_model | {'limb_region_layout': 'invalid'}))
    for weight in (-1., float('nan'), float('inf')):
        with pytest.raises(ValueError, match='loss weights'):
            RadarVQVAEConfig(**(old_model | {'coarse_weight': weight}))


@pytest.mark.parametrize(('latent_mode', 'doppler_weight'), [
    ('vq', 0.), ('continuous_tokens', 0.), ('continuous_vector', 0.), ('continuous_vector', .02)])
def test_train_vqvae2_budget_aug_smoke(fixture, tmp_path, latent_mode, doppler_weight):
    geometry, physics, cache = fixture
    prepare_training_cache(geometry, physics, cache)
    output = tmp_path/'aug'
    train(['--cache', str(cache), '--output', str(output), '--device', 'cpu',
           '--eval-every', '100', '--save-every', '100', '--epochs', '1',
           '--batch-size', '2', '--validation-clips', '1', '--clip-frames', '3',
           '--context-frames', '6', '--count-levels', '1', '2', '4',
           '--tier-boundaries', '0.5', '1.5',
           '--coarse-points', '4', '--width', '12', '--heads', '3',
           '--point-width', '12', '--point-groups', '3', '--point-depths', '1', '1', '1',
           '--top-slots', '2', '--bottom-slots', '4', '--latent-dim', '8',
           '--top-codes', '8', '--bottom-codes', '16',
           '--latent-mode', latent_mode, '--vector-dim', '32',
           '--doppler-weight', str(doppler_weight),
           '--lr-schedule', 'constant', '--warmup-steps', '0', '--min-lr', '0',
           '--budget-aug', '4:2:1,4:1:1'])
    checkpoint = load_checkpoint_file(output/'last.pt')
    assert checkpoint['identity']['model']['latent_mode'] == latent_mode
    assert checkpoint['identity']['data']['budget_aug'] == '4:1,4:2'
    info = json.loads((output/'config.json').read_text(encoding='utf-8'))
    assert info['training_budget_aug'] == '4:1,4:2'
    counts = info['training_budget_counts']
    assert counts['1'] == counts['2'] == counts['4'] > 0
    assert sum(counts.values()) == info['training_clips']
    assert info['training_budget_variant_clips'] == counts['1'] + counts['2']
    assert checkpoint['step'] == checkpoint['optimizer_steps'] == (info['training_clips'] + 1) // 2

    report_path = output/'paired.json'
    evaluate(['--cache', str(cache), '--checkpoint', str(output/'last.pt'), '--device', 'cpu',
              '--output', str(report_path), '--max-clips', '1', '--budget-pair', '4:1'])
    report = json.loads(report_path.read_text(encoding='utf-8'))
    assert report['latent_mode'] == latent_mode
    pair = report['budget_pair']
    assert (pair['source_budget'], pair['target_budget']) == (4, 1)
    assert report['count_vs_raw'] == dict(reconstruction_mean=4., raw_mean=2., mae=2.)
    same, cross = pair['target_latent'], pair['nominal_latent']
    if latent_mode != 'vq':
        assert same['codebooks'] is None
        assert 'commit_top' not in same['losses']
    assert same['clips'] == cross['clips'] == report['clips'] == 1
    assert same['count_vs_raw'] == cross['count_vs_raw'] == dict(reconstruction_mean=1., raw_mean=2., mae=1.)
    assert same['spatial']['canonical_vs_raw'] == cross['spatial']['canonical_vs_raw']
    assert cross['spatial']['reconstruction_vs_raw']['overall']['f1_10cm']['mean'] is not None
    if doppler_weight:
        assert report['losses']['doppler_nll'] > 0
        for evaluated in (report, same, cross):
            metrics = evaluated['xyzv']['reconstruction_vs_canonical']['sequence_macro']
            assert metrics['velocity_w1_mps']['mean'] is not None
            assert metrics['xyzv_mass_tv_10cm']['mean'] is not None


@pytest.mark.parametrize(('latent_mode', 'doppler_weight'), [
    ('continuous_tokens', 0.), ('continuous_vector', 0.), ('continuous_vector', .02)])
def test_continuous_codec_latent_roundtrip_and_empty_gradient(latent_mode, doppler_weight):
    config = RadarVQVAEConfig(feature_dim=2, window=3, xyz_scale=1., clip_frames=2,
        context_frames=0, count_levels=(8,), width=12, heads=3, point_width=12, point_groups=3,
        point_depths=(1, 1, 1), neighbours=4, top_slots=2, bottom_slots=4, coarse_points=4,
        latent_dim=8, latent_mode=latent_mode, vector_dim=32, doppler_weight=doppler_weight)
    model = RadarVQVAE2(config)
    mask = torch.tensor([True, False]).view(1, 2, 1).expand(1, 2, 8)
    conditions = dict(budget=torch.tensor([8]), features=torch.zeros(1, 2, 3, 2),
        joint_features=torch.zeros(1, 2, 3, 24, 17), surface_features=torch.zeros(1, 2, 4, 22),
        physics_region_features=torch.zeros(1, 2, 4, 13), physics_global_features=torch.zeros(1, 2, 8))
    batch = dict(conditions, points=torch.randn(1, 2, 8, 3), mask=mask)
    if doppler_weight:
        batch['velocity'] = torch.ones_like(mask, dtype=torch.float32) * config.doppler_step_mps
    result = model(batch)
    result['losses']['loss'].backward()
    assert not any('book.' in key for key in model.state_dict())
    assert torch.linalg.vector_norm(model.encoder.stem.weight.grad) > 0
    if latent_mode == 'continuous_vector':
        assert torch.linalg.vector_norm(model.to_vector.weight.grad) > 0
        assert torch.linalg.vector_norm(model.decoder.vector_queries.weight.grad) > 0
    if doppler_weight:
        assert result['losses']['doppler_nll'] > 0
        assert torch.linalg.vector_norm(model.decoder.doppler_head.weight.grad) > 0
    model.eval()
    with torch.no_grad():
        latent = model.encode_latent(batch)
        if latent_mode == 'continuous_vector':
            assert latent.shape == (1, 2, 32)
            assert torch.count_nonzero(latent[:, 1]) == 0
        else:
            assert [item.shape for item in latent] == [(1, 2, 2, 8), (1, 2, 4, 8)]
        points, decoded_mask = model.decode_latent(latent, conditions, mask.any(-1))
        torch.testing.assert_close(points, model(batch)['points'])
        assert torch.equal(decoded_mask, mask)
        if doppler_weight:
            xyz_only = dict(conditions, points=batch['points'], mask=mask)
            changed_v = dict(batch, velocity=-batch['velocity'])
            torch.testing.assert_close(latent, model.encode_latent(xyz_only))
            torch.testing.assert_close(latent, model.encode_latent(changed_v))
            torch.testing.assert_close(model(batch)['doppler_logits'], model(changed_v)['doppler_logits'])
            xyzv, xyzv_mask = model.decode_xyzv(
                latent, conditions, mask.any(-1), generator=torch.Generator().manual_seed(1))
            torch.testing.assert_close(xyzv[..., :3], points)
            assert torch.equal(xyzv_mask, mask) and xyzv.shape == (1, 2, 8, 4)
            assert not xyzv[~mask].any()

    model.train()
    model.zero_grad(set_to_none=True)
    result = model(dict(batch, mask=torch.zeros_like(mask)))
    result['losses']['loss'].backward()
    assert not result['mask'].any() and result['losses']['loss'] == 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_budget_aug_config_defaults_and_legacy_identity():
    index = dict(feature_dim=2, window=15, normalization=dict(xyz_scale=1.))
    cli = ['--cache', 'cache', '--output', 'output', '--steps', '1',
           '--budget-aug', '64:32:0.5,128:64']
    config, data = _configuration(_arguments(cli), index, None)
    assert data['budget_aug'] == '64:32:0.5,128:64'
    assert data['batch_size'] == 2
    previous = dict(identity=dict(model=asdict(config), data=dict(data)))
    _, saved = _configuration(
        _arguments(['--cache', 'cache', '--output', 'output', '--steps', '1']), index, previous)
    assert saved['budget_aug'] == data['budget_aug']
    legacy = dict(identity=dict(model=asdict(config),
                                data={k: v for k, v in data.items() if k != 'budget_aug'}))
    _, legacy_data = _configuration(
        _arguments(['--cache', 'cache', '--output', 'output', '--steps', '1']), index, legacy)
    assert legacy_data['budget_aug'] is None
    with pytest.raises(ValueError):
        _configuration(_arguments(['--cache', 'cache', '--output', 'output', '--steps', '1',
                                   '--budget-aug', '32:64']), index, None)


def test_coarse_loss_uses_all_gt_returns_independently_of_folding():
    model = RadarVQVAE2(RadarVQVAEConfig(feature_dim=2, window=3, xyz_scale=1., clip_frames=1,
        context_frames=0, count_levels=(8,), width=12, heads=3, point_width=12, point_groups=3,
        point_depths=(1, 1, 1), neighbours=4, top_slots=2, bottom_slots=4, coarse_points=4,
        latent_dim=8, top_codes=8, bottom_codes=16)).eval()
    points = torch.zeros(1, 1, 8, 3)
    points[0, 0, -1, 0] = 2.
    batch = dict(points=points, mask=torch.ones(1, 1, 8, dtype=torch.bool), budget=torch.tensor([8]),
        features=torch.zeros(1, 1, 3, 2), joint_features=torch.zeros(1, 1, 3, 24, 17),
        surface_features=torch.zeros(1, 1, 4, 22), physics_region_features=torch.zeros(1, 1, 4, 13),
        physics_global_features=torch.zeros(1, 1, 8))
    model.decoder.coarse_xyz.register_forward_hook(lambda _, inputs, out: out * 0)
    # Deliberately move final points away: coarse supervision must act before folding.
    model.decoder.fold[-1].register_forward_hook(lambda _, inputs, out: out * 0 + 50)
    with torch.no_grad():
        result = model(batch)
        # Forward distances are zero; reverse distances are seven zeros and one 2^2.
        torch.testing.assert_close(result['losses']['coarse_chamfer'], torch.tensor(.5))
        assert result['losses']['chamfer'] > 100
        permutation = torch.tensor([7, 3, 0, 6, 4, 1, 5, 2])
        reordered = model(dict(batch, points=points[:, :, permutation]))
        torch.testing.assert_close(reordered['losses']['coarse_chamfer'], result['losses']['coarse_chamfer'])


def test_train_vqvae2_large_validation_plateau_stop(fixture, tmp_path):
    geometry, physics, cache = fixture
    prepare_training_cache(geometry, physics, cache)
    output = tmp_path / 'plateau'
    common = ['--cache', str(cache), '--output', str(output), '--device', 'cpu',
              '--eval-every', '1', '--save-every', '1',
              '--batch-size', '2', '--validation-clips', '1', '--clip-frames', '3',
              '--context-frames', '6', '--count-levels', '2', '4', '8', '--coarse-points', '4',
              '--width', '12', '--heads', '3', '--point-width', '12', '--point-groups', '3',
              '--point-depths', '1', '1', '1', '--top-slots', '2', '--bottom-slots', '4',
              '--latent-dim', '8', '--top-codes', '8', '--bottom-codes', '16',
              '--lr-schedule', 'constant', '--warmup-steps', '0', '--min-lr', '0']
    assert train([*common, '--steps', '6', '--milestone-validation-every', '1',
                  '--stop-after-plateau', '1', '--plateau-min-delta', '1e9']) == 0
    assert load_checkpoint_file(output / 'last.pt')['step'] == 2
    milestones = (output / 'validation_milestones.jsonl').read_text(encoding='utf-8').strip().splitlines()
    assert len(milestones) == 2
    assert (output / 'validation_milestones' / '000002.pt').is_file()
