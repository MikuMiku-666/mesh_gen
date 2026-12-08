import csv
from dataclasses import asdict
import json

import numpy as np
import pytest
import torch

from radar_diffusion.evaluate_vqvae2 import PROTOCOL, codec_dataset
from radar_diffusion.latent_flow import PairedClips, SimulatedPointEncoder
from radar_diffusion.physics_condition import prepare_training_cache
from radar_diffusion.train import cache_manifest, load_checkpoint_file
from radar_diffusion.train_latent_flow import main
from radar_diffusion.vqvae2 import RadarVQVAE2, RadarVQVAEConfig
from test_physics_training_cache import fixture


def _simulate_export(cache, index, root):
    for split in ('train', 'val'):
        for name in index['splits'][split]:
            out = root / name
            out.mkdir(parents=True)
            with np.load(cache / index['sequences'][name]['file'], allow_pickle=False) as data:
                times = data['timestamps']
            records = []
            with (out / 'points.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                for i, time in enumerate(times):
                    points = [1., 1.04, 0., 0., 1., 1., .18, -1.21] if i % 3 else [0.] * 4
                    writer.writerow([str(time), *points])
                    records.append(dict(frame=i, timestamp=str(time), point_count=2 if i % 3 else 0))
            (out / 'frames.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            (out / 'config.json').write_text(json.dumps(dict(smpl='test', rd_top_k=128, emitted_frames=len(times))))


@pytest.mark.parametrize(('source_encoder', 'smpl_conditioning'), (
    ('ptv2', 'pooled'), ('frozen_ae', 'pooled'), ('ptv2', 'cross_attention')))
def test_latent_flow_frozen_then_joint_cpu(fixture, tmp_path, monkeypatch, source_encoder, smpl_conditioning):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    rf = tmp_path / 'rf'
    _simulate_export(cache, index, rf)
    config = RadarVQVAEConfig(
        feature_dim=index['feature_dim'], window=index['window'], xyz_scale=index['normalization']['xyz_scale'],
        clip_frames=2, context_frames=0, count_levels=(1, 2, 4), tier_boundaries=(.5, 1.5),
        width=12, heads=3, point_width=12, point_groups=3, point_depths=(1, 1, 1),
        top_slots=2, bottom_slots=4, coarse_points=4, latent_dim=8,
        latent_mode='continuous_vector', vector_dim=16, doppler_weight=.02)
    codec = RadarVQVAE2(config)
    codec_path = tmp_path / 'codec.pt'
    torch.save(dict(protocol=PROTOCOL, model_state_dict=codec.state_dict(),
                    identity=dict(model=asdict(config), cache_fingerprint=cache_manifest(cache, index)['fingerprint'])),
               codec_path)
    output = tmp_path / 'run'
    common = ['--codec', str(codec_path), '--cache', str(cache), '--rf-root', str(rf),
              '--output', str(output), '--device', 'cpu', '--width', '12', '--heads', '3', '--depth', '1',
              '--source-encoder', source_encoder,
              '--smpl-conditioning', smpl_conditioning,
              '--batch-size', '2', '--validation-clips', '2', '--steps', '1', '--val-steps', '1', '--joint-steps', '1']
    modes = []
    initial_source = []
    original = RadarVQVAE2.decode_latent
    source_forward = SimulatedPointEncoder.forward

    def check_decoder(self, *args, **kwargs):
        modes.append((torch.is_grad_enabled(), self.decoder.doppler_head.weight.requires_grad,
                      any(p.requires_grad for p in self.encoder.parameters())))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(RadarVQVAE2, 'decode_latent', check_decoder)

    def check_source(self, *args):
        if torch.is_grad_enabled() and not initial_source:
            initial_source.append(self.points.stem.weight.detach().clone())
        return source_forward(self, *args)

    monkeypatch.setattr(SimulatedPointEncoder, 'forward', check_source)
    assert main(common) == 0
    frozen = load_checkpoint_file(output / 'last.pt')
    assert frozen['decoder'] is None
    assert set(modes) == {(False, False, False)}
    stem = 'source_encoder.points.stem.weight'
    if source_encoder == 'ptv2':
        # Verify that the Doppler input column itself is updated in the frozen-decoder stage.
        assert not torch.equal(frozen['flow'][stem][:, 3], initial_source[0][:, 3])
    else:
        assert not initial_source and stem not in frozen['flow']
        assert 'source_encoder' not in frozen['identity']['flow']
    attention_key = 'smpl_attention.in_proj_weight'
    attention_before = frozen['flow'].get(attention_key)
    assert main([*common, '--steps', '2', '--resume', str(output / 'last.pt')]) == 0
    frozen = load_checkpoint_file(output / 'last.pt')
    assert frozen['step'] == 2 and frozen['schedule']['decay_steps'] == 1
    if smpl_conditioning == 'cross_attention':
        assert frozen['identity']['flow']['smpl_conditioning'] == smpl_conditioning
        assert not torch.equal(frozen['flow'][attention_key], attention_before)
    else:
        assert attention_before is None and 'smpl_conditioning' not in frozen['identity']['flow']
    modes.clear()
    assert main([*common, '--stage', 'finetune', '--resume', str(output / 'last.pt')]) == 0
    tuned = load_checkpoint_file(output / 'last.pt')
    assert tuned['step'] == 3 and tuned['phase_step'] == 1
    assert (True, True, False) in modes
    assert not torch.equal(tuned['decoder']['doppler_head.weight'], codec.decoder.doppler_head.weight)
    assert not torch.equal(tuned['flow']['out.1.weight'], frozen['flow']['out.1.weight'])
    if source_encoder == 'ptv2':
        assert not torch.equal(tuned['flow'][stem], frozen['flow'][stem])
    reports = [json.loads(line) for line in (output / 'validation.jsonl').read_text().splitlines()]
    assert [r['stage'] for r in reports] == ['flow', 'flow', 'finetune']
    assert 'velocity_w1_mps' in reports[-1]['sequence_macro']
    assert 'generated_fast_fraction' in reports[-1]['sequence_macro']

    # An apparently valid simulator row with the wrong source timestamp fails the join.
    val_seq = index['splits']['val'][0]
    points = rf / val_seq / 'points.csv'
    first, rest = points.read_text().split('\n', 1)
    points.write_text('-1,' + first.split(',', 1)[1] + '\n' + rest)
    with pytest.raises(ValueError, match='unaligned simulator export'):
        main([*common, '--output', str(tmp_path / 'bad')])


def _stage2_config(index):
    return RadarVQVAEConfig(
        feature_dim=index['feature_dim'], window=index['window'], xyz_scale=index['normalization']['xyz_scale'],
        clip_frames=2, context_frames=0, count_levels=(1, 2, 4), tier_boundaries=(.5, 1.5),
        width=12, heads=3, point_width=12, point_groups=3, point_depths=(1, 1, 1),
        top_slots=2, bottom_slots=4, coarse_points=4, latent_dim=8,
        latent_mode='continuous_vector', vector_dim=16, doppler_weight=.02)


def _budget_aug_spec(dataset):
    source = max(set(dataset.default_budgets))
    targets = [level for level in dataset.policy.levels if level < source]
    assert targets, 'fixture needs a clip above the smallest count level'
    return f'{source}:{max(targets)}'


def test_stage_two_train_dataset_uses_stage_a_budget_aug(fixture, tmp_path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    config = _stage2_config(index)
    kwargs = dict(seed=7, voxel_m=.1, stride=1, preload=False, memory_sequences=8)
    base = codec_dataset(cache, 'train', config, **kwargs)
    spec = _budget_aug_spec(base)
    augmented = codec_dataset(cache, 'train', config, budget_aug=spec, **kwargs)
    variants = [i for i, (budget, default) in enumerate(
        zip(augmented.sample_budgets, augmented.default_budgets, strict=True)) if budget != default]
    assert variants
    rf = tmp_path / 'rf'
    _simulate_export(cache, index, rf)
    paired = PairedClips(augmented, rf)
    positions = [i for i, index_ in enumerate(paired.indices)
                 if augmented.sample_budgets[int(index_)] != augmented.default_budgets[int(index_)]]
    assert positions
    position = positions[0]
    item = paired[position]
    index_ = int(paired.indices[position])
    assert int(item['budget']) == augmented.sample_budgets[index_]
    assert int(item['tier']) == augmented.default_tiers[index_]
    assert item['rf_xyzv'].shape[-2:] == (128, 4)
    assert item['rf_mask'].shape[-1] == 128


@pytest.mark.parametrize('budget_aug_enabled', [True, False])
def test_latent_flow_stage_a_budget_aug(fixture, tmp_path, budget_aug_enabled):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    config = _stage2_config(index)
    kwargs = dict(seed=7, voxel_m=.1, stride=1, preload=False, memory_sequences=8)
    spec = _budget_aug_spec(codec_dataset(cache, 'train', config, **kwargs))
    rf = tmp_path / 'rf'
    _simulate_export(cache, index, rf)
    codec = RadarVQVAE2(config)
    codec_path = tmp_path / 'codec.pt'
    torch.save(dict(protocol=PROTOCOL, model_state_dict=codec.state_dict(),
                    identity=dict(model=asdict(config),
                                  cache_fingerprint=cache_manifest(cache, index)['fingerprint'],
                                  data={'budget_aug': spec})), codec_path)
    output = tmp_path / 'run'
    assert main(['--codec', str(codec_path), '--cache', str(cache), '--rf-root', str(rf),
                 '--output', str(output), '--device', 'cpu', '--width', '12', '--heads', '3',
                 '--depth', '1', '--source-encoder', 'ptv2', '--batch-size', '2',
                 '--validation-clips', '2', '--steps', '1', '--val-steps', '1',
                 '--joint-steps', '1', *([] if budget_aug_enabled else ['--no-stage-a-budget-aug'])]) == 0
    saved = load_checkpoint_file(output / 'last.pt')
    assert saved['identity']['budget_aug'] == (spec if budget_aug_enabled else None)


def test_stage_two_rejects_vq_codec(fixture, tmp_path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    config = RadarVQVAEConfig(
        feature_dim=index['feature_dim'], window=index['window'], xyz_scale=index['normalization']['xyz_scale'],
        clip_frames=2, context_frames=0, count_levels=(1, 2, 4), tier_boundaries=(.5, 1.5),
        width=12, heads=3, point_width=12, point_groups=3, point_depths=(1, 1, 1),
        top_slots=2, bottom_slots=4, coarse_points=4, latent_dim=8)
    codec = RadarVQVAE2(config)
    codec_path = tmp_path / 'vq_codec.pt'
    torch.save(dict(protocol=PROTOCOL, model_state_dict=codec.state_dict(),
                    identity=dict(model=asdict(config), cache_fingerprint='')), codec_path)
    with pytest.raises(ValueError, match='continuous-vector XYZV'):
        main(['--codec', str(codec_path), '--cache', str(cache), '--rf-root', str(tmp_path / 'rf'),
              '--output', str(tmp_path / 'run'), '--device', 'cpu', '--steps', '1'])


def test_latent_flow_plateau_stop_uses_large_validation(fixture, tmp_path):
    geo, physics, cache = fixture
    index = prepare_training_cache(geo, physics, cache)
    rf = tmp_path / 'rf'
    _simulate_export(cache, index, rf)
    config = RadarVQVAEConfig(
        feature_dim=index['feature_dim'], window=index['window'], xyz_scale=index['normalization']['xyz_scale'],
        clip_frames=2, context_frames=0, count_levels=(1, 2, 4), tier_boundaries=(.5, 1.5),
        width=12, heads=3, point_width=12, point_groups=3, point_depths=(1, 1, 1),
        top_slots=2, bottom_slots=4, coarse_points=4, latent_dim=8,
        latent_mode='continuous_vector', vector_dim=16, doppler_weight=.02)
    codec_path = tmp_path / 'codec.pt'
    torch.save(dict(protocol=PROTOCOL, model_state_dict=RadarVQVAE2(config).state_dict(),
                    identity=dict(model=asdict(config),
                                  cache_fingerprint=cache_manifest(cache, index)['fingerprint'])),
               codec_path)
    output = tmp_path / 'plateau'
    assert main(['--codec', str(codec_path), '--cache', str(cache), '--rf-root', str(rf),
                 '--output', str(output), '--device', 'cpu', '--width', '12', '--heads', '3', '--depth', '1',
                 '--batch-size', '2', '--validation-clips', '2', '--val-steps', '1', '--steps', '4',
                 '--milestone-validation-every', '1', '--stop-after-plateau', '1',
                 '--plateau-min-delta', '1e9']) == 0
    assert load_checkpoint_file(output / 'last.pt')['step'] == 2
    milestones = (output / 'validation_milestones.jsonl').read_text(encoding='utf-8').strip().splitlines()
    assert len(milestones) == 2



if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__]))
