from dataclasses import asdict, replace
import json

import numpy as np
import pytest
import torch

from radar_diffusion.count_tiers import (TierPolicy, canonical_indices, allocation_metrics,
                                         format_budget_aug, parse_budget_aug)
from radar_diffusion.data_v5 import RadarClipDataset, collate_clips
from radar_diffusion.model_v5 import ModelConfigV5, TemporalGeneratorV5
from radar_diffusion.train import create_model, load_model_checkpoint


def tiny_config(**kwargs):
    return ModelConfigV5(window=3, clip_frames=3, width=16, heads=4, blocks=1,
        inducing=3, surface_points=4, max_points=8, count_levels=(2, 4, 8), diffusion_steps=8, **kwargs)


def inputs():
    torch.manual_seed(31)
    features = torch.randn(2, 3, 3, 173)
    kw = dict(center=torch.randn(2, 3, 3), joint_features=torch.randn(2, 3, 3, 24, 17),
        surface_features=torch.randn(2, 3, 4, 22), physics_region_features=torch.randn(2, 3, 4, 13),
        physics_global_features=torch.randn(2, 3, 8))
    counts = torch.tensor([[4, 4, 0], [2, 2, 2]])
    points = torch.randn(2, 3, 4, 3)
    mask = torch.arange(4)[None, None] < counts[..., None]
    return features, kw, points, counts, mask


def test_tier_policy_actual_budgets_and_allocation_metrics():
    policy = TierPolicy()
    assert policy.boundaries == (48., 96., 192.)
    assert policy.assign([0, 100, 110])[1] == 128
    assert policy.assign([1985, 300])[1] == 256
    assert policy.assign([48, 48])[1] == 32
    assert TierPolicy((128,)).assign([10])[1] == 128
    with pytest.raises(ValueError):
        TierPolicy((64, 32))
    y = torch.tensor([0, 1, 2, 0])
    logits = torch.eye(3)[y]*20
    stats = allocation_metrics(logits, y, torch.tensor([1, 1, 1, 0], dtype=torch.bool))
    assert stats['accuracy'] == 1 and stats['probability_mass_tv'] < 1e-8
    assert stats['nll'] < 1e-7 and stats['brier'] < 1e-10
    assert not any('mae' in key.lower() for key in stats)


def test_budget_aug_spec_is_canonical_and_rejects_invalid():
    assert parse_budget_aug(None, (2, 4, 8)) == ()
    pairs = parse_budget_aug('8:4, 4:2:0.5', (2, 4, 8))
    assert pairs == ((4, 2, 0.5), (8, 4, 1.0))
    assert format_budget_aug(pairs) == '4:2:0.5,8:4'
    for fraction in (0.123456789, 0.99999999):
        pairs = ((8, 4, fraction),)
        assert parse_budget_aug(format_budget_aug(pairs), (2, 4, 8)) == pairs
    assert format_budget_aug(()) is None
    for spec in ('4', '4:2:0', '4:2:1.5', '4:4', '2:4', '4:3', '4:2,4:2'):
        with pytest.raises(ValueError):
            parse_budget_aug(spec, (2, 4, 8))


def test_resampling_retains_rows_mass_and_velocity_without_new_xyz():
    x = np.array([[0., 0, 0]]*73 + [[1., 0, 0]]*19 + [[2., 0, 0]]*8)
    idx = canonical_indices(x, 32, 7)
    assert len(np.unique(idx)) == 32
    mass = np.bincount(x[idx, 0].astype(int), minlength=3)
    assert (np.abs(mass - np.array([73, 19, 8])*32/100) < 1).all()
    np.testing.assert_array_equal(idx, canonical_indices(x, 32, 7))
    up = canonical_indices(x[:3], 8, 7)
    np.testing.assert_array_equal(np.unique(up), [0, 1, 2])
    repeats = np.bincount(up)
    assert repeats.max()-repeats.min() <= 1
    assert canonical_indices(np.empty((0, 3)), 32, 7).size == 0


def test_temporal_exchange_reads_noisy_neighbors_is_set_equivariant_and_clip_local():
    features, kw, x, counts, mask = inputs()
    model = TemporalGeneratorV5(tiny_config()).eval()
    t = torch.tensor([1, 6])
    x.requires_grad_(True)
    v = model.predict_v(x, t, features, counts, mask, **kw)
    gradient = torch.autograd.grad(v[0, 0].square().sum(), x)[0]
    assert gradient[0, 1].abs().sum() > 0  # current noisy neighbor, not only clean conditions
    assert gradient[1].abs().sum() == 0  # another clip cannot communicate
    assert gradient[0, 2].abs().sum() == 0  # empty frame is not a fake zero return
    permutation = torch.tensor([2, 0, 3, 1])
    permuted = model.predict_v(x[:, :, permutation], t, features, counts, mask[:, :, permutation], **kw)
    torch.testing.assert_close(permuted, v[:, :, permutation], atol=2e-6, rtol=2e-5)
    independent = TemporalGeneratorV5(replace(tiny_config(), temporal_attention=False)).eval()
    independent.load_state_dict(model.state_dict(), strict=False)
    independent_v = independent.predict_v(x, t, features, counts, mask, **kw)
    independent_gradient = torch.autograd.grad(independent_v[0, 0].square().sum(), x)[0]
    assert independent_gradient[0, 1].abs().sum() == 0


def test_joint_loss_shared_diffusion_time_independent_noise_and_empty_safety(monkeypatch):
    features, kw, x, counts, mask = inputs()
    model = create_model(asdict(tiny_config()))
    original = model._clip_v
    observations = []

    def capture(noisy, t, condition, n, m):
        observations.append((noisy.detach().clone(), t.detach().clone()))
        return original(noisy, t, condition, n, m)

    monkeypatch.setattr(model, '_clip_v', capture)
    loss = model.loss(features, x*0, mask, counts, tier=torch.tensor([1, 0]),
        tier_valid=torch.tensor([True, True]), generator=torch.Generator().manual_seed(2), **kw)
    assert all(torch.isfinite(value) for value in loss.values())
    assert not any('mae' in key for key in loss)
    noisy, t = observations[0]
    assert t.shape == (2,)
    assert not torch.equal(noisy[0, 0], noisy[0, 1])
    loss['loss'].backward()
    assert model.set_blocks[0].temporal_attention.in_proj_weight.grad.abs().sum() > 0
    assert model.count_head[-1].weight.grad.abs().sum() > 0
    empty = model.loss(features, x*0, mask*False, counts*0, tier=torch.tensor([0, 0]),
                       tier_valid=torch.tensor([False, False]), **kw)
    assert all(torch.isfinite(value) for value in empty.values())
    empty['loss'].backward()
    assert empty['diffusion_loss'] == 0 and empty['tier_loss'] == 0
    with pytest.raises(ValueError, match='shared diffusion'):
        model.predict_v(x, torch.ones(2, 3, dtype=torch.long), features, counts, mask, **kw)


def test_sampling_autonomous_tiers_reproducibility_and_empty_masks():
    features, kw, x, counts, mask = inputs()
    model = TemporalGeneratorV5(tiny_config()).eval()
    with torch.no_grad():
        model.presence_head.weight.zero_()
        model.presence_head.bias.fill_(100)
    a = model.sample(features, steps=2, generator=torch.Generator().manual_seed(20), **kw)
    b = model.sample(features, steps=2, generator=torch.Generator().manual_seed(20), **kw)
    torch.testing.assert_close(a['points'], b['points'], rtol=0, atol=0)
    assert set(a['counts'].flatten().tolist()) <= {2, 4, 8}
    assert (a['counts'] == a['counts'][:, :1]).all()
    assert torch.equal(a['mask'].sum(-1), a['counts'])
    empty = model.sample(features, steps=1, presence=torch.zeros(2, 3, dtype=torch.bool), **kw)
    assert empty['points'].shape == (2, 3, 0, 3)
    assert empty['counts'].sum() == 0


def test_spatial_initialization_preserves_new_schedule_and_tier_head():
    from radar_diffusion.model_v4 import ModelConfigV4, SingleFrameGeneratorV4
    cfg = tiny_config(noise_schedule='cosine')
    values = {k: v for k, v in asdict(cfg).items() if k in ModelConfigV4.__dataclass_fields__}
    values.update(architecture='radar_visibility_v4', max_points=20, noise_schedule='linear')
    source = SingleFrameGeneratorV4(ModelConfigV4(**values))
    target = TemporalGeneratorV5(cfg)
    bars = target.alpha_bars.clone()
    head = target.count_head[-1].weight.clone()
    target.initialize_spatial(source)
    torch.testing.assert_close(target.set_blocks[0].point_to_inducing.in_proj_weight,
                               source.set_blocks[0].point_to_inducing.in_proj_weight)
    torch.testing.assert_close(target.count_embedding.weight, source.count_embedding.weight[:9])
    torch.testing.assert_close(target.alpha_bars, bars)
    torch.testing.assert_close(target.count_head[-1].weight, head)


def write_frame_cache(root):
    root.mkdir()
    counts = np.array([1, 2, 0, 3, 8, 2, 1, 2, 1])
    attributes = np.arange(counts.sum()*4, dtype=np.float32).reshape(-1, 4)*.01
    np.savez(root/'a.npz', centers=np.array([1, 2, 3, 5, 6, 7]),
        offsets=np.r_[0, counts.cumsum()], attributes=attributes, translations=np.zeros((9, 3), np.float32),
        features=np.zeros((9, 2), np.float32), timestamps=np.arange(9)*.1, frame_indices=np.arange(9))
    index = dict(window=3, normalization=dict(feature_mean=[0, 0], feature_scale=[1, 1], xyz_scale=1),
        splits=dict(train=['a']), sequences=dict(a=dict(samples=6, file='a.npz')))
    (root/'index.json').write_text(json.dumps(index), encoding='utf-8')


def test_clips_never_cross_missing_frames_padding_source_rows_and_empty(tmp_path):
    from radar_diffusion.evaluate_v5 import cohort_indices
    root = tmp_path/'cache'
    write_frame_cache(root)
    ds = RadarClipDataset(root, frames=3, policy=TierPolicy((2, 4, 8)), include_velocity=True, preload=True)
    assert len(ds) == 2
    assert cohort_indices(ds, 0, 123) == [0, 1]
    assert ds[0]['frame_index'].tolist() == [1, 2, 3]
    assert ds[1]['frame_index'].tolist() == [5, 6, 7]
    item = ds[0]
    assert item['counts'][1] == 0 and not item['mask'][1].any()
    for frame in (0, 2):
        base = ds.base[frame]
        torch.testing.assert_close(item['points'][frame], base['points'][item['source_rows'][frame]])
        torch.testing.assert_close(item['velocity'][frame], base['velocity'][item['source_rows'][frame]])
    batch = collate_clips([ds[0], ds[1]])
    assert torch.equal(batch['mask'].sum(-1), batch['counts'])
    assert (batch['source_rows'][~batch['mask']] == -1).all()


def write_budget_frame_cache(root):
    root.mkdir()
    counts = np.array([0, 1, 2, 0, 3, 8, 2, 0])
    attributes = np.arange(counts.sum()*4, dtype=np.float32).reshape(-1, 4)*.01
    np.savez(root/'a.npz', centers=np.arange(1, 7),
        offsets=np.r_[0, counts.cumsum()], attributes=attributes, translations=np.zeros((8, 3), np.float32),
        features=np.zeros((8, 2), np.float32), timestamps=np.arange(8)*.1, frame_indices=np.arange(8))
    index = dict(window=3, normalization=dict(feature_mean=[0, 0], feature_scale=[1, 1], xyz_scale=1),
        splits=dict(train=['a'], val=['a']), sequences=dict(a=dict(samples=6, file='a.npz')))
    (root/'index.json').write_text(json.dumps(index), encoding='utf-8')


def test_budget_aug_expands_lower_budget_samples_and_keeps_tier(tmp_path):
    root = tmp_path/'cache'
    write_budget_frame_cache(root)
    policy = TierPolicy((2, 4, 8), boundaries=(2, 5))
    base = RadarClipDataset(root, frames=3, stride=3, policy=policy, preload=True)
    assert base.sample_budgets == [2, 4]
    aug = RadarClipDataset(root, frames=3, stride=3, policy=policy, preload=True,
                           budget_aug=((4, 2, 1.),))
    assert len(aug) == 3 and aug.sample_budgets == [2, 4, 2]
    assert aug.cumulative == [3]
    assert aug.budget_distribution() == {2: 2, 4: 1}
    assert aug[1]['budget'].item() == 4 and aug[1]['tier'].item() == 1
    assert aug[2]['budget'].item() == 2 and aug[2]['tier'].item() == 1
    assert aug[2]['points'].shape == (3, 2, 3)
    assert aug[2]['counts'].tolist() == [2, 2, 2]
    assert aug[2]['mask'].sum(-1).tolist() == [2, 2, 2]
    forced = base.clip_at_budget(1, 2)
    torch.testing.assert_close(forced['points'], aug[2]['points'])
    assert forced['tier'].item() == 1
    assert aug[0]['counts'].tolist() == [2, 2, 0] and not aug[0]['mask'][2].any()
    for frame, base_index in enumerate((3, 4, 5)):
        torch.testing.assert_close(aug[2]['points'][frame],
                                   aug.base[base_index]['points'][aug[2]['source_rows'][frame]])
        torch.testing.assert_close(aug[1]['points'][frame],
                                   aug.base[base_index]['points'][aug[1]['source_rows'][frame]])
    batch = collate_clips([aug[1], aug[2]])
    assert batch['budget'].tolist() == [4, 2]
    assert batch['points'].shape == (2, 3, 4, 3)
    assert batch['mask'][1].sum(-1).tolist() == [2, 2, 2]
    assert batch['mask'][1, :, 2:].sum() == 0
    repeat = RadarClipDataset(root, frames=3, stride=3, policy=policy, preload=True,
                              budget_aug=((4, 2, 1.),))
    assert repeat.starts == aug.starts and repeat.sample_budgets == aug.sample_budgets
    half = RadarClipDataset(root, frames=3, stride=3, policy=policy, preload=True,
                            budget_aug=((4, 2, .5),))
    assert half.sample_budgets[:2] == [2, 4]
    with pytest.raises(ValueError, match='lower'):
        RadarClipDataset(root, frames=3, stride=3, policy=policy, budget_aug=((2, 4, 1.),))
    with pytest.raises(ValueError, match='duplicate'):
        RadarClipDataset(root, frames=3, stride=3, policy=policy,
                         budget_aug=((4, 2, 1.), (4, 2, .5)))
    with pytest.raises(ValueError, match='only supported for training'):
        RadarClipDataset(root, 'val', frames=3, stride=3, policy=policy,
                         budget_aug=((4, 2, 1.),))


def test_temporal_metrics_detect_error_and_report_empty_pairs():
    from radar_diffusion.evaluate_v5 import temporal_rows, summarize
    gt = [np.full((2, 3), x, dtype=float) for x in (0, 1, 2)]
    generated = [x.copy() for x in gt]
    perfect = summarize(temporal_rows(generated, gt, np.array([0, .1, .2]), 's', 0, 0), temporal=True)
    assert perfect['overall']['median_step_error_m']['mean'] == 0
    generated[1] += .5
    bad = summarize(temporal_rows(generated, gt, np.array([0, .1, .2]), 's', 0, 0), temporal=True)
    assert bad['overall']['median_step_error_m']['mean'] > 0
    assert bad['overall']['mean_acceleration_error_mps2']['mean'] > 0


# The existing tiny visibility fixture builds real cache provenance and geometry.
from test_physics_training_cache import fixture


@pytest.mark.parametrize('context_frames', [0, 6])
def test_v5_train_resume_evaluate_and_smpl_only_sample(fixture, tmp_path, context_frames):
    from radar_diffusion.model_v4 import ModelConfigV4
    from radar_diffusion.physics_condition import prepare_training_cache
    from radar_diffusion.train_v5 import main as train
    from radar_diffusion.evaluate_v5 import main as evaluate
    from radar_diffusion.sample_v5 import main as sample
    from radar_diffusion.prepare import export_condition
    geo, physical, combined = fixture
    index = prepare_training_cache(geo, physical, combined)
    run = tmp_path/'v5'
    common = ['--cache', str(combined), '--output', str(run), '--device', 'cpu',
        '--context-frames', str(context_frames),
        '--batch-size', '2', '--eval-every', '1', '--save-every', '1', '--validation-clips', '1',
        '--generation-clips', '1', '--generation-steps', '2', '--generation-repeats', '1']
    train([*common, '--steps', '1', '--clip-frames', '3', '--count-levels', '2', '4', '8',
        '--width', '16', '--heads', '4', '--blocks', '1', '--inducing', '3', '--diffusion-steps', '8'])
    model, cp, _ = load_model_checkpoint(run/'last.pt', torch.device('cpu'))
    assert cp['step'] == 1 and model.config.clip_frames == 3 and model.config.context_frames == context_frames
    assert (run/'best_loss.pt').is_file() and (run/'best_generated.pt').is_file()
    # Changing the data loader on resume must preserve the exact optimizer trajectory.
    train([*common, '--steps', '2', '--resume', str(run/'last.pt'), '--mmap-data'])
    _, cp, _ = load_model_checkpoint(run/'last.pt', torch.device('cpu'))
    assert cp['step'] == 2
    uninterrupted = tmp_path/'v5_uninterrupted'
    other = list(common)
    other[other.index('--output')+1] = str(uninterrupted)
    train([*other, '--steps', '2', '--clip-frames', '3', '--count-levels', '2', '4', '8',
        '--width', '16', '--heads', '4', '--blocks', '1', '--inducing', '3', '--diffusion-steps', '8'])
    _, full, _ = load_model_checkpoint(uninterrupted/'last.pt', torch.device('cpu'))
    for name in cp['model_state_dict']:
        torch.testing.assert_close(cp['model_state_dict'][name], full['model_state_dict'][name], rtol=0, atol=0)
    for name in cp['ema_state_dict']:
        torch.testing.assert_close(cp['ema_state_dict'][name], full['ema_state_dict'][name], rtol=0, atol=0)
    with pytest.raises(ValueError, match='identity differs'):
        train([*common, '--steps', '3', '--resume', str(run/'last.pt'), '--seed', '999'])
    report = tmp_path/'evaluation.json'
    evaluate(['--cache', str(combined), '--checkpoint', str(run/'last.pt'), '--output', str(report),
        '--device', 'cpu', '--max-clips', '1', '--sample-steps', '2', '--repeats', '1'])
    data = json.loads(report.read_text())
    assert data['allocation']['accuracy'] is not None
    assert data['canonicalization']['condition_union_frames'] == (context_frames or 5)
    assert 'generated_vs_raw' in data['temporal']
    assert 'count_mae' not in report.read_text()
    assert 'paired_temporal' not in data

    v4_config = {key: cp['model_config'][key] for key in ModelConfigV4.__dataclass_fields__}
    v4_config['architecture'] = 'radar_visibility_v4'
    v4_checkpoint = tmp_path/'v4.pt'
    torch.save(dict(model_config=v4_config, model_state_dict=create_model(v4_config).state_dict(),
        step=17, **{key: cp[key] for key in ('normalization', 'physics', 'geometry', 'feature_version',
                                           'radar_position_m')}), v4_checkpoint)
    comparison = tmp_path/'comparison.json'
    evaluate(['--cache', str(combined), '--checkpoint', str(run/'last.pt'), '--output', str(comparison),
        '--v4-checkpoint', str(v4_checkpoint), '--device', 'cpu', '--max-clips', '1',
        '--sample-steps', '2', '--repeats', '1'])
    compared = json.loads(comparison.read_text())
    assert compared['conditions'] == data['conditions']
    assert compared['v4_checkpoint']['step'] == 17
    assert 'v4_generated_vs_raw' in compared['spatial']
    assert 'v4_generated_vs_raw' in compared['temporal']
    assert compared['temporal']['generated_vs_raw'] == data['temporal']['generated_vs_raw']
    paired = compared['paired_temporal']
    v4_steps = paired['v4']['overall']['mean_step_error_m']
    v5_steps = paired['v5']['overall']['mean_step_error_m']
    assert v4_steps['samples'] == v5_steps['samples']
    assert v4_steps['samples'] + v4_steps['skipped_samples'] == 2

    source = json.loads((geo/'index.json').read_text())
    name = source['splits']['train'][0]
    conditions = []
    for frame in (3, 4, 5):
        path = tmp_path/f'condition{frame}.npz'
        export_condition(tmp_path/'source'/name/'smpl/smpl.json', path, frame, 10,
            window=3, smpl_model=tmp_path/'SMPL_NEUTRAL.pkl', surface_points=6,
            surface_velocity=True, physics_training_cache=combined)
        conditions.append(str(path))
    output = tmp_path/'sample.npz'
    shared = ['--context-smpl', str(tmp_path/'source'/name/'smpl/smpl.json')] if context_frames else []
    sample(['--checkpoint', str(run/'last.pt'), '--conditions', *conditions,
            '--output', str(output), '--device', 'cpu', '--steps', '2', '--samples', '2', *shared])
    with np.load(output) as result:
        assert result['points'].shape[:2] == (2, 3)
        np.testing.assert_array_equal(result['mask'].sum(-1), result['counts'])
        assert np.isfinite(result['points']).all()


@pytest.mark.parametrize('device', ['cpu'] + (['cuda'] if torch.cuda.is_available() else []))
def test_thirty_frame_context_reaches_six_outputs_without_thirty_noisy_clouds(device):
    config = replace(tiny_config(), clip_frames=6, context_frames=30)
    # cuDNN GRU backward requires training mode; inference itself is no-grad.
    model = TemporalGeneratorV5(config).to(device).train()
    context = torch.randn(2, 30, 173, device=device, requires_grad=True)
    centers = torch.randn(2, 30, 3, device=device)
    windows = torch.arange(11, 14, device=device)[None] + torch.arange(6, device=device)[:, None]
    features = context[:, windows]
    kw = dict(center=centers[:, 12:18], context_features=context, context_center=centers,
        joint_features=torch.randn(2, 6, 3, 24, 17, device=device),
        surface_features=torch.randn(2, 6, 4, 22, device=device),
        physics_region_features=torch.randn(2, 6, 4, 13, device=device),
        physics_global_features=torch.randn(2, 6, 8, device=device))
    x = torch.randn(2, 6, 4, 3, device=device)
    counts = torch.full((2, 6), 4, dtype=torch.long, device=device)
    mask = torch.ones(2, 6, 4, dtype=torch.bool, device=device)
    v = model.predict_v(x, torch.tensor([1, 6], device=device), features, counts, mask, **kw)
    gradient = torch.autograd.grad(v[0, 0].square().sum(), context)[0]
    assert gradient[0, 0].abs().sum() > 0 and gradient[0, -1].abs().sum() > 0
    assert gradient[1].abs().sum() == 0
    assert v.shape == (2, 6, 4, 3)
    model.eval()
    result = model.sample(features, steps=2, presence=torch.ones_like(counts, dtype=torch.bool), **kw)
    assert result['points'].shape[:2] == (2, 6)
    assert torch.equal(result['mask'].sum(-1), result['counts'])
    with pytest.raises(ValueError, match='context_features'):
        model.count_logits(features, **{k: v for k, v in kw.items() if k != 'context_features'})
    with pytest.raises(ValueError, match='align'):
        model.count_logits(features, **dict(kw, context_center=centers+1))


def test_shared_context_uses_existing_cache_and_does_not_cross_identity_breaks(tmp_path):
    from radar_diffusion.data import valid_centers
    root = tmp_path/'context_cache'
    root.mkdir()
    n = 64
    rows = np.arange(n)
    times = rows.astype(float)*.1
    centers = valid_centers(np.ones(n, bool), np.zeros(n), rows, times, np.ones(n, bool), window=15)
    arrays = dict(centers=centers, offsets=np.arange(n+1)*2,
        attributes=np.ones((n*2, 4), np.float32), translations=np.stack((rows*.01, rows*0, rows*0), 1).astype(np.float32),
        features=np.repeat(rows[:, None], 2, 1).astype(np.float32), timestamps=times, frame_indices=rows)
    np.savez(root/'a.npz', **arrays)
    index = dict(window=15, normalization=dict(feature_mean=[0, 0], feature_scale=[1, 1], xyz_scale=1),
                 splits=dict(train=['a']), sequences=dict(a=dict(samples=len(centers), file='a.npz')))
    (root/'index.json').write_text(json.dumps(index), encoding='utf-8')
    ds = RadarClipDataset(root, frames=6, context_frames=30, policy=TierPolicy((2, 4, 8)))
    item = ds[0]
    assert item['features'].shape == (6, 15, 2)
    assert item['context_features'].shape == (30, 2)
    assert item['frame_index'].tolist() == list(range(12, 18))
    assert item['context_frame_index'].tolist() == list(range(30))
    torch.testing.assert_close(item['context_center'][12:18], item['center'])
    for i in range(6):
        torch.testing.assert_close(item['context_features'][5+i:20+i], item['features'][i])
    batch = collate_clips([item, ds[1]])
    assert batch['points'].shape[:2] == (2, 6) and batch['context_features'].shape == (2, 30, 2)
    # Older caches need no identity array: overlapping accepted windows certify it.
    arrays['centers'] = valid_centers(np.ones(n, bool), (rows >= 25).astype(int), rows,
                                      times, np.ones(n, bool), window=15)
    np.savez(root/'a.npz', **arrays)
    index['sequences']['a']['samples'] = len(arrays['centers'])
    (root/'index.json').write_text(json.dumps(index), encoding='utf-8')
    broken = RadarClipDataset(root, frames=6, context_frames=30, stride=6)
    assert len(broken) > 0
    for clip in broken:
        assert int(clip['context_frame_index'][0]) >= 25


def test_original_v5_checkpoint_structure_still_loads_without_context_field():
    config = tiny_config()
    original = TemporalGeneratorV5(config)
    values = asdict(config)
    del values['context_frames']
    restored = create_model(values)
    restored.load_state_dict(original.state_dict(), strict=True)
    assert restored.config.context_frames == 0
    assert not any('context_' in key for key in original.state_dict())
    with pytest.raises(ValueError, match='cover the union'):
        replace(config, context_frames=4)


def test_v5_warm_start_lowers_lr_with_fresh_optimizer_and_inherited_architecture(fixture, tmp_path):
    from radar_diffusion.physics_condition import prepare_training_cache
    from radar_diffusion.train import load_checkpoint_file
    from radar_diffusion.train_v5 import main as train
    geo, physical, combined = fixture
    prepare_training_cache(geo, physical, combined)
    run = tmp_path/'v5'
    common = ['--cache', str(combined), '--device', 'cpu', '--context-frames', '6',
        '--batch-size', '2', '--eval-every', '1', '--save-every', '1', '--validation-clips', '1',
        '--generation-clips', '1', '--generation-steps', '2', '--generation-repeats', '1']
    architecture = ['--clip-frames', '3', '--count-levels', '2', '4', '8', '--width', '16',
        '--heads', '4', '--blocks', '1', '--inducing', '3', '--diffusion-steps', '8']
    train([*common, *architecture, '--output', str(run), '--steps', '1'])
    source = load_checkpoint_file(run/'best_generated.pt')

    warm = tmp_path/'v5_lr5e5'
    # No architecture flags: the source supplies them, so only the LR differs.
    train([*common, '--output', str(warm), '--steps', '1', '--lr', '5e-5',
        '--init-v5', str(run/'best_generated.pt')])
    cp = load_checkpoint_file(warm/'last.pt')
    assert cp['step'] == 1 and cp['identity']['lr'] == 5e-5
    assert cp['model_config']['clip_frames'] == 3 and cp['model_config']['context_frames'] == 6
    assert cp['initialization'] == dict(kind='v5_warm_start', weights='ema',
        source=str(run/'best_generated.pt'), source_step=1, source_lr=2e-4,
        source_cache_fingerprint=source['identity']['cache_fingerprint'])
    assert cp['optimizer_state_dict']['state']
    assert all(int(state['step']) == 1 for state in cp['optimizer_state_dict']['state'].values())

    online = tmp_path/'v5_online'
    train([*common, '--output', str(online), '--steps', '1', '--lr', '5e-5',
        '--init-v5', str(run/'best_generated.pt'), '--init-v5-weights', 'online'])
    other = load_checkpoint_file(online/'last.pt')
    assert other['initialization']['weights'] == 'online'
    assert any(not torch.equal(cp['model_state_dict'][name], other['model_state_dict'][name])
               for name in cp['model_state_dict'])

    with pytest.raises(ValueError, match='mutually exclusive'):
        train([*common, '--output', str(tmp_path/'bad'), '--steps', '1',
            '--resume', str(run/'last.pt'), '--init-v5', str(run/'last.pt')])
    with pytest.raises(ValueError, match='empty output root'):
        train([*common, '--output', str(run), '--steps', '1', '--init-v5', str(run/'last.pt')])
