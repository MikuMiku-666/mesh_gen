"""Server-side regressions for pseudo-target distributions and cached draws."""
from dataclasses import asdict
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from radar_diffusion.velocity import VelocityBranch, VelocityConfig, file_digest
from radar_diffusion.velocity_generated import (MixedVelocityDataset, collate_mixed_velocity,
    mixed_frame_loss, neighborhood_velocity_loss)
from radar_diffusion.train_velocity_mixed import run_mixed_epoch


def targets(branch, points, mask, gt, gt_mask, v, **kwargs):
    # Unit normal centered at zero for each query point.
    shape = (*points.shape[:2], 1)
    parameters = dict(logits=torch.zeros(shape, requires_grad=True),
                      means=torch.zeros(shape, requires_grad=True), scales=torch.ones(shape))
    result = neighborhood_velocity_loss(branch, parameters, points, mask, gt, gt_mask, v,
        xyz_scale=kwargs.pop('xyz_scale', 1.), k=kwargs.pop('k', 4),
        radius_m=kwargs.pop('radius_m', .2), sigma_m=.1, **kwargs)
    return parameters, result


def test_knn_preserves_both_signs_instead_of_averaging_velocity():
    branch = VelocityBranch(VelocityConfig(12, 1., heads=3, components=1))
    points = torch.zeros(1, 1, 3)
    gt = torch.tensor([[[-.01, 0, 0], [.01, 0, 0]]])
    _, result = targets(branch, points, torch.ones(1, 1, dtype=torch.bool), gt,
        torch.ones(1, 2, dtype=torch.bool), torch.tensor([[-1., 1.]]))
    # E[-log N(+/-1;0,1)] = -log N(0;0,1) + 1/2.
    zero_nll = .5 * np.log(2 * np.pi)
    assert result['loss_sums'][0].item() == pytest.approx(zero_nll + .5)
    assert result['expected_absolute_error_sum'] == pytest.approx(1.)
    result['loss_sums'].sum().backward()


def test_radius_world_scale_and_padded_gt_are_respected():
    branch = VelocityBranch(VelocityConfig(12, 2., heads=3, components=1))
    points = torch.tensor([[[.075, 0, 0], [1., 0, 0]]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    gt = torch.zeros(1, 2, 3)
    _, result = targets(branch, points, mask, gt, torch.tensor([[True, False]]),
        torch.tensor([[1., 999.]]), xyz_scale=2., radius_m=.16)
    assert result['counts'].tolist() == [1]
    assert result['neighbor_links'] == 1
    assert result['generated_points'] == 2  # Unsupported generated point was not removed.
    assert result['expected_absolute_error_sum'] == pytest.approx(1.)
    _, empty = targets(branch, points, mask, gt, torch.zeros(1, 2, dtype=torch.bool),
                       torch.zeros(1, 2))
    assert empty['counts'].sum() == 0
    assert empty['loss_sums'].sum() == 0


def test_distance_weights_k1_and_chunking():
    branch = VelocityBranch(VelocityConfig(12, 1., heads=3, components=1))
    points = torch.zeros(1, 3, 3)
    gt = torch.tensor([[[0., 0, 0], [.1, 0, 0]]])
    v = torch.tensor([[1., 3.]])
    mask, gt_mask = torch.ones(1, 3, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool)
    _, one = targets(branch, points, mask, gt, gt_mask, v, k=1)
    _, many = targets(branch, points, mask, gt, gt_mask, v, k=2, chunk_size=1)
    _, whole = targets(branch, points, mask, gt, gt_mask, v, k=2, chunk_size=128)
    assert one['expected_absolute_error_sum'] == pytest.approx(3.)
    expected = 3 * (1 + 3 * np.exp(-.5)) / (1 + np.exp(-.5))
    assert many['expected_absolute_error_sum'] == pytest.approx(expected)
    torch.testing.assert_close(many['loss_sums'], whole['loss_sums'])


def test_source_balance_and_unsupported_frame_fallback():
    gt_nll = torch.tensor([[2., 2., 2.], [4., 0, 0]], requires_grad=True)
    mask = torch.tensor([[True, True, True], [True, False, False]])
    generated = dict(loss_sums=torch.tensor([10., 0.], requires_grad=True), counts=torch.tensor([1., 0.]))
    loss, frame, active = mixed_frame_loss(gt_nll, mask, generated, .5)
    assert frame.tolist() == [6., 4.]
    assert loss.item() == 5.
    assert active.all()
    loss.backward()


def build_pool(tmp_path):
    root = tmp_path / 'reference'
    root.mkdir()
    (root / 'index.json').write_text('{}')
    pool = tmp_path / 'pool'
    pool.mkdir()
    archive = pool / 'a.npz'
    np.savez(archive, points=np.array([[.01, 0, 0], [.02, 0, 0]], np.float32),
             offsets=np.array([0, 1, 2]), frame_ids=np.array([7]))
    index = dict(format='velocity_generated_pool_v1', complete=True,
        identity=dict(cache_index_sha256=file_digest(root / 'index.json'), draws=2),
        shards={'train/a': dict(split='train', sequence='a', indices=[0], frame_ids=[7],
                               file='a.npz', sha256=file_digest(archive))})
    (pool / 'index.json').write_text(json.dumps(index))

    class Reference:
        names = ['a']

        def __init__(self):
            self.root = root

        def __len__(self):
            return 1

        def __getitem__(self, index):
            return dict(sequence='a', frame_index=7, features=torch.zeros(1, 173),
                center=torch.zeros(3), points=torch.zeros(1, 3), counts=torch.tensor(1),
                velocity=torch.ones(1), surface_features=torch.zeros(1, 22))
    return Reference(), pool


def test_draw_rotation_fixed_validation_and_pool_corruption(tmp_path):
    reference, pool = build_pool(tmp_path)
    train = MixedVelocityDataset(reference, pool, 'train')
    first = train[0]['generated_points'].clone()
    train.epoch = 1
    assert not torch.equal(first, train[0]['generated_points'])
    train.epoch = 2
    torch.testing.assert_close(first, train[0]['generated_points'])
    fixed = MixedVelocityDataset(reference, pool, 'train', all_draws=True)
    assert len(fixed) == 2
    assert fixed.preload() > 0
    fixed.epoch = 99
    assert fixed[0]['generated_points'][0, 0] == pytest.approx(.01)
    batch = collate_mixed_velocity([fixed[0], fixed[1]])
    assert batch['generated_mask'].sum() == 2
    (pool / 'a.npz').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='shard changed'):
        MixedVelocityDataset(reference, pool, 'train')[0]


def test_mixed_epoch_trains_branch_and_keeps_conditioner_frozen(tmp_path):
    reference, pool = build_pool(tmp_path)
    dataset = MixedVelocityDataset(reference, pool, 'train')
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_mixed_velocity)

    class Base(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(12))

        def _prepare_condition(self, features, **kwargs):
            return SimpleNamespace(global_feature=self.weight[None],
                                   geometry_tokens=self.weight[None, None])

    base = Base().requires_grad_(False)
    branch = VelocityBranch(VelocityConfig(12, 1., heads=3, components=1))
    before = {k: v.clone() for k, v in branch.state_dict().items()}
    args = SimpleNamespace(no_progress=True, knn_k=4, knn_radius_m=.2, knn_sigma_m=.1, gt_weight=.5)
    report = run_mixed_epoch(base, branch, loader, torch.device('cpu'), args,
                             torch.optim.AdamW(branch.parameters(), lr=.001))
    assert report['generated_supervision_coverage'] == 1
    assert report['mixed_frame_nll'] is not None
    assert base.weight.grad is None
    assert any(not torch.equal(before[k], v) for k, v in branch.state_dict().items())


def test_pool_prepare_resume_train_and_export_compatibility(tmp_path):
    from dataclasses import asdict
    from radar_diffusion.data import RadarFrameDataset
    from radar_diffusion.model_v3 import ModelConfigV3, SingleFrameGeneratorV3
    from radar_diffusion.prepare import prepare_cache
    from radar_diffusion.prepare_v2 import augment_cache
    from radar_diffusion.sampling_grid import grid_profile
    from radar_diffusion.train_velocity_mixed import main as train_main
    from radar_diffusion.velocity import load_velocity_branch
    from tools.prepare_velocity_generated import main as prepare_main
    from test_data import build_fake_dataset
    from test_geometry import _synthetic_smpl_asset

    root, source, split = build_fake_dataset(tmp_path)
    prepare_cache(root, split, source)
    asset = tmp_path / 'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset)
    cache = tmp_path / 'geometry'
    index = augment_cache(source, root, asset, cache, surface_points=6, surface_velocity=True)
    config = ModelConfigV3(window=3, width=12, heads=3, blocks=1, inducing=2,
        surface_points=6, max_points=2, diffusion_steps=4, xyz_scale=index['normalization']['xyz_scale'])
    base = SingleFrameGeneratorV3(config)
    # Ensure generated examples are nonempty, retaining actual diffusion sampling.
    with torch.no_grad():
        base.count_head[-1].weight.zero_()
        base.count_head[-1].bias.fill_(-100.)
        base.count_head[-1].bias[2] = 100.
    xyz = tmp_path / 'xyz.pt'
    torch.save(dict(model_config=asdict(config), model_state_dict=base.state_dict(),
        normalization=index['normalization'], geometry=index['geometry'],
        feature_version=index['feature_version'], radar_position_m=index['radar_position_m']), xyz)
    bank = tmp_path / 'bank.npz'
    metadata = dict(version='grid_occupancy_motifs_v1', fit_split='train',
        grid=asdict(grid_profile('training-audit', (0., 0., 2.404))),
        accepted_frames=[dict(sequence=index['splits']['train'][0], frame=1)])
    np.savez(bank, offsets=np.zeros((1, 1, 3), np.int16), lengths=np.ones(1, np.int16),
             ranges=np.ones(1), metadata=np.asarray(json.dumps(metadata)))
    pool = tmp_path / 'generated'
    prep_args = ['--cache', str(cache), '--xyz-checkpoint', str(xyz), '--output', str(pool),
        '--occupancy-bank', str(bank), '--max-train-conditions', '2', '--max-val-conditions', '2',
        '--draws', '2', '--steps', '2', '--batch-size', '2', '--device', 'cpu']
    prepare_main(prep_args)
    digest = file_digest(pool / 'index.json')
    prepare_main([*prep_args, '--resume'])
    assert file_digest(pool / 'index.json') == digest
    with pytest.raises(ValueError, match='Existing pool'):
        prepare_main([*prep_args, '--resume', '--steps', '3'])
    output = tmp_path / 'mixed'
    args = ['--cache', str(cache), '--xyz-checkpoint', str(xyz), '--generated-cache', str(pool),
        '--output', str(output), '--device', 'cpu', '--batch-size', '2', '--preload-data',
        '--no-progress', '--knn-radius-m', '1000000', '--knn-sigma-m', '1000000', '--min-generated-coverage', '0']
    train_main([*args, '--epochs', '1'])
    train_main([*args, '--epochs', '2'])
    assert len((output / 'metrics.jsonl').read_text().splitlines()) == 2
    _, payload = load_velocity_branch(output / 'best.pt', xyz, torch.device('cpu'))
    assert payload['format'] == 'conditional_velocity_v1'
    assert payload['partial']  # A bounded pool is not a full training run.
    assert payload['mixed_validation']['generated_supervision_coverage'] > 0
    report = tmp_path / 'evaluation.json'
    eval_args = [value for value in args]  # Evaluation has a distinct output path.
    eval_args[eval_args.index('--output') + 1] = str(report)
    train_main([*eval_args, '--evaluate-only', '--init-checkpoint', str(output / 'best.pt')])
    assert json.loads(report.read_text())['mixed_validation']['frames'] == 4
    with pytest.raises(ValueError, match='identity differs'):
        train_main([*args, '--epochs', '3', '--knn-k', '1'])
