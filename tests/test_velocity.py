"""Measured-V pairing, conditional density and training/sampling regressions."""
from dataclasses import asdict
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radar_diffusion.data import RadarFrameDataset, collate_frames
from radar_diffusion.model_v3 import ModelConfigV3, SingleFrameGeneratorV3
from radar_diffusion.prepare import export_condition, prepare_cache
from radar_diffusion.prepare_v2 import augment_cache
from radar_diffusion.sample import main as sample_main
from radar_diffusion.evaluate_geometric_velocity import main as geometric_eval_main
from radar_diffusion.evaluate_xyzv import main as xyzv_eval_main
from tools.render_sequence_video import collect_clip as collect_prediction_clip, prediction_metrics
from tools import render_sampling_grid_video as grid_video
from types import SimpleNamespace
from radar_diffusion.train_velocity import main as train_main, resolve_training_resume, run_epoch
from radar_diffusion.velocity import VelocityBranch, VelocityConfig, load_velocity_branch
from test_data import build_fake_dataset
from test_geometry import _synthetic_smpl_asset


def conditions(batch=1, width=12):
    return SimpleNamespace(global_feature=torch.zeros(batch, width),
                           geometry_tokens=torch.zeros(batch, 3, width))


def test_existing_output_reuse_preserves_checkpoints_and_unknown_files(tmp_path):
    output = tmp_path/'velocity'
    assert resolve_training_resume(output, None) is None
    output.mkdir()
    assert resolve_training_resume(output, None) is None
    existing = output/'notes.txt'
    existing.write_text('keep this')
    with pytest.raises(FileExistsError, match='nonempty but has no last.pt'):
        resolve_training_resume(output, None)
    assert existing.read_text() == 'keep this'
    last = output/'last.pt'
    last.write_bytes(b'checkpoint')
    assert resolve_training_resume(output, None) == str(last)
    assert last.read_bytes() == b'checkpoint'
    with pytest.raises(FileExistsError, match='existing results'):
        resolve_training_resume(output, str(output/'best.pt'))
    assert resolve_training_resume(output, str(last)) == str(last)
    with pytest.raises(FileExistsError, match='not a directory'):
        resolve_training_resume(existing, None)


@pytest.mark.parametrize('direction,sign', [('away', 1), ('toward', -1)])
def test_prior_uses_world_los_units_and_missing_flag(direction, sign):
    branch = VelocityBranch(VelocityConfig(12, 2., positive_direction=direction,
                                           velocity_scale=2., csv_units_per_mps=100.))
    for parameter in branch.parameters():
        torch.nn.init.zeros_(parameter)
    surface = torch.zeros(1, 1, 22)
    surface[0, 0, 15] = 1.  # anchor minus radar in physical meters
    surface[0, 0, 18] = 2.  # anchor world velocity +2m/s in x
    points = torch.tensor([[[.02, 0., 0.], [0., .05, 0.], [2., 0., 0.]]])
    parameters = branch(points, conditions(), surface)
    expected = sign * torch.tensor([[200., 200./math.sqrt(1.01), 0.]])
    torch.testing.assert_close(branch.mean(parameters), expected)
    assert parameters['prior_valid'].tolist() == [[True, True, False]]
    # Unmatched points retain supervised learning, instead of inheriting V=0.
    branch.nll(parameters, torch.tensor([[0., 0., 50.]]))[:, 2].mean().backward()
    assert branch.output[-1].bias.grad.abs().sum() > 0


def test_mixture_nll_in_csv_units_matches_normal_density():
    branch = VelocityBranch(VelocityConfig(12, 1., components=1, velocity_scale=3.))
    parameters = dict(logits=torch.zeros(1, 2, 1), means=torch.tensor([[[1.], [-2.]]]),
                      scales=torch.tensor([[[.5], [2.]]]))
    labels = torch.tensor([[4., -9.]])
    expected = -torch.distributions.Normal(torch.tensor([[3., -6.]]),
                                           torch.tensor([[1.5, 6.]])).log_prob(labels)
    torch.testing.assert_close(branch.nll(parameters, labels), expected)


def test_point_permutation_sampling_padding_and_empty():
    torch.manual_seed(42)
    branch = VelocityBranch(VelocityConfig(12, 1.)).eval()
    surface = torch.randn(1, 4, 22)
    points = torch.randn(1, 4, 3)
    condition = conditions()
    parameters = branch(points, condition, surface)
    order = torch.tensor([3, 1, 0, 2])
    permuted = branch(points[:, order], condition, surface)
    for key in parameters:
        torch.testing.assert_close(permuted[key], parameters[key][:, order])
    mask = torch.tensor([[True, True, False, False]])
    first = branch.sample(parameters, mask, torch.Generator().manual_seed(3))
    second = branch.sample(parameters, mask, torch.Generator().manual_seed(3))
    torch.testing.assert_close(first, second)
    assert (first[~mask] == 0).all()
    assert not torch.equal(first[mask], branch.mean(parameters)[mask])
    empty = branch(points[:, :0], condition, surface)
    assert branch.sample(empty, mask[:, :0], torch.Generator()).shape == (1, 0)


def test_cached_velocity_rows_and_collate_masks(tmp_path):
    root, cache, split = build_fake_dataset(tmp_path)
    name = json.loads(split.read_text())['splits']['train'][0]
    path = root/name/'pointcloud/pcdata_aligned.csv'
    # Distinct signed labels paired with distinct XYZ, across every frame.
    path.write_text(''.join(f'{i*.1},1,2,0,0,1,1,-3,7,\n' for i in range(9)))
    prepare_cache(root, split, cache)
    dataset = RadarFrameDataset(cache, include_velocity=True)
    item = dataset[0]
    assert item['velocity'].tolist() == [-3., 7.]
    assert item['points'][0, 0] < item['points'][1, 0]
    assert 'velocity' not in RadarFrameDataset(cache)[0]
    empty = {**item, 'points': item['points'][:0], 'velocity': item['velocity'][:0],
             'counts': torch.tensor(0)}
    batch = collate_frames([item, empty])
    assert batch['velocity'].tolist() == [[-3., 7.], [0., 0.]]
    assert batch['mask'].tolist() == [[True, True], [False, False]]
    with pytest.raises(ValueError, match='Cannot mix velocity'):
        collate_frames([item, RadarFrameDataset(cache)[0]])


def test_frozen_base_training_and_unmatched_reporting():
    torch.manual_seed(3)
    base = SingleFrameGeneratorV3(ModelConfigV3(window=3, width=12, heads=3, blocks=1,
        inducing=2, surface_points=2, max_points=3, diffusion_steps=4)).eval().requires_grad_(False)
    branch = VelocityBranch(VelocityConfig(12, 1., heads=3))
    batch = dict(features=torch.zeros(2, 3, 173), joint_features=torch.zeros(2, 3, 24, 17),
        surface_features=torch.zeros(2, 2, 22), points=torch.tensor([[[0., 0., 0.], [3., 0., 0.]],
        [[0., 0., 0.], [0., 0., 0.]]]), velocity=torch.tensor([[2., -1.], [0., 0.]]),
        mask=torch.tensor([[True, True], [False, False]]))
    batch['surface_features'][..., 15] = 1.
    before = {key: value.clone() for key, value in base.state_dict().items()}
    result = run_epoch(base, branch, [batch], torch.device('cpu'), torch.optim.AdamW(branch.parameters()))
    assert result['points'] == 2 and result['prior_points'] == 1 and result['empty_frames'] == 1
    assert result['conditional_mean_mae_unmatched'] is not None
    assert result['conditional_mean_mae_matched'] is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters())
    assert all(p.grad is None for p in base.parameters())
    for key, value in base.state_dict().items():
        torch.testing.assert_close(value, before[key])
    empty = {key: value[1:] for key, value in batch.items()}
    report = run_epoch(base, branch, [empty], torch.device('cpu'))
    assert report['points'] == 0 and report['nll_per_point'] is None


def test_train_resume_evaluate_and_xyzv_sample(tmp_path,monkeypatch):
    root, source, split = build_fake_dataset(tmp_path)
    prepare_cache(root, split, source)
    asset = tmp_path/'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset)
    cache = tmp_path/'geometry'
    index = augment_cache(source, root, asset, cache, surface_points=6, surface_velocity=True)
    config = ModelConfigV3(window=3, width=12, heads=3, blocks=1, inducing=2,
        surface_points=6, max_points=2, diffusion_steps=4, xyz_scale=index['normalization']['xyz_scale'])
    base = SingleFrameGeneratorV3(config)
    xyz = tmp_path/'xyz.pt'
    torch.save(dict(model_config=asdict(config), model_state_dict=base.state_dict(),
        normalization=index['normalization'], geometry=index['geometry'],
        feature_version=index['feature_version'], radar_position_m=index['radar_position_m']), xyz)
    original = xyz.read_bytes()
    run = tmp_path/'velocity'
    run.mkdir()  # An interrupted first epoch may leave an empty output directory.
    args = ['--cache', str(cache), '--xyz-checkpoint', str(xyz), '--velocity-positive', 'away',
            '--device', 'cpu', '--batch-size', '2', '--max-train-examples', '2', '--max-eval-examples', '2']
    train_main([*args, '--output', str(run), '--epochs', '1'])
    assert (run/'best.pt').is_file()
    train_main([*args, '--output', str(run), '--epochs', '2'])  # Auto-resume last.pt.
    assert len((run/'metrics.jsonl').read_text().splitlines()) == 2
    assert original == xyz.read_bytes()
    report = tmp_path/'val.json'
    train_main([*args, '--evaluate-only', '--resume', str(run/'best.pt'), '--output', str(report)])
    assert json.loads(report.read_text())['points'] > 0
    name = index['splits']['train'][0]
    condition = tmp_path/'condition.npz'
    export_condition(root/name/'smpl/smpl.json', condition, 4, 10, window=3,
                     smpl_model=asset, surface_points=6, surface_velocity=True)
    clip=collect_prediction_clip(SimpleNamespace(device='cpu',checkpoint=str(xyz),steps=2,
        cache=str(cache),split='train',sequence=name,start_frame=2,frames=2,smpl_model=str(asset),
        data_root=str(root),seed=42,velocity_checkpoint=str(run/'best.pt'),velocity_output='mean'))
    assert len(clip['generated_offsets'])==5
    assert prediction_metrics(clip)['points']==4
    assert json.loads(str(clip['metadata']))['velocity_output']=='mean'
    source_clip=tmp_path/'source_clip.npz';np.savez_compressed(source_clip,**clip)
    captured={}
    def fake_render(data,output,**kwargs):
        captured.update(data=data,kwargs=kwargs)
        return {}
    monkeypatch.setattr(grid_video,'render_video',fake_render)
    monkeypatch.setattr(grid_video,'resolve_ffmpeg',lambda value:'unused')
    projected_video=tmp_path/'grid.mp4'
    grid_video.main(['--input',str(source_clip),'--output',str(projected_video),
        '--grid-profile','debug-current','--cache',str(cache),'--xyz-checkpoint',str(xyz),
        '--velocity-checkpoint',str(run/'best.pt'),'--device','cpu'])
    output_data=captured['data'];counts=np.diff(output_data['generated_offsets'])
    np.testing.assert_array_equal(counts[::2],counts[1::2])
    assert captured['kwargs']['velocity_comparison_note'].startswith('GT | same raw')
    assert json.loads(projected_video.with_suffix('.json').read_text())['projection_summary']['count_preserved']
    common = ['--checkpoint', str(xyz), '--condition', str(condition), '--samples', '2',
              '--steps', '2', '--device', 'cpu', '--seed', '42']
    plain, enriched = tmp_path/'plain.npz', tmp_path/'xyzv.npz'
    sample_main([*common, '--count', '2', '--output', str(plain)])
    sample_main([*common, '--count', '2', '--velocity-checkpoint', str(run/'best.pt'), '--output', str(enriched)])
    with np.load(plain) as old, np.load(enriched) as new:
        np.testing.assert_array_equal(old['points'], new['points'])
        assert new['points_xyzv'].shape == (2, 2, 4)
        np.testing.assert_array_equal(new['points_xyzv'][..., 3], new['velocity'])
        assert np.isfinite(new['velocity']).all()
    geometric = tmp_path/'geometric.npz'
    sample_main([*common, '--count', '2', '--geometric-velocity', '--output', str(geometric)])
    with np.load(plain) as old, np.load(geometric) as new:
        np.testing.assert_array_equal(old['points'], new['points'])
        assert new['velocity_valid'].all()
        assert np.isfinite(new['points_xyzv']).all()
        assert (new['velocity_nearest_anchor'] >= 0).all()
    baseline_report = tmp_path/'geometric_val.json'
    geometric_eval_main(['--cache', str(cache), '--output', str(baseline_report),
                        '--velocity-positive', 'away', '--max-examples', '2', '--no-progress'])
    baseline = json.loads(baseline_report.read_text())
    assert baseline['frames'] == 2 and baseline['nll'] is None
    assert baseline['point_weighted']['unrestricted']['all']['coverage'] == 1.
    assert baseline['point_weighted']['radius_15cm']['gt_30cm']['mae'] is None
    autonomous = tmp_path/'autonomous.json'
    xyzv_eval_main(['--cache', str(cache), '--xyz-checkpoint', str(xyz),
        '--velocity-checkpoint', str(run/'best.pt'), '--output', str(autonomous),
        '--velocity-positive', 'away', '--device', 'cpu', '--max-examples', '1',
        '--samples-per-condition', '2', '--sample-steps', '2', '--no-progress'])
    transfer = json.loads(autonomous.read_text())
    assert len(transfer['rows']) == 8  # 2 repeats x 2 XYZ sources x 2 V methods
    assert set(transfer['xyzv']) == {'generated/geometric', 'generated/learned',
        'real_xyz_diagnostic/geometric', 'real_xyz_diagnostic/learned'}
    for repeat in (0, 1):
        rows = [r for r in transfer['rows'] if r['input_xyz'] == 'generated' and r['sample_id'] == repeat]
        assert rows[0]['generated_points'] == rows[1]['generated_points']
    assert 'protocol_fingerprint' in transfer
    empty = tmp_path/'empty.npz'
    sample_main([*common, '--count', '0', '--velocity-checkpoint', str(run/'best.pt'), '--output', str(empty)])
    with np.load(empty) as data:
        assert data['mask'].sum() == 0 and (data['velocity'] == 0).all()
    other = tmp_path/'other.pt'
    other.write_bytes(b'another XYZ model')
    with pytest.raises(ValueError, match='different XYZ checkpoint'):
        load_velocity_branch(run/'best.pt', other, torch.device('cpu'))
    branch, payload = load_velocity_branch(run/'best.pt', other, torch.device('cpu'),
                                           require_xyz_match=False)
    assert branch is not None and payload['format']=='conditional_velocity_v1'
