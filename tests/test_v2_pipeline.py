import json

import numpy as np
import torch
import pytest

from radar_diffusion.data import (RadarFrameDataset, collate_frames,
    world_to_relative, relative_to_world, standardize_geometry)
from radar_diffusion.prepare import prepare_cache, export_condition
from radar_diffusion.prepare_v2 import augment_cache
from radar_diffusion.train import main as train_main, load_model_checkpoint
from radar_diffusion.sample import main as sample_main
from radar_diffusion.evaluate import main as evaluate_main
from test_data import build_fake_dataset
from test_geometry import _synthetic_smpl_asset


def test_coordinate_roundtrip_preserves_absolute_position():
    world=np.array([[1.2,-.4,.9],[1.4,-.3,1.2]],dtype=np.float32)
    th=np.array([1.,-.5,.8],dtype=np.float32)
    shift=np.array([-2.,3.,.2],dtype=np.float32)
    relative=world_to_relative(world,th,.3)
    np.testing.assert_allclose(relative_to_world(relative,th,.3),world,atol=1e-7)
    np.testing.assert_allclose(world_to_relative(world+shift,th+shift,.3),relative,atol=1e-6)
    np.testing.assert_allclose(relative_to_world(relative,th+shift,.3),world+shift,atol=1e-6)


def test_surface_velocity_export_rejects_missing_model_or_history(tmp_path):
    root, _, split = build_fake_dataset(tmp_path)
    name = json.loads(split.read_text())['splits']['train'][0]
    smpl = root/name/'smpl/smpl.json'
    output = tmp_path/'condition.npz'
    with pytest.raises(ValueError, match='requires --smpl-model'):
        export_condition(smpl, output, 0, 10, window=1, surface_velocity=True)
    asset = tmp_path/'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset)
    with pytest.raises(ValueError, match='continuous previous frame'):
        export_condition(smpl, output, 0, 10, window=1, smpl_model=asset, surface_velocity=True)
    assert not output.exists()


@pytest.mark.parametrize('surface_velocity,architecture', [(False, 'v2'), (True, 'v2'), (True, 'v3')])
def test_geometry_cache_train_resume_sample_and_world_evaluation(tmp_path, surface_velocity, architecture):
    root,base,split=build_fake_dataset(tmp_path)
    if architecture == 'v3':
        # Keep this V3 fixture inside the train count support so every new
        # diagnostic can be verified. V2 cases retain overflow coverage.
        val_name=json.loads(split.read_text())['splits']['val'][0]
        radar=root/val_name/'pointcloud/pcdata_aligned.csv'
        radar.write_text(''.join(f'{i*.1},1,1,0,0,1,1,.5,.5,\n' for i in range(9)))
    prepare_cache(root,split,base)
    asset=tmp_path/'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset)
    cache=tmp_path/'geometry_cache'
    original_index=(base/'index.json').read_bytes()
    index=augment_cache(base,root,asset,cache,surface_points=6, surface_velocity=surface_velocity)
    assert original_index==(base/'index.json').read_bytes()
    assert index['normalization']==json.loads(original_index)['normalization']
    assert (cache/'sequences').exists() is False  # Radar arrays remain in v1.
    dataset=RadarFrameDataset(cache,'train')
    batch=collate_frames([dataset[0],dataset[1]])
    assert batch['joint_features'].shape==(2,3,24,17)
    assert batch['surface_features'].shape==(2,6,22 if surface_velocity else 18)
    # A completed output cannot silently switch feature protocols.
    with pytest.raises(ValueError, match='different geometry/source'):
        augment_cache(base,root,asset,cache,surface_points=6, surface_velocity=not surface_velocity)
    assert augment_cache(base,root,asset,cache,surface_points=6,
                         surface_velocity=surface_velocity)['feature_version'] == index['feature_version']
    run=tmp_path/'run'
    train_main(['--cache',str(cache),'--output',str(run),'--architecture',architecture,
        '--steps','2','--batch-size','2','--width','24','--blocks','1','--heads','4',
        '--inducing','4','--diffusion-steps','16','--device','cpu','--no-progress',
        '--eval-every','1' if architecture == 'v3' else '0',
        '--generation-eval-every','1','--generation-eval-steps','2',
        '--generation-eval-samples','2','--save-every','1','--ema-decay','.5'])
    assert (run/'best_generated.pt').is_file()
    if architecture == 'v3':
        validation = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()
                      if json.loads(line)['split'] == 'val'][-1]
        assert validation['occupancy_loss'] > 0
        assert validation['local_count_loss'] >= 0
        assert validation['density_loss'] >= 0
        assert (run/'best_loss.pt').exists()
    trained,checkpoint,_=load_model_checkpoint(run/'last.pt',torch.device('cpu'))
    assert checkpoint['step']==2 and checkpoint['ema_decay']==.5
    assert checkpoint['geometry']['asset_sha256']==index['geometry']['asset_sha256']
    assert trained.config.surface_dim == (22 if surface_velocity else 18)
    for k,v in trained.state_dict().items():
        torch.testing.assert_close(v,checkpoint['ema_state_dict'][k])
    train_main(['--cache',str(cache),'--output',str(run),'--resume',str(run/'last.pt'),
        '--steps','3','--batch-size','2','--device','cpu','--no-progress',
        '--eval-every','0','--generation-eval-every','0'])
    name=index['splits']['train'][0]
    condition=tmp_path/'condition.npz'
    export_condition(root/name/'smpl/smpl.json',condition,4,10,window=3,
                     smpl_model=asset,surface_points=6,surface_velocity=surface_velocity)
    with np.load(condition) as z:
        assert str(z['feature_version']) == index['feature_version']
        # Independent motion export and training cache encode the same condition.
        sample = next(dataset[j] for j in range(len(dataset)) if dataset[j]['frame_index']==4)
        np.testing.assert_allclose(standardize_geometry(z['raw_surface_features'], index['normalization']),
                                   sample['surface_features'].numpy(), atol=1e-5)
    if surface_velocity:
        legacy_condition = tmp_path/'legacy_condition.npz'
        export_condition(root/name/'smpl/smpl.json',legacy_condition,4,10,window=3,
                         smpl_model=asset,surface_points=6)
        with pytest.raises(ValueError, match='feature_version'):
            sample_main(['--checkpoint',str(run/'last.pt'),'--condition',str(legacy_condition),
                '--output',str(tmp_path/'bad.npz'),'--steps','2','--device','cpu'])
    generated=tmp_path/'generated.npz'
    sample_main(['--checkpoint',str(run/'last.pt'),'--condition',str(condition),
        '--output',str(generated),'--count','2','--steps','2','--device','cpu'])
    with np.load(generated,allow_pickle=False) as z:
        assert z['counts'].tolist()==[2] and z['mask'].sum()==2
        assert np.isfinite(z['points']).all()
        metadata=json.loads(str(z['metadata']))
        assert metadata['smpl_reference_unchanged'] is True
        if architecture == 'v3':
            assert z['occupancy_probability'].shape == (1, 7)
            assert z['expected_local_count'].shape == (1, 7)
    report=tmp_path/'eval.json'
    evaluate_main(['--cache',str(cache),'--checkpoint',str(run/'last.pt'),
        '--split','val','--max-examples','2','--sample-steps','2',
        '--samples-per-condition','2','--device','cpu','--output',str(report)])
    result=json.loads(report.read_text())
    assert result['model_prediction_type']=='v' and result['noiseLoss'] is None
    assert result['generated_count_examples']==4
    assert result['spatial_metrics']['coordinate_space'].startswith('world meters')
    if architecture == 'v3':
        diagnostics = result['local_density_diagnostics']
        assert diagnostics['occupancy_loss'] > 0
        assert diagnostics['local_count_loss'] >= 0
        assert diagnostics['density_loss'] >= 0
        local_generation = result['local_density_generation']
        assert local_generation['samples'] == 4
        assert 0 <= local_generation['means']['occupancy_f1'] <= 1
        assert 'effective_abs_vr_ge_0.1' in local_generation['motion_strata']
        expected = (result['countNLL_in_support'] + result['diffusionLoss']
                    + trained.config.centroid_weight * result['centroidLoss']
                    + trained.config.occupancy_weight * diagnostics['occupancy_loss']
                    + trained.config.local_count_weight * diagnostics['local_count_loss']
                    + trained.config.density_weight * diagnostics['density_loss'])
        assert result['loss_in_support'] == pytest.approx(expected)
