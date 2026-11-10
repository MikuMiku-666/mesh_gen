import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pytest
import torch
from radar_diffusion.data import RadarFrameDataset, collate_frames
from radar_diffusion.prepare import prepare_cache
from radar_diffusion.prepare_v2 import augment_cache
from radar_diffusion.physics_condition import prepare_training_cache, digest
from radar_diffusion.physics_visibility import VISIBILITY_VERSION, REGION_FEATURE_NAMES, GLOBAL_FEATURE_NAMES
from radar_diffusion.sampling_grid import grid_profile
from radar_diffusion.train import main as train_main, load_model_checkpoint, model_geometry_kwargs
from test_data import build_fake_dataset
from test_geometry import _synthetic_smpl_asset


@pytest.fixture
def fixture(tmp_path, request):
    surface_points = getattr(request, 'param', 6)
    root,base,split = build_fake_dataset(tmp_path)
    # Keep held-out counts inside train support for the short pipeline test.
    val_name = json.loads(split.read_text())['splits']['val'][0]
    (root/val_name/'pointcloud/pcdata_aligned.csv').write_text(
        ''.join(f'{i*.1},1,1,0,0,1,1,.5,.5,\n' for i in range(9)))
    prepare_cache(root,split,base)
    asset = tmp_path/'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset, columns=max(8, surface_points // 6))
    geo = tmp_path/'geometry'
    gi = augment_cache(base, root, asset, geo, surface_points=surface_points, surface_velocity=True)
    physical = tmp_path/'visibility'
    if surface_points == 96:
        from tools.prepare_physics_cache import main as prepare_visibility
        from tools.validate_physics_cache import validate
        prepare_visibility(['--base-cache', str(base), '--root', str(root), '--smpl-model', str(asset),
                            '--geometry-cache', str(geo), '--output', str(physical),
                            '--surface-points', '96', '--supersample', '2'])
        validate(physical, complete=True, verify_source=True)
        return geo, physical, tmp_path/'combined'
    physical.mkdir()
    pi=dict(version=VISIBILITY_VERSION, partial=False, geometry_index_sha256=digest(geo/'index.json'),
        base_index_sha256=gi['base_index_sha256'], splits=gi['splits'],
        base_radar_position_m=gi['radar_position_m'],radar_position_m=[0.,0.,2.404],
        preparation_signature='test-visibility',
        grid=asdict(grid_profile('training-audit')),
        sampling=dict(supersample=2,occlusion_tolerance_m=.001),
        regions=dict(file='regions.npz',surface_points=6,region_feature_names=list(REGION_FEATURE_NAMES),
                     global_feature_names=list(GLOBAL_FEATURE_NAMES)),sequences={})
    anchors=np.array(gi['geometry']['surface_sampling']['face_indices'])
    F=int(anchors.max())+1
    partition=np.zeros(F,np.int32);partition[anchors]=np.arange(6)
    np.savez(physical/'regions.npz',region_face_indices=anchors.astype(np.int64),
             face_region=partition,region_face_counts=np.bincount(partition,minlength=6).astype(np.int64),
             region_neutral_face_area_m2=np.ones(6,np.float64),
             signature=np.asarray(pi['preparation_signature']),asset_sha256=np.asarray(gi['geometry']['asset_sha256']))
    for name,item in gi['sequences'].items():
        with np.load(geo/item['file']) as z:
            rows={k:z[k] for k in ('frame_indices','timestamps','centers','label_valid')}
        T=len(rows['timestamps'])
        region=np.broadcast_to(np.arange(T,dtype=np.float32)[:,None,None],(T,6,13)).copy()
        global_=np.broadcast_to(np.arange(T,dtype=np.float32)[:,None],(T,8)).copy()
        if name not in gi['splits']['train']:
            region += 100;global_ += 100
        np.savez(physical/(name+'.npz'),**rows,region_features=region,global_features=global_,
                 visibility_valid=np.ones(T,bool),signature=np.asarray(pi['preparation_signature']))
        pi['sequences'][name]={'file':name+'.npz'}
    (physical/'index.json').write_text(json.dumps(pi))
    return geo, physical, tmp_path/'combined'


def test_physics_cache_train_only_normalization_and_alignment(fixture):
    geo,physical,combined=fixture
    idx=prepare_training_cache(geo,physical,combined)
    ds=RadarFrameDataset(combined,'train')
    batch=collate_frames([ds[0],ds[1]])
    assert batch['physics_region_features'].shape==(2,6,13)
    assert batch['physics_global_features'].shape==(2,8)
    assert max(idx['physics']['normalization']['region_mean']) < 10
    val=RadarFrameDataset(combined,'val')[0]
    assert val['physics_region_features'].mean() > 10
    assert prepare_training_cache(geo,physical,combined)==idx
    name=idx['splits']['train'][0]
    path=physical/(name+'.npz')
    with np.load(path) as z: rows={k:z[k] for k in z.files}
    rows['timestamps'][0] += .001
    np.savez(path,**rows)
    with pytest.raises(ValueError,match='alignment mismatch'):
        prepare_training_cache(geo,physical,combined.parent/'changed')
    with pytest.raises(ValueError,match='visibility file changed'):
        RadarFrameDataset(combined,'train')[0]


def test_partial_physics_cannot_enter_training(fixture):
    geo,physical,combined=fixture
    p=physical/'index.json'; idx=json.loads(p.read_text());idx['partial']=True;p.write_text(json.dumps(idx))
    with pytest.raises(ValueError,match='complete'):
        prepare_training_cache(geo,physical,combined)


def test_physics_region_dtype_and_identity_are_strict(fixture):
    geo,physical,combined=fixture
    path=physical/'regions.npz'
    with np.load(path) as z: arrays={k:z[k] for k in z.files}
    arrays['region_face_indices']=arrays['region_face_indices'].astype(np.float32)
    np.savez(path,**arrays)
    with pytest.raises(ValueError,match='dtype/shape'):
        prepare_training_cache(geo,physical,combined)


@pytest.mark.parametrize(
    'fixture,noise_schedule', [(6, 'linear'), (96, 'linear'), (6, 'cosine')],
    indirect=['fixture'], ids=['small', 'surface96', 'cosine'],
)
def test_v4_training_checkpoint_resume_and_evaluate(fixture, noise_schedule, tmp_path):
    geo,physical,combined=fixture
    index = prepare_training_cache(geo, physical, combined)
    surface_points = index['geometry']['surface_points']
    run=tmp_path/'run'
    common=['--cache',str(combined),'--output',str(run),'--device','cpu','--batch-size','2',
            '--no-progress','--generation-eval-every','0','--eval-every','0','--save-every','1']
    with pytest.raises(ValueError, match='Expected 48 surface anchors'):
        train_main([*common, '--expected-surface-points', '48'])
    common += ['--expected-surface-points', str(surface_points)]
    schedule_args = ['--noise-schedule', 'cosine'] if noise_schedule == 'cosine' else []
    train_main([*common,'--architecture','v4','--steps','1','--width','16','--heads','4',
                '--blocks','1','--inducing','3','--diffusion-steps','8', *schedule_args])
    model,cp,_=load_model_checkpoint(run/'last.pt',torch.device('cpu'))
    assert cp['physics']['version']==VISIBILITY_VERSION and cp['step']==1
    assert model.config.noise_schedule == noise_schedule
    if noise_schedule == 'cosine':
        assert cp['model_config']['noise_schedule'] == 'cosine'
        assert model.betas[-1].item() == pytest.approx(0.999)
        assert 0 < model.alpha_bars[-1] < 1e-4
        assert torch.all(model.alpha_bars[1:] < model.alpha_bars[:-1])
    else:
        assert 'noise_schedule' not in cp['model_config']
        torch.testing.assert_close(model.betas, torch.linspace(1e-4, 2e-2, 8), rtol=0, atol=0)
    batch=collate_frames([RadarFrameDataset(combined,'train')[0]])
    assert model.config.surface_points == surface_points
    assert batch['surface_features'].shape == (1, surface_points, 22)
    assert batch['physics_region_features'].shape == (1, surface_points, 13)
    assert torch.isfinite(model.count_logits(batch['features'],**model_geometry_kwargs(batch))).all()
    resume = [*common, '--steps', '2', '--resume', str(run/'last.pt')]
    conflicting_schedule = 'linear' if noise_schedule == 'cosine' else 'cosine'
    with pytest.raises(ValueError, match='--noise-schedule conflicts'):
        train_main([*resume, '--noise-schedule', conflicting_schedule])
    train_main(resume)
    resumed,cp,_=load_model_checkpoint(run/'last.pt',torch.device('cpu'))
    assert cp['step']==2
    assert resumed.config.noise_schedule == noise_schedule
    torch.testing.assert_close(resumed.alpha_bars, model.alpha_bars, rtol=0, atol=0)
    from radar_diffusion.evaluate import main as evaluate_main
    output=tmp_path/'evaluation.json'
    evaluate_main(['--cache',str(combined),'--checkpoint',str(run/'last.pt'),
        '--output',str(output),'--device','cpu','--max-examples','1','--batch-size','1',
        '--sample-steps','2'])
    assert output.exists()
    # A new SMPL condition recomputes physical evidence without reading any
    # target radar array, then uses the checkpoint's train-only normalization.
    from radar_diffusion.prepare import export_condition
    from radar_diffusion.sample import main as sample_main
    source=json.loads((geo/'index.json').read_text())
    name=source['splits']['train'][0]
    condition=tmp_path/'new_condition.npz'
    export_condition(tmp_path/'source'/name/'smpl/smpl.json', condition, 4, 10,
        window=3,smpl_model=tmp_path/'SMPL_NEUTRAL.pkl',surface_points=surface_points,
        surface_velocity=True,physics_training_cache=combined)
    sample_main(['--checkpoint',str(run/'last.pt'),'--condition',str(condition),
        '--output',str(tmp_path/'sample.npz'),'--device','cpu','--steps','2','--count','2'])
