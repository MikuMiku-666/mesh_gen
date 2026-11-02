import json

import numpy as np
import torch

from radar_diffusion.data import (RadarFrameDataset, collate_frames,
    world_to_relative, relative_to_world)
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


def test_geometry_cache_train_resume_sample_and_world_evaluation(tmp_path):
    root,base,split=build_fake_dataset(tmp_path)
    prepare_cache(root,split,base)
    asset=tmp_path/'SMPL_NEUTRAL.pkl'
    _synthetic_smpl_asset(asset)
    cache=tmp_path/'geometry_cache'
    original_index=(base/'index.json').read_bytes()
    index=augment_cache(base,root,asset,cache,surface_points=6)
    assert original_index==(base/'index.json').read_bytes()
    assert index['normalization']==json.loads(original_index)['normalization']
    assert (cache/'sequences').exists() is False  # Radar arrays remain in v1.
    dataset=RadarFrameDataset(cache,'train')
    batch=collate_frames([dataset[0],dataset[1]])
    assert batch['joint_features'].shape==(2,3,24,17)
    assert batch['surface_features'].shape==(2,6,18)
    run=tmp_path/'run'
    train_main(['--cache',str(cache),'--output',str(run),'--architecture','v2',
        '--steps','2','--batch-size','2','--width','24','--blocks','1','--heads','4',
        '--inducing','4','--diffusion-steps','16','--device','cpu','--no-progress',
        '--eval-every','0','--generation-eval-every','1','--generation-eval-steps','2',
        '--generation-eval-samples','2','--save-every','1','--ema-decay','.5'])
    assert (run/'best_generated.pt').is_file()
    trained,checkpoint,_=load_model_checkpoint(run/'last.pt',torch.device('cpu'))
    assert checkpoint['step']==2 and checkpoint['ema_decay']==.5
    assert checkpoint['geometry']['asset_sha256']==index['geometry']['asset_sha256']
    for k,v in trained.state_dict().items():
        torch.testing.assert_close(v,checkpoint['ema_state_dict'][k])
    train_main(['--cache',str(cache),'--output',str(run),'--resume',str(run/'last.pt'),
        '--steps','3','--batch-size','2','--device','cpu','--no-progress',
        '--eval-every','0','--generation-eval-every','0'])
    name=index['splits']['train'][0]
    condition=tmp_path/'condition.npz'
    export_condition(root/name/'smpl/smpl.json',condition,4,10,window=3,
                     smpl_model=asset,surface_points=6)
    generated=tmp_path/'generated.npz'
    sample_main(['--checkpoint',str(run/'last.pt'),'--condition',str(condition),
        '--output',str(generated),'--count','2','--steps','2','--device','cpu'])
    with np.load(generated,allow_pickle=False) as z:
        assert z['counts'].tolist()==[2] and z['mask'].sum()==2
        assert np.isfinite(z['points']).all()
        metadata=json.loads(str(z['metadata']))
        assert metadata['smpl_reference_unchanged'] is True
    report=tmp_path/'eval.json'
    evaluate_main(['--cache',str(cache),'--checkpoint',str(run/'last.pt'),
        '--split','val','--max-examples','2','--sample-steps','2',
        '--samples-per-condition','2','--device','cpu','--output',str(report)])
    result=json.loads(report.read_text())
    assert result['model_prediction_type']=='v' and result['noiseLoss'] is None
    assert result['generated_count_examples']==4
    assert result['spatial_metrics']['coordinate_space'].startswith('world meters')
