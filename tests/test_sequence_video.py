import json
from dataclasses import asdict
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from radar_diffusion.data import RadarFrameDataset
from radar_diffusion.geometry import SMPLGeometry
from radar_diffusion.model_v2 import ModelConfigV2,SingleFrameGeneratorV2
from radar_diffusion.prepare import prepare_cache
from radar_diffusion.prepare_v2 import augment_cache
from radar_diffusion.video_render import (VELOCITY_GREEN_NEAR_ZERO_COLOR,
                                           VELOCITY_GREEN_PALETTE,
                                           VELOCITY_GREEN_PALETTE_NAME,
                                           VELOCITY_NEAR_ZERO_COLOR, VELOCITY_PALETTE,
                                           VELOCITY_PALETTE_NAME, render_video, resolve_ffmpeg,
                                           _validate_data)
from tools.render_sequence_video import select_clip,main
from tools.render_sequence_video import prediction_metrics, select_saved_frames, predict_velocity
from radar_diffusion.velocity import VelocityBranch, VelocityConfig
from types import SimpleNamespace
from test_data import build_fake_dataset
from test_geometry import _synthetic_smpl_asset,_frame


def tiny_video_data():
    vertices=np.array([[0,0,.3],[.3,0,.3],[0,.3,.3],[0,0,1.4]],np.float32)
    return dict(frame_indices=np.array([10,11]),timestamps=np.array([2.,2.1]),
        smpl_vertices=np.stack([vertices,vertices+[.05,0,0]]),
        smpl_joints=np.tile(vertices.mean(0),(2,24,1)),
        smpl_faces=np.array([[0,1,2],[0,1,3],[1,2,3],[0,2,3]]),
        gt_points=np.array([[0,0,.5],[.3,.1,.7]],np.float32),gt_offsets=np.array([0,1,2]),
        generated_points=np.array([[0,0,.5],[.1,0,.5],[.05,0,.5]],np.float32),
        generated_offsets=np.array([0,1,2,3,3]),
        metadata=np.asarray(json.dumps(dict(sequence='toy',checkpoint_step=12,seed=3,n_samples=2,radar_position_m=[0,0,2.1]))))


def test_velocity_palette_uses_black_for_low_speed():
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    palette=LinearSegmentedColormap.from_list(VELOCITY_PALETTE_NAME,VELOCITY_PALETTE,N=257)
    stops=dict(VELOCITY_PALETTE)
    assert VELOCITY_NEAR_ZERO_COLOR=='#000000'
    np.testing.assert_allclose(palette(.5)[:3],to_rgb(VELOCITY_NEAR_ZERO_COLOR),atol=1e-6)
    assert stops[.44]==stops[.56]==VELOCITY_NEAR_ZERO_COLOR
    assert stops[0.]=='#1168b5' and stops[1.]=='#d32f28'


def test_velocity_green_palette_uses_light_green_for_low_speed():
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    palette=LinearSegmentedColormap.from_list(VELOCITY_GREEN_PALETTE_NAME,VELOCITY_GREEN_PALETTE,N=257)
    stops=dict(VELOCITY_GREEN_PALETTE)
    assert VELOCITY_GREEN_NEAR_ZERO_COLOR=='#b7f0b1'
    np.testing.assert_allclose(palette(.5)[:3],to_rgb(VELOCITY_GREEN_NEAR_ZERO_COLOR),atol=1e-6)
    assert stops[.44]==stops[.56]==VELOCITY_GREEN_NEAR_ZERO_COLOR
    assert stops[0.]=='#1168b5' and stops[1.]=='#d32f28'


def test_video_bounds_retain_isolated_returns_and_shared_world_scale():
    data=tiny_video_data();data['generated_points'][0]=[9,-7,6]
    validated=_validate_data(data)
    np.testing.assert_array_equal(validated['generated_points'],data['generated_points'])
    assert validated['world_bounds_max'][0]>=9 and validated['world_bounds_min'][1]<=-7
    np.testing.assert_allclose(validated['box_aspect'],validated['view_bounds_max']-validated['view_bounds_min'])
    for key,value in [('gt_offsets',np.array([0,2,1])),('generated_offsets',np.array([0,1,2,2,2])),
                      ('smpl_faces',np.array([[0,1,90]]))]:
        bad=dict(data);bad[key]=value
        with pytest.raises(ValueError):_validate_data(bad)


def test_video_labels_and_optional_shared_bounds():
    data=tiny_video_data()
    metadata=json.loads(str(data['metadata']))
    metadata['generated_labels']=['Independent','AR(1) rho=0.4']
    data['metadata']=np.asarray(json.dumps(metadata))
    data['bounds_points']=np.array([[12.,-8.,7.]])
    validated=_validate_data(data)
    assert validated['metadata']['generated_labels']==['Independent','AR(1) rho=0.4']
    assert validated['world_bounds_max'][0]==12 and validated['world_bounds_min'][1]==-8
    bad=dict(data);bad['bounds_points']=np.array([[np.nan,0,0]])
    with pytest.raises(ValueError,match='bounds_points'):_validate_data(bad)


def test_anchor_comparison_draws_once_per_model_on_the_same_frame_seed(tmp_path,monkeypatch):
    from tools import render_sequence_video as video

    name='walking'
    (tmp_path/name/'smpl').mkdir(parents=True)
    (tmp_path/name/'smpl'/'smpl.json').write_text(json.dumps(dict(frames=[dict(frame_index=7)])))
    body=SimpleNamespace(metadata={'asset_sha256':'asset'},_parse_frame=lambda _: (0,0,0,np.zeros(3),0,0),
                         world_mesh=lambda _: dict(vertices=np.zeros((3,3)),joints=np.zeros((24,3)),
                                                   faces=np.array([[0,1,2]])))
    item=dict(frame_index=7,sequence=name,points=torch.zeros(1,3),center=torch.zeros(3),
              counts=torch.tensor(1),features=torch.zeros(3,1))
    class Dataset:
        index={'sequences':{name:{}}}
        def __getitem__(self,index):
            return item
    calls=[]
    def load(checkpoint,device):
        anchors=int(checkpoint)
        def sample(features,*,steps,generator):
            calls.append((anchors,generator.initial_seed()))
            return dict(points=torch.full((1,1,3),float(anchors)),mask=torch.ones(1,1,dtype=torch.bool),
                        counts=torch.tensor([1]))
        config=SimpleNamespace(architecture='radar_visibility_v4',surface_points=anchors,diffusion_steps=10)
        return SimpleNamespace(config=config,sample=sample),dict(geometry={'asset_sha256':'asset'}),{}
    monkeypatch.setattr(video,'load_model_checkpoint',load)
    monkeypatch.setattr(video,'_validate_checkpoint_cache',lambda *a: (1.,np.zeros(3),np.array([0,0,-1]),True))
    monkeypatch.setattr(video,'RadarFrameDataset',lambda *a,**kw: Dataset())
    monkeypatch.setattr(video,'select_clip',lambda *a: ([0],np.array([0]),np.array([2.])))
    monkeypatch.setattr(video,'SMPLGeometry',lambda _: body)
    monkeypatch.setattr(video,'file_digest',lambda p: p)
    args=SimpleNamespace(device='cpu',checkpoint='48',cache='cache48',compare_checkpoint='96',
                         compare_cache='cache96',split='val',sequence=name,start_frame=7,frames=1,
                         smpl_model='toy',data_root=tmp_path,seed=3,steps=2)
    data=video.collect_clip(args)
    assert [anchors for anchors,_ in calls]==[48,96]
    assert calls[0][1]==calls[1][1]
    np.testing.assert_array_equal(data['generated_points'][:,0],[48,96])
    assert json.loads(str(data['metadata']))['generated_labels']==['V4 · 48 anchors','V4 · 96 anchors']


def test_prediction_video_metrics_and_slicing_keep_same_gt_rows():
    data=tiny_video_data()
    # The first prediction slot in each frame duplicates GT XYZ exactly.
    data['generated_points']=np.array([[0,0,.5],[.1,0,.5],[.3,.1,.7]],np.float32)
    data['generated_offsets']=np.array([0,1,2,3,3])
    data['gt_velocity_toward_mps']=np.array([1.,-2.])
    data['generated_velocity_toward_mps']=np.array([.5,8.,-1.])
    result=prediction_metrics(data)
    assert result['mae_mps']==.75 and result['moving_sign_accuracy']==1.
    sliced=select_saved_frames(data,11,1)
    assert prediction_metrics(sliced)['mae_mps']==1.
    assert sliced['generated_velocity_toward_mps'].tolist()==[-1.]
    broken=dict(data);broken['generated_points']=data['generated_points'].copy()
    broken['generated_points'][0,0]+=1
    with pytest.raises(ValueError,match='GT XYZ row order'):prediction_metrics(broken)


def test_predicted_velocity_converts_csv_units_to_display_and_handles_empty():
    branch=VelocityBranch(VelocityConfig(12,1.,positive_direction='away',csv_units_per_mps=100.))
    for p in branch.parameters():torch.nn.init.zeros_(p)
    surface=torch.zeros(1,1,22);surface[...,15]=1.;surface[...,18]=2.
    encoded=SimpleNamespace(global_feature=torch.zeros(1,12),geometry_tokens=torch.zeros(1,1,12))
    value=predict_velocity(branch,torch.zeros(1,3),encoded,surface,torch.device('cpu'),1,'mean')
    # Float32 mixture reductions can differ by one ULP across torch builds.
    np.testing.assert_allclose(value,[-2.],rtol=1e-6,atol=1e-7)
    assert predict_velocity(branch,torch.empty(0,3),encoded,surface,torch.device('cpu'),1,'sample').size==0


def test_learned_color_renderer_bypasses_geometric_velocity(tmp_path,monkeypatch):
    try:encoder=resolve_ffmpeg()
    except FileNotFoundError:pytest.skip('FFmpeg is not installed')
    def forbidden(*args,**kwargs):
        raise AssertionError('Learned predictions must not be replaced by SMPL estimates')
    monkeypatch.setattr('radar_diffusion.video_render._geometric_radial_velocities',forbidden)
    output=tmp_path/'learned.mp4'
    result=render_video(tiny_video_data(),output,width=640,height=320,ffmpeg=encoder,
        radial_velocity=True,gt_csv_velocity=np.array([1.,-2.]),gt_csv_sign='toward',
        predicted_velocity_toward_mps=np.array([.8,-.1,-1.]),
        velocity_sources=('Measured','Predicted on GT','Predicted on generated'),
        frame_annotations=['GT V MAE=.2','GT V MAE=1.0'])
    assert output.stat().st_size>1000
    assert result['radial_velocity_coloring']['generated'].startswith('learned prediction')
    assert result['radial_velocity_coloring']['palette']==VELOCITY_PALETTE_NAME
    assert result['radial_velocity_coloring']['near_zero_color']==VELOCITY_NEAR_ZERO_COLOR


def test_encoding_failure_leaves_no_fake_video_or_preview(tmp_path):
    output=tmp_path/'failed.mp4'
    # Python is an executable but not an ffmpeg encoder: force a real child
    # failure to check error propagation and partial-output cleanup.
    with pytest.raises(RuntimeError,match='FFmpeg'):
        render_video(tiny_video_data(),output,width=320,height=240,ffmpeg=sys.executable)
    assert not output.exists() and not output.with_suffix('.preview.png').exists()
    assert not list(tmp_path.glob('.video-render-*'))


def test_contiguous_frame_selection_and_world_smpl_reference(tmp_path):
    root,cache,split=build_fake_dataset(tmp_path);prepare_cache(root,split,cache)
    dataset=RadarFrameDataset(cache,'val');name=dataset.names[0]
    indices,rows,times=select_clip(dataset,name,2,3)
    assert [dataset[i]['frame_index'] for i in indices]==[2,3,4]
    np.testing.assert_array_equal(rows,[2,3,4]);np.testing.assert_allclose(times,[.2,.3,.4])
    with pytest.raises(ValueError,match='start-frame'):select_clip(dataset,name,0,2)
    with pytest.raises(ValueError,match='missing/invalid'):select_clip(dataset,name,6,4)
    dataset._load(name)['centers']=np.array([1,2,4,5,6,7])
    with pytest.raises(ValueError,match='missing/invalid'):select_clip(dataset,name,2,3)
    asset=tmp_path/'SMPL_NEUTRAL.pkl';_synthetic_smpl_asset(asset);body=SMPLGeometry(asset)
    a=body.world_mesh(_frame(th=(0,0,0)));b=body.world_mesh(_frame(th=(1,2,3)))
    np.testing.assert_allclose(b['vertices'],a['vertices']+[1,2,3],atol=3e-7)
    np.testing.assert_allclose(b['joints'],a['joints']+[1,2,3],atol=3e-7)


def test_real_mp4_pipeline_and_camera_only_rerender(tmp_path):
    try:encoder=resolve_ffmpeg()
    except FileNotFoundError:pytest.skip('FFmpeg is not installed')
    root,base,split=build_fake_dataset(tmp_path);prepare_cache(root,split,base)
    asset=tmp_path/'SMPL_NEUTRAL.pkl';_synthetic_smpl_asset(asset)
    cache=tmp_path/'v2';index=augment_cache(base,root,asset,cache,surface_points=6)
    model=SingleFrameGeneratorV2(ModelConfigV2(window=3,width=24,blocks=1,heads=4,
        inducing=4,max_points=9,diffusion_steps=16,surface_points=6))
    checkpoint=tmp_path/'model.pt'
    torch.save(dict(model_config=asdict(model.config),model_state_dict=model.state_dict(),
        normalization=index['normalization'],feature_version=index['feature_version'],step=11,
        radar_position_m=index['radar_position_m'],geometry=index['geometry']),checkpoint)
    output=tmp_path/'clip.mp4';name=index['splits']['val'][0]
    assert main(['--cache',str(cache),'--checkpoint',str(checkpoint),'--data-root',str(root),
        '--smpl-model',str(asset),'--sequence',name,'--start-frame','2','--frames','2',
        '--steps','2','--fps','10','--width','640','--height','320','--device','cpu',
        '--ffmpeg',encoder,'--output',str(output)])==0
    assert output.stat().st_size>1000 and output.with_suffix('.preview.png').is_file()
    meta=json.loads(output.with_suffix('.json').read_text())
    assert meta['frame_indices']==[2,3] and meta['n_samples']==2 and meta['fps']==10
    assert meta['per_frame_seeds'][0][0]!=meta['per_frame_seeds'][0][1]
    with np.load(output.with_suffix('.npz')) as z:
        assert z['smpl_vertices'].shape==(2,168,3)
        np.testing.assert_array_equal(np.diff(z['gt_offsets']),[7,7])
        assert len(z['generated_offsets'])==5
    second=tmp_path/'other_camera.mp4'
    assert main(['--render-only',str(output.with_suffix('.npz')),'--output',str(second),
        '--camera-azim','30','--rotate-camera','--width','640','--height','320','--ffmpeg',encoder])==0
    assert second.is_file()
    assert json.loads(second.with_suffix('.json').read_text())['rotate_camera'] is True
    probe=Path(encoder).with_name('ffprobe'+Path(encoder).suffix)
    if probe.exists():
        result=json.loads(subprocess.check_output([str(probe),'-v','error','-show_streams','-of','json',str(output)]))['streams'][0]
        assert result['codec_name']=='h264' and int(result['nb_frames'])==2
        assert (result['width'],result['height'])==(640,320)
