from dataclasses import asdict
import json

import numpy as np
import pytest

from radar_diffusion.sampling_grid import SamplingGrid,grid_profile
from radar_diffusion.grid_occupancy import OccupancyBank,decode,cells,extract_motif,occupancy_descriptor,occupancy_error
from tools.fit_grid_occupancy import main as fit_main


def bank(grid,motif):
    return OccupancyBank(np.array([motif]),np.array([len(motif)]),
        np.array([20*grid.config.range_step_m]),dict(version='grid_occupancy_motifs_v1',fit_split='train',grid=asdict(grid.config)))


def test_resampling_creates_neighbor_occupancy_instead_of_just_rounding():
    grid=SamplingGrid(grid_profile('training-audit'))
    center,_=decode(grid,np.array([[20,0,0]]))
    proposals=np.repeat(center,3,axis=0)
    model=bank(grid,[[0,0,0],[0,0,1],[0,0,2]])
    result=model.resample(grid,proposals,seed=12)
    assert len(np.unique(cells(grid,proposals),axis=0))==1
    assert len(np.unique(cells(grid,result['points']),axis=0))==3
    assert result['rearranged_from_projection_points']==2
    assert result['motif_points']==3 and result['singleton_fallback_points']==0
    assert np.max(result['displacement_m'])<=.12
    np.testing.assert_array_equal(result['points'],model.resample(grid,proposals,seed=12)['points'])
    assert occupancy_descriptor(grid,result['points'])['axis_link_fraction']['beam_e']==1.


def test_duplicate_motifs_are_preserved_and_bad_matches_fall_back():
    grid=SamplingGrid(grid_profile('training-audit'));center,_=decode(grid,np.array([[20,0,0]]))
    proposals=np.repeat(center,3,axis=0)
    duplicate=bank(grid,[[0,0,0],[0,0,0],[0,0,1]])
    output=duplicate.resample(grid,proposals,seed=4)['points']
    assert len(output)==3 and len(np.unique(output,axis=0))==2
    impossible=bank(grid,[[0,0,0],[0,1000,1000]])
    result=impossible.resample(grid,proposals,seed=4)
    assert result['singleton_fallback_points']==3
    np.testing.assert_allclose(result['points'],grid.project(proposals)['points'])
    assert duplicate.resample(grid,np.empty((0,3)),seed=4)['points'].shape==(0,3)


def test_relative_connected_motifs_keep_singletons_and_do_not_store_absolute_locations():
    c=np.array([[20,0,0],[20,0,0],[20,0,1],[30,20,20]])
    motif=extract_motif(c,0,16,np.random.default_rng(1))
    assert len(motif)==3 and np.max(np.abs(motif))<=1
    assert len(extract_motif(c,3,16,np.random.default_rng(1)))==1
    grid=SamplingGrid(grid_profile('training-audit'))
    with pytest.raises(ValueError,match='train-only'):
        OccupancyBank(np.zeros((1,1,3)),[1],[1.],dict(fit_split='val',version='grid_occupancy_motifs_v1'))
    points,_=decode(grid,c)
    descriptor=occupancy_descriptor(grid,points)
    assert occupancy_error(descriptor,descriptor)['neighbor_degree_tv']==0.
    json.dumps(descriptor,allow_nan=False)


def test_train_only_fit_round_trip_and_no_validation_split_option(tmp_path):
    grid=SamplingGrid(grid_profile('training-audit'))
    points,_=decode(grid,np.array([[20,0,0],[20,0,1],[20,0,2]]))
    cache=tmp_path/'cache';cache.mkdir()
    np.savez(cache/'train.npz',features=np.zeros((1,1),np.float32),translations=np.zeros((1,3),np.float32),
        centers=np.array([0]),frame_indices=np.array([0]),offsets=np.array([0,3]),
        attributes=np.column_stack((points,np.zeros(3))).astype(np.float32))
    (cache/'index.json').write_text(json.dumps(dict(window=1,splits=dict(train=['train'],val=[],test=[]),
        sequences=dict(train=dict(file='train.npz',samples=1)),
        normalization=dict(xyz_scale=1.,feature_mean=[0.],feature_scale=[1.]))))
    output=tmp_path/'bank.npz'
    args=['--cache',str(cache),'--grid-profile','training-audit','--max-frames','1','--output',str(output)]
    assert fit_main(args)==0
    learned=OccupancyBank.load(output)
    assert learned.metadata['fit_split']=='train'
    assert learned.metadata['accepted_frames']==[dict(sequence='train',frame=0)]
    assert (learned.lengths>1).all()
    with pytest.raises(SystemExit):fit_main([*args,'--split','val'])
