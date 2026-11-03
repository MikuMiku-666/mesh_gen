import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from radar_diffusion.count_experiments import count_stats, generate_world, main
from radar_diffusion.model_v2 import ModelConfigV2, SingleFrameGeneratorV2
from radar_diffusion.prepare import prepare_cache
from radar_diffusion.prepare_v2 import augment_cache
from test_data import build_fake_dataset
from test_geometry import _synthetic_smpl_asset


def test_exact_count_moments_and_error_decomposition():
    stats, samples=count_stats([.5,0,.5],1,10000,123)
    assert stats['mean']==1 and stats['std']==1
    assert stats['expected_absolute_error']==1
    assert stats['expected_squared_error']==stats['variance_component']+stats['squared_bias_component']
    assert stats['q05']==0 and stats['q95']==2
    assert stats['count_nll'] is None and stats['nll_status']=='outside_support_or_zero_probability'
    assert set(samples)=={0,2} and abs(stats['sampled_mean']-1)<.04
    np.testing.assert_array_equal(samples,count_stats([.5,0,.5],1,10000,123)[1])
    stats,_=count_stats([1,0],3,10,1)
    assert not stats['gt_in_model_90pct_interval'] and stats['absolute_mean_bias']==3
    for invalid in ([np.nan,1],[-1,2],[0,0]):
        with pytest.raises(ValueError):count_stats(invalid,1)


def test_equal_count_seed_and_condition_give_identical_clouds_and_preserve_world_reference():
    torch.manual_seed(17)
    model=SingleFrameGeneratorV2(ModelConfigV2(window=3,width=24,blocks=1,heads=4,
        inducing=4,max_points=9,diffusion_steps=16,surface_points=6)).eval()
    batch=dict(features=torch.randn(1,3,173),joint_features=torch.randn(1,3,24,17),
               surface_features=torch.randn(1,6,18),center=torch.tensor([[1.,2.,3.]]))
    norm={'xyz_scale':.3}
    with torch.no_grad():
        free=generate_world(model,batch,4,44,2,norm)
        oracle=generate_world(model,batch,4,44,2,norm)
        np.testing.assert_array_equal(free,oracle)
        batch['center']+=torch.tensor([[2.,-1.,.5]])
        moved=generate_world(model,batch,4,44,2,norm)
        np.testing.assert_allclose(moved,free+[2.,-1.,.5],atol=3e-7)
        assert generate_world(model,batch,0,44,2,norm).shape==(0,3)


@pytest.mark.parametrize('cap,count_only',[(9,False),(2,False),(9,True)])
def test_cli_outputs_oracle_counts_overflow_and_count_only(tmp_path,cap,count_only):
    root,base,split=build_fake_dataset(tmp_path)
    prepare_cache(root,split,base)
    asset=tmp_path/'SMPL_NEUTRAL.pkl';_synthetic_smpl_asset(asset)
    cache=tmp_path/'v2';index=augment_cache(base,root,asset,cache,surface_points=6)
    model=SingleFrameGeneratorV2(ModelConfigV2(window=3,width=24,blocks=1,heads=4,
        inducing=4,max_points=cap,diffusion_steps=16,surface_points=6))
    ckpt=tmp_path/'model.pt'
    torch.save(dict(model_config=asdict(model.config),model_state_dict=model.state_dict(),
        normalization=index['normalization'],feature_version=index['feature_version'],
        radar_position_m=index['radar_position_m'],geometry=index['geometry'],step=12),ckpt)
    out=tmp_path/'diagnostic'
    args=['--cache',str(cache),'--checkpoint',str(ckpt),'--output',str(out),
        '--device','cpu','--max-examples','2','--count-draws','20',
        '--generation-repeats','2','--sample-steps','2','--plot-examples','1']
    if count_only:args.append('--count-only')
    assert main(args)==0
    report=json.loads((out/'summary.json').read_text())
    rows=[json.loads(x) for x in (out/'conditions.jsonl').read_text().splitlines()]
    assert report['conditions']==len(rows)==2
    assert report['checkpoint_step']==12 and report['split']=='val'
    assert (out/'counts.csv').exists()
    assert np.load(out/'count_probabilities.npz')['probabilities'].shape==(2,cap+1)
    if count_only:
        assert report['free_generation'] is None and not list((out/'clouds').glob('*.npz'))
    else:
        assert (out/'plots/0001.png').exists()
        for r in rows:
            clouds=np.load(out/'clouds'/f"{r['number']:04d}.npz")
            for i,g in enumerate(r['generation']):
                assert len(clouds[f'free_{i}'])==r['sampled_counts'][i]
                if cap>=7:
                    assert len(clouds[f'oracle_{i}'])==r['count']['true_count']==7
                    assert g['oracle']['generated_point_count']==7
                else:
                    assert g['oracle'] is None and f'oracle_{i}' not in clouds
        if cap<7:
            assert report['oracle_unsupported_conditions']==2
            assert report['oracle_generation'] is None and report['delta_fixed_minus_free'] is None
        else:
            assert report['oracle_generation']['condition_macro']['selection_f1_10cm']['samples']==4
    with pytest.raises(FileExistsError):main(args)
