from dataclasses import asdict
import pytest
import torch
from radar_diffusion.model_v4 import ModelConfigV4, SingleFrameGeneratorV4
from radar_diffusion.train import create_model


def test_visibility_reaches_count_denoiser_and_gradients_without_geometry_shape_change():
    torch.manual_seed(9)
    config = ModelConfigV4(window=3, width=16, heads=4, blocks=1, inducing=3,
                           max_points=8, surface_points=4, diffusion_steps=8)
    model = create_model(asdict(config))
    f = torch.randn(2,3,173)
    kw = dict(joint_features=torch.randn(2,3,24,17), surface_features=torch.randn(2,4,22),
              physics_region_features=torch.randn(2,4,13), physics_global_features=torch.randn(2,8))
    other = dict(kw, physics_region_features=torch.randn(2,4,13), physics_global_features=torch.randn(2,8))
    a = model._prepare_condition(f, **kw)
    assert a.geometry_tokens.shape == (2,28,16)
    assert not torch.allclose(model.count_logits(f, **kw), model.count_logits(f, **other))
    x=torch.randn(2,3,3); n=torch.tensor([3,0]); mask=torch.arange(3)[None] < n[:,None]
    t=torch.tensor([1,2])
    assert not torch.allclose(model.predict_v(x,t,f,n,mask,**kw), model.predict_v(x,t,f,n,mask,**other))
    losses = model.loss(f,x,mask,n,**kw)
    assert torch.isfinite(losses['loss'])
    losses['loss'].backward()
    for name in ('physics_region_encoder', 'physics_global_encoder'):
        assert sum(p.grad.abs().sum() for p in getattr(model,name).parameters() if p.grad is not None) > 0
    sampled = model.sample(f,counts=n,steps=2,generator=torch.Generator().manual_seed(5),**kw)
    assert torch.equal(sampled['counts'],n)
    assert torch.isfinite(sampled['points'][sampled['mask']]).all()
    with pytest.raises(ValueError, match='physics_region_features'):
        model.count_logits(f,joint_features=kw['joint_features'],surface_features=kw['surface_features'])


def test_old_v3_config_and_weights_remain_loadable():
    from radar_diffusion.model_v3 import ModelConfigV3
    config = ModelConfigV3(width=16, heads=4, blocks=1, inducing=3)
    original = create_model(asdict(config))
    restored = create_model(asdict(config))
    restored.load_state_dict(original.state_dict(), strict=True)
    assert not any('physics' in key for key in original.state_dict())
