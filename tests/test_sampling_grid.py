import numpy as np

from radar_diffusion.sampling_grid import SamplingGrid,SamplingGridConfig,grid_profile


def test_native_coupled_lattice_reconstructs_and_is_idempotent():
    grid=SamplingGrid(grid_profile('training-audit'))
    b,e=np.deg2rad([40.,-20.]),np.deg2rad([30.,15.])
    r=grid.config.range_step_m*np.array([20,30])
    xyz=np.column_stack((-r*np.sin(b),-r*np.sin(e),
        2.404-r*np.sqrt(1-np.sin(b)**2-np.sin(e)**2)))
    first=grid.project(xyz)['points']
    np.testing.assert_allclose(first,xyz,atol=1e-12)
    np.testing.assert_allclose(grid.project(first)['points'],first,atol=1e-12)


def test_counts_duplicates_empty_and_infeasible_inputs_are_explicit():
    grid=SamplingGrid(grid_profile('debug-current'))
    xyz=np.array([[.1,.1,1.5],[.1,.1,1.5],[0.,0.,2.275],[0.,0.,3.],[10.,0.,0.]])
    before=xyz.copy();r=grid.project(xyz)
    assert len(r['points'])==len(xyz)
    np.testing.assert_array_equal(xyz,before)
    np.testing.assert_array_equal(r['points'][0],r['points'][1])
    assert r['degenerate_sight'][2] and r['behind_sensor'][3] and r['outside_range'][4]
    assert np.isfinite(r['points']).all()
    assert grid.project(np.empty((0,3)))['points'].shape==(0,3)


def test_scene_origin_is_a_parameter_and_doppler_is_independent():
    first=SamplingGrid(grid_profile('debug-current'))
    shift=np.array([.2,-.1,.129])
    second=SamplingGrid(SamplingGridConfig(tuple(np.asarray(first.config.origin_csv_m)+shift)))
    points=np.array([[.1,.2,1.2]])
    np.testing.assert_allclose(second.project(points+shift)['points'],first.project(points)['points']+shift)
    step=first.config.doppler_step_mps
    values=first.quantize_velocity([0.,step*.6,-step*.6])
    np.testing.assert_allclose(values,[0.,step,-step])
