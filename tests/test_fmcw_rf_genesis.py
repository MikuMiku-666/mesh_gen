"""Regression cases for the RF Genesis-inspired physical forward model."""

import numpy as np

from radar_diffusion.fmcw import RANGE_STEP, RX, SLOW, TX, VELOCITY_STEP, RadarPose, range_doppler
from radar_diffusion.fmcw_simulation import synthesize_adc
from radar_diffusion.rf_detection import _tx_correction, aggregate_point_response, point_spread
from radar_diffusion.rf_edges import _stationary_points, wedge_paths
from radar_diffusion.rf_materials import CENTER_HZ, layer_reflection, material_profile, textile_reflection
from radar_diffusion.rf_wavefront import ChannelPaths, PhysicalOptics, WAVE_NUMBER, first_hits
from radar_diffusion.scattering import AntennaPattern, EPS0


def plate(z, half_width):
    a = half_width
    vertices = np.array([[-a, -a, z], [a, -a, z], [a, a, z], [-a, a, z]])
    return vertices[[[0, 1, 2], [0, 2, 3]]]


def optics():
    textile, floor, _ = material_profile("cotton", "floorboard")
    pose = RadarPose(np.array([0., 0., 2.4]), np.eye(3))
    model = PhysicalOptics(pose, textile, 0., floor, 0., 0., "h", AntennaPattern(), None,
                           limit=20., step=2., refinements=1, backend="numpy")
    return pose, model


def test_textile_stack_and_itu_floor():
    cotton, floor, profile = material_profile("cotton", "floorboard")
    wool, _, _ = material_profile("wool", "floorboard")
    assert cotton.thickness_m == .0002 and wool.thickness_m == .002
    assert floor.real == 3.66
    assert floor.imag < 0.
    np.testing.assert_allclose(-floor.imag * 2 * np.pi * CENTER_HZ * EPS0,
                               .0044 * (CENTER_HZ / 1e9)**1.3515)
    assert profile["textile"]["frequency_hz"] == 60e9
    for polarization in ("h", "v"):
        bare = layer_reflection(1., [], 4., WAVE_NUMBER, polarization)
        np.testing.assert_allclose(bare, -1. / 3.)
        cloth = [textile_reflection(1., material, 0., WAVE_NUMBER, polarization)
                 for material in (cotton, wool)]
        assert all(0. < abs(value) < 1. for value in cloth)
        assert not np.isclose(cloth[0], cloth[1])


def test_first_hit_discards_hidden_plate_and_preserves_motion():
    near = plate(-1.5, .16)
    far = plate(-2., .16)
    mesh = np.concatenate((near, far))
    normals = np.broadcast_to([0., 0., 1.], (len(mesh), 3))
    face, points, area, _ = first_hits(
        mesh, normals, np.zeros(3), np.eye(3), limit=20., step=2.,
        refinements=1, backend="numpy")
    assert len(points) > 0 and (face < 2).all()
    np.testing.assert_allclose(points[:, 2], -1.5)
    assert .7 * .32**2 < area.sum() < 1.3 * .32**2

    _, model = optics()
    paths = model.surface_paths({1: mesh}, [(.1, {1: mesh + [0., 0., .03]})])
    assert len(paths) == len(points)
    assert paths.ranges.shape == (len(points), TX * RX)
    np.testing.assert_allclose(paths.speeds, -.6, atol=.01)
    assert np.isfinite(paths.voltage).all() and np.abs(paths.voltage).max() > 0.


def test_coherent_channel_paths_produce_expected_rd_peak():
    path = ChannelPaths(np.full((1, TX * RX), 2 * 27 * RANGE_STEP),
                        np.full((1, TX * RX), 2 * 7 * VELOCITY_STEP),
                        np.full((1, TX * RX), .01 + .02j))
    adc, clipped = synthesize_adc((), np.random.default_rng(0), gain=10000.,
                                  noise_std=0., coherent_paths=path)
    power = np.sum(np.abs(range_doppler(adc))**2, axis=(0, 1))
    assert clipped == 0
    assert np.unravel_index(power.argmax(), power.shape) == (SLOW // 2 + 7, 27)


def test_explicit_wedge_emits_a_finite_path():
    pose, model = optics()
    local = np.array([[-.25, 0., -1.4], [.25, 0., -1.4], [0., .2, -1.4], [0., 0., -1.6]])
    spot, valid = _stationary_points(local, model.tx, model.rx)
    assert valid.all()
    np.testing.assert_allclose(spot[..., 1:], np.broadcast_to([0., -1.4], (TX, RX, 2)))
    path = wedge_paths(model, pose, ([pose.world(local)], []), {}, [], None)
    assert len(path) == 1 and np.isfinite(path.voltage).all()
    assert (np.abs(path.voltage) > 0.).any()
    np.testing.assert_allclose(path.speeds, 0.)


def test_rda_groups_window_leakage_and_preserves_different_steering():
    rd = np.zeros((TX * RX, SLOW, 128), complex)
    doppler, distance = point_spread()
    main = np.ones(TX * RX)
    d, r = SLOW // 2 + 7, 27
    for dd in (-1, 0, 1):
        for rr in (-1, 0, 1):
            rd[:, d + dd, r + rr] = (main * _tx_correction(dd)
                                     * doppler[78, dd + 1] * distance[68, rr + 1])
    # Replace one diagonal lobe with a real return from an orthogonal direction.
    rd[:, d + 1, r + 1] = .4 * (-1.)**np.arange(TX * RX)
    power = np.sum(np.abs(rd)**2, axis=0)
    cfar = power > .05
    assert cfar[d, r + 1]
    grouped = aggregate_point_response(rd.reshape(TX, RX, SLOW, 128), power, cfar)
    assert set(zip(*np.nonzero(grouped))) == {(d, r), (d + 1, r + 1)}
