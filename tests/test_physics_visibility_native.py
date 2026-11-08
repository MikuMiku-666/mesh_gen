import shutil
import sys

import numpy as np
import pytest

from radar_diffusion.physics_visibility import visibility_evidence
from radar_diffusion.physics_visibility_native import native_build_info
from radar_diffusion.sampling_grid import SamplingGrid, SamplingGridConfig


def make_grid(limit=80.):
    return SamplingGrid(SamplingGridConfig(origin_csv_m=(0., 0., 0.),
        angle_limit_deg=limit, angle_step_deg=1., range_min_m=.05, range_max_m=20.))


def has_native_toolchain():
    return sys.platform.startswith('linux') and shutil.which('g++') is not None


@pytest.mark.skipif(not has_native_toolchain(), reason='native backend requires Linux g++')
@pytest.mark.parametrize('vertices,faces,limit,supersample', [
    (
        [[-.5, -.5, -2.], [.5, -.5, -2.], [.5, .5, -2.], [-.5, .5, -2.],
         [-.25, -.25, -1.], [.25, -.25, -1.], [.25, .25, -1.], [-.25, .25, -1.]],
        [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], 30., 4,
    ),
    (
        [[1., -100., -.1], [1., 1., -.1], [1., 1., -.2]],
        [[0, 1, 2]], 80., 1,
    ),
    (
        [[-1., -1., -2.], [1., -1., -2.], [0., 1., 1.]],
        [[0, 1, 2]], 80., 1,
    ),
])
def test_native_raster_matches_numpy(tmp_path, vertices, faces, limit, supersample):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    kwargs = {}
    if len(faces) == 4:
        kwargs = dict(face_region=np.array([0, 0, 1, 1]), anchor_faces=np.array([0, 2]))

    numpy_result = visibility_evidence(
        vertices, faces, np.zeros(3), make_grid(limit), supersample=supersample,
        raster_backend='numpy', **kwargs)
    native_result = visibility_evidence(
        vertices, faces, np.zeros(3), make_grid(limit), supersample=supersample,
        raster_backend='native', native_cache_dir=tmp_path / 'native', **kwargs)

    np.testing.assert_array_equal(native_result['pixel_face'], numpy_result['pixel_face'])
    np.testing.assert_allclose(native_result['pixel_range'], numpy_result['pixel_range'],
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(native_result['region_features'],
                               numpy_result['region_features'], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(native_result['global_features'],
                               numpy_result['global_features'], rtol=1e-6, atol=1e-7)


def test_native_build_info_reports_reproducible_source_provenance(tmp_path):
    info = native_build_info(tmp_path / 'native')
    assert len(info['native_source_sha256']) == 64
    assert len(info['native_build_sha256']) == 64
    assert '-O3' in info['native_compile_flags']
    assert '-ffp-contract=off' in info['native_compile_flags']
    assert '-ffast-math' not in info['native_compile_flags']
    assert info['native_library_path'].startswith(str(tmp_path))
    assert not (tmp_path / 'native').exists()


def test_cached_angular_grid_does_not_make_returned_solid_angle_read_only():
    vertices = np.array([[-.5, -.5, -2.], [.5, -.5, -2.], [.5, .5, -2.],
                         [-.5, .5, -2.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    grid = make_grid(30.)
    first = visibility_evidence(vertices, faces, np.zeros(3), grid, supersample=1)
    assert first['pixel_solid_angle'].flags.writeable
    first['pixel_solid_angle'][0, 0] = -5.
    second = visibility_evidence(vertices, faces, np.zeros(3), grid, supersample=1)
    assert second['pixel_solid_angle'][0, 0] >= 0.
