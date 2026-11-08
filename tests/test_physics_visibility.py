import numpy as np
import pytest

from radar_diffusion.physics_visibility import (
    GLOBAL_FEATURE_NAMES, REGION_FEATURE_NAMES, assign_faces_to_regions,
    visibility_evidence, _angular_pixels, _ray_triangle,
)
from radar_diffusion.sampling_grid import SamplingGrid, SamplingGridConfig


def make_grid(limit=30.):
    return SamplingGrid(SamplingGridConfig(origin_csv_m=(0., 0., 0.),
        angle_limit_deg=limit, angle_step_deg=1., range_min_m=.05, range_max_m=20.))


def plane(z, side, region=0, reverse=False):
    half = side / 2
    vertices = np.array([[-half, -half, z], [half, -half, z],
                         [half, half, z], [-half, half, z]], dtype=np.float64)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    if reverse:
        faces = faces[:, ::-1].copy()
    return vertices, faces


def test_flat_plane_visibility_area_solid_angle_and_distance_scaling():
    grid = make_grid()
    vertices, faces = plane(-2., 1.)
    evidence = visibility_evidence(vertices, faces, (0., 0., 0.), grid, supersample=8,
        face_region=np.zeros(2, dtype=np.int64), anchor_faces=np.array([0]))
    region = evidence['region_features'][0]
    assert evidence['valid']
    assert region[0] == pytest.approx(1., abs=.02)
    assert region[1] == pytest.approx(1., rel=.03)
    assert region[2] == pytest.approx(1., rel=1e-6)
    assert region[3] == pytest.approx(1.)
    assert region[4] == pytest.approx(0.)
    assert region[5] == pytest.approx(0., abs=.02)
    assert region[7] == pytest.approx(1., abs=.03)
    assert region[9] == pytest.approx(2.04, rel=.03)
    assert region[10] == pytest.approx(2., rel=.01)
    assert region[11] == 1. and region[12] == 1.

    near_vertices, near_faces = plane(-1., .5)
    near = visibility_evidence(near_vertices, near_faces, (0., 0., 0.), grid, supersample=8,
        face_region=np.zeros(2, dtype=np.int64), anchor_faces=np.array([0]))
    near_region = near['region_features'][0]
    assert near_region[1] == pytest.approx(.25, rel=.03)
    assert near_region[6] == pytest.approx(region[6], rel=.01)
    assert near_region[9] == pytest.approx(1.02, rel=.03)
    assert evidence['region_features'].shape[1] == len(REGION_FEATURE_NAMES)
    assert evidence['global_features'].shape == (len(GLOBAL_FEATURE_NAMES),)


def test_area_converges_for_large_curved_edge_projections():
    vertices, faces = plane(-2., 1.)
    errors = []
    for supersample in (4, 8, 16):
        evidence = visibility_evidence(vertices, faces, (0., 0., 0.), make_grid(),
            supersample=supersample, face_region=np.zeros(2, dtype=np.int64),
            anchor_faces=np.array([0]))
        errors.append(abs(evidence['region_features'][0, 1] - 1.))
    assert errors[-1] < .01
    assert abs(errors[-1] - errors[-2]) < .005


def test_occluder_blocks_area_and_anchor_visibility():
    back_vertices, back_faces = plane(-2., 1.)
    front_vertices, front_faces = plane(-1., .55)
    vertices = np.vstack((back_vertices, front_vertices))
    faces = np.vstack((back_faces, front_faces + 4))
    evidence = visibility_evidence(vertices, faces, (0., 0., 0.), make_grid(),
        supersample=8, face_region=np.array([0, 0, 1, 1]), anchor_faces=np.array([0, 2]))
    back, front = evidence['region_features'][:2]
    assert back[1] < .03
    assert back[5] > .95
    assert front[1] == pytest.approx(.55 ** 2, rel=.03)
    assert back[11] == 0. and back[12] == 1.
    assert front[11] == 1. and front[12] == 1.


def test_backface_is_not_visible():
    vertices, faces = plane(-2., 1., reverse=True)
    evidence = visibility_evidence(vertices, faces, (0., 0., 0.), make_grid(),
        supersample=4, face_region=np.zeros(2, dtype=np.int64), anchor_faces=np.array([0]))
    region = evidence['region_features'][0]
    assert evidence['valid']
    assert region[1] == 0.
    assert region[3] == 0.
    assert region[4] == pytest.approx(1.)
    assert region[11] == 0. and region[12] == 0.


def test_region_partition_and_empty_mesh():
    vertices, faces = plane(-2., 1.)
    partition = assign_faces_to_regions(vertices, faces, np.array([0, 1]))
    np.testing.assert_array_equal(partition['face_region'], [0, 1])
    np.testing.assert_array_equal(partition['region_face_counts'], [1, 1])
    np.testing.assert_allclose(partition['region_neutral_face_area_m2'], [.5, .5])
    with pytest.raises(ValueError, match='unique'):
        assign_faces_to_regions(vertices, faces, np.array([0, 0]))
    with pytest.raises(ValueError, match='vertices and faces'):
        visibility_evidence(np.empty((0, 3)), np.empty((0, 3), np.int64),
                            (0., 0., 0.), make_grid())


def test_visibility_is_deterministic():
    vertices, faces = plane(-2., 1.)
    kwargs = dict(face_region=np.zeros(2, dtype=np.int64), anchor_faces=np.array([0]))
    first = visibility_evidence(vertices, faces, (0., 0., 0.), make_grid(), supersample=4, **kwargs)
    second = visibility_evidence(vertices, faces, (0., 0., 0.), make_grid(), supersample=4, **kwargs)
    np.testing.assert_array_equal(first['region_features'], second['region_features'])
    np.testing.assert_array_equal(first['global_features'], second['global_features'])


@pytest.mark.parametrize('vertices', [
    # Narrow angular extremum near the end of a long edge: nine evenly spaced
    # samples do not enclose the projection of this triangle.
    [[1., -100., -.1], [1., 1., -.1], [1., 1., -.2]],
    # A triangle crossing the radar plane still intercepts forward rays.
    [[-1., -1., -2.], [1., -1., -2.], [0., 1., 1.]],
])
def test_triangle_bounds_match_exhaustive_ray_intersections(vertices):
    vertices = np.asarray(vertices)
    grid = make_grid(80.)
    pixels = _angular_pixels(grid.config, 1)
    hit, _ = _ray_triangle(np.zeros(3), pixels['directions'], vertices[0],
                           vertices[1] - vertices[0], vertices[2] - vertices[0])
    expected = hit & pixels['feasible']
    assert expected.any()
    evidence = visibility_evidence(vertices, np.array([[0, 1, 2]]), np.zeros(3),
                                   grid, supersample=1)
    np.testing.assert_array_equal(evidence['pixel_face'].reshape(-1) >= 0, expected)
