"""Regression checks for the single-ground-plane reflection paths."""

from types import SimpleNamespace
import unittest

import numpy as np

from radar_diffusion.fmcw import (
    ARRAY_X, ARRAY_Z, C, RANGE_STEP, START_HZ, SLOW, VELOCITY_STEP,
    RadarPose, range_doppler,
)
from radar_diffusion.fmcw_simulation import SurfaceSampler, synthesize_adc
from radar_diffusion.ground_reflection import (
    GroundPaths, GroundReflection, element_fit_error, element_positions,
    local_plane, mirror_points, reflection_point, static_ground_paths,
)


def composed_ranges(leg_tx, leg_rx):
    return (leg_tx[:, None] + leg_rx[None, :]).reshape(-1)


class GroundReflectionTests(unittest.TestCase):
    def setUp(self):
        self.pose = RadarPose(np.array([0., 0., 2.404]), np.eye(3))
        # Vertical face three metres in front of the radar, normal toward +Y.
        self.vertices = np.array([[.1, -3., -1.5], [-.1, -3., -1.5], [0., -3., -1.3]])
        geometry = SimpleNamespace(faces=np.array([[0, 1, 2]]),
                                   template_vertices=self.vertices)
        self.sampler = SurfaceSampler(geometry, self.pose, patches=1, seed=0)

    def test_element_positions_match_calibrated_virtual_array(self):
        tx, rx = element_positions()
        wavelength = C / START_HZ
        reconstructed = (tx[:, None, :] + rx[None, :, :]).reshape(-1, 3) / wavelength
        reference = np.column_stack((ARRAY_X, -ARRAY_Z))
        np.testing.assert_allclose(reconstructed[:, :2], reference - reference.mean(axis=0),
                                   atol=.03)
        b, e = np.sin(np.deg2rad(20.)), np.sin(np.deg2rad(-15.))
        direction = np.array([-b, e, -np.sqrt(1 - b * b - e * e)])
        physical = np.exp(-2j * np.pi * (reconstructed @ direction))
        virtual = np.exp(2j * np.pi * (ARRAY_X * b + ARRAY_Z * e))
        np.testing.assert_allclose(physical / physical[0], virtual / virtual[0], atol=.2)
        self.assertLess(element_fit_error()["max_wavelengths"], .03)

    def test_reflection_point_follows_image_distance_and_specular_law(self):
        normal, offset = local_plane(self.pose, 0.)
        source = np.array([0., 0., 0.])
        target = np.array([[.2, -1., -1.5]])
        ground, image, ok = reflection_point(source, target, normal, offset)
        self.assertTrue(ok[0])
        self.assertAlmostEqual(ground[0, 2], -2.404)
        direct = np.linalg.norm(source - ground[0]) + np.linalg.norm(ground[0] - target[0])
        self.assertAlmostEqual(direct, np.linalg.norm(image - target[0]))
        incoming = (source - ground[0]) / np.linalg.norm(source - ground[0])
        outgoing = (target[0] - ground[0]) / np.linalg.norm(target[0] - ground[0])
        np.testing.assert_allclose(-incoming[:2], outgoing[:2], atol=1e-12)
        self.assertAlmostEqual(incoming[2], outgoing[2])

    def test_human_paths_carry_per_channel_round_trip_lengths(self):
        config = GroundReflection(height=0., magnitude=.5, phase_deg=180.)
        paths = self.sampler.ground_paths({0: self.vertices[None]}, [], config)
        self.assertEqual(len(paths), 2)
        tx, rx = element_positions()
        normal, offset = local_plane(self.pose, 0.)
        center = self.vertices.mean(axis=0)
        image_tx = mirror_points(tx, normal, offset)
        image_rx = mirror_points(rx, normal, offset)
        path_a = composed_ranges(np.linalg.norm(center - image_tx, axis=1),
                                 np.linalg.norm(center - rx, axis=1))
        path_b = composed_ranges(np.linalg.norm(center - tx, axis=1),
                                 np.linalg.norm(center - image_rx, axis=1))
        np.testing.assert_allclose(paths.ranges[0], path_a)
        np.testing.assert_allclose(paths.ranges[1], path_b)
        generator = np.random.default_rng(np.random.SeedSequence([0, 0]))
        face_phase = generator.uniform(-np.pi, np.pi, size=1)[0]
        np.testing.assert_allclose(paths.phases, face_phase + np.pi)
        self.assertTrue((paths.amplitudes > 0).all())
        self.assertTrue((paths.speeds == 0).all())

    def test_below_plane_face_is_ignored(self):
        below = self.vertices.copy()
        below[:, 2] = -2.5
        config = GroundReflection(height=0., magnitude=.5)
        paths = self.sampler.ground_paths({0: below[None]}, [], config)
        self.assertEqual(len(paths), 0)

    def test_neighbor_frame_produces_ground_doppler(self):
        shifted = self.vertices + np.array([0., .05, 0.])
        config = GroundReflection(height=0., magnitude=.5, phase_deg=180.)
        paths = self.sampler.ground_paths({0: self.vertices[None]},
                                          [(0.066, {0: shifted[None]})], config)
        self.assertEqual(len(paths), 2)
        expected = .05 / .066
        self.assertTrue(np.all(np.abs(paths.speeds) > .1))
        self.assertTrue(np.all(np.abs(paths.speeds) < 2 * expected))

    def test_static_path_uses_image_distance(self):
        config = GroundReflection(static=True, static_amplitude=.001, human=False)
        paths = static_ground_paths(self.pose, config)
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths.ranges.shape, (1, 16))
        self.assertAlmostEqual(float(paths.ranges.mean()), 2 * 2.404, places=3)
        self.assertAlmostEqual(float(paths.amplitudes[0]), .0005)
        self.assertAlmostEqual(float(paths.phases[0]), np.pi)

    def test_ground_paths_enter_the_shared_range_doppler_chain(self):
        distance = 30 * RANGE_STEP
        for velocity_bin in (0, 7, -7):
            paths = GroundPaths(
                np.full((1, 16), 2 * distance),
                np.full((1, 16), 2 * velocity_bin * VELOCITY_STEP),
                np.array([1000.]), np.array([0.]))
            adc, clipped = synthesize_adc(np.empty((0, 6)), np.random.default_rng(0),
                                          gain=1., noise_std=0., ground_paths=paths)
            self.assertEqual(clipped, 0)
            power = np.sum(np.abs(range_doppler(adc))**2, axis=(0, 1))
            self.assertEqual(np.unravel_index(power.argmax(), power.shape),
                             (SLOW // 2 + velocity_bin, 30))

    def test_static_ground_is_suppressed_by_slow_time_mean_subtraction(self):
        distance = 30 * RANGE_STEP
        paths = GroundPaths(np.full((1, 16), 2 * distance), np.zeros((1, 16)),
                            np.array([1000.]), np.array([0.]))
        adc, _ = synthesize_adc(np.empty((0, 6)), np.random.default_rng(0),
                                gain=1., noise_std=0., ground_paths=paths)
        self.assertLess(np.abs(range_doppler(adc)).max(), 10.)


if __name__ == "__main__":
    unittest.main()