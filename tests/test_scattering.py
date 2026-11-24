"""Regression checks for Fresnel, roughness, antenna and surface scattering."""

from types import SimpleNamespace
import unittest

import numpy as np

from radar_diffusion.fmcw import C, START_HZ, RadarPose
from radar_diffusion.fmcw_simulation import SurfaceSampler
from radar_diffusion.ground_reflection import (
    GroundReflection, local_plane, reflection_point,
)
from radar_diffusion.scattering import (
    AntennaPattern, EPS0, GroundMaterial, SurfaceMaterial, beckmann_lobe,
    fresnel_coefficient, ground_coefficient, roughness_attenuation,
)


class ScatteringTests(unittest.TestCase):
    def setUp(self):
        self.pose = RadarPose(np.array([0., 0., 2.404]), np.eye(3))
        self.vertices = np.array([[.1, -3., -1.5], [-.1, -3., -1.5], [0., -3., -1.3]])
        geometry = SimpleNamespace(faces=np.array([[0, 1, 2]]),
                                   template_vertices=self.vertices)
        self.geometry = geometry
        self.sampler = SurfaceSampler(geometry, self.pose, patches=1, seed=0)

    def test_fresnel_normal_grazing_and_power_average(self):
        epsilon, conductivity = 5.5, .01
        epsilon_c = epsilon - 1j * conductivity / (2 * np.pi * START_HZ * EPS0)
        expected = (1 - np.sqrt(epsilon_c)) / (1 + np.sqrt(epsilon_c))
        horizontal = fresnel_coefficient(1., epsilon, conductivity, "h")
        vertical = fresnel_coefficient(1., epsilon, conductivity, "v")
        self.assertAlmostEqual(complex(horizontal), complex(expected))
        self.assertAlmostEqual(complex(vertical), -complex(expected))
        power = fresnel_coefficient(1., epsilon, conductivity, "power")
        self.assertAlmostEqual(float(power), abs(expected))
        self.assertGreater(abs(fresnel_coefficient(.0001, epsilon, conductivity, "h")), .99)
        with self.assertRaises(ValueError):
            fresnel_coefficient(1., epsilon, conductivity, "circular")

    def test_roughness_attenuates_more_at_normal_incidence(self):
        np.testing.assert_allclose(roughness_attenuation(np.array([1., .5]), 0.), [1., 1.])
        factor = roughness_attenuation(np.array([1., .5, .01]), .001)
        self.assertTrue(0 < factor[0] < factor[1] < factor[2] <= 1)

    def test_beckmann_lobe_peaks_at_the_specular_direction(self):
        normal = np.array([[0., 1., 0.]])
        straight = np.array([[0., 1., 0.]])
        tilted = np.array([[0., .5, np.sqrt(.75)]])
        self.assertAlmostEqual(float(beckmann_lobe(normal, straight, straight, .3)[0]), 1.)
        self.assertLess(float(beckmann_lobe(normal, straight, tilted, .3)[0]), 1.)
        self.assertEqual(float(beckmann_lobe(normal, straight, tilted, 0.)[0]), 0.)

    def test_antenna_pattern(self):
        np.testing.assert_allclose(AntennaPattern().voltage([.5, -1.]), [1., 1.])
        np.testing.assert_allclose(AntennaPattern(2.).voltage([1., .5, 0., -.2]), [1., .25, 0., 0.])

    def test_ground_coefficient_switches(self):
        constant = GroundMaterial()
        np.testing.assert_allclose(ground_coefficient(.7, constant), -.5)
        fresnel = GroundMaterial(model="fresnel", epsilon_r=5.5, conductivity=0.)
        np.testing.assert_allclose(ground_coefficient(.7, fresnel),
                                   fresnel_coefficient(.7, 5.5, 0., "h"))
        with self.assertRaises(ValueError):
            ground_coefficient(.7, GroundMaterial(model="unknown"))

    def test_physical_surface_and_antenna_scale_the_sampler(self):
        legacy = self.sampler.scatterers({0: self.vertices[None]}, [])
        physical = SurfaceSampler(self.geometry, self.pose, patches=1, seed=0,
                                  material=SurfaceMaterial(model="physical", albedo=.5,
                                                           epsilon_r=3., conductivity=0.,
                                                           specular_fraction=.5,
                                                           roughness_slope=.3))
        scattered = physical.scatterers({0: self.vertices[None]}, [])
        self.assertTrue(np.isfinite(scattered[:, 4]).all())
        self.assertGreater(float(scattered[0, 4]), 0.)
        self.assertNotAlmostEqual(float(scattered[0, 4]), float(legacy[0, 4]))
        patterned = SurfaceSampler(self.geometry, self.pose, patches=1, seed=0,
                                   antenna=AntennaPattern(2.))
        attenuated = patterned.scatterers({0: self.vertices[None]}, [])
        ratio = float(attenuated[0, 4] / legacy[0, 4])
        cos_face = -self.vertices.mean(axis=0)[2] / np.linalg.norm(self.vertices.mean(axis=0))
        self.assertAlmostEqual(ratio, cos_face**4)

    def test_ground_fresnel_and_antenna_weights(self):
        center = self.vertices.mean(axis=0)
        normal, offset = local_plane(self.pose, 0.)
        ground, _, _ = reflection_point(np.zeros(3), center[None], normal, offset)
        cos_incidence = (2.404 / np.linalg.norm(ground[0]))
        gamma = fresnel_coefficient(cos_incidence, 5.5, .0, "h")
        constant = GroundReflection(height=0., magnitude=.5, phase_deg=180.)
        fresnel = GroundReflection(height=0., magnitude=.5, phase_deg=180.,
                                   model="fresnel", epsilon_r=5.5, conductivity=0.)
        base = self.sampler.ground_paths({0: self.vertices[None]}, [], constant)
        physical = self.sampler.ground_paths({0: self.vertices[None]}, [], fresnel)
        np.testing.assert_allclose(physical.amplitudes / base.amplitudes,
                                   np.abs(gamma) / .5)
        np.testing.assert_allclose(physical.phases - base.phases,
                                   np.angle(gamma) - np.pi)
        patterned = SurfaceSampler(self.geometry, self.pose, patches=1, seed=0,
                                   antenna=AntennaPattern(2.))
        antenna_paths = patterned.ground_paths({0: self.vertices[None]}, [], constant)
        cos_face = -center[2] / np.linalg.norm(center)
        cos_ground = 2.404 / np.linalg.norm(ground[0])
        expected = (cos_face * cos_ground) ** 2
        np.testing.assert_allclose(antenna_paths.amplitudes / base.amplitudes, expected)


if __name__ == "__main__":
    unittest.main()