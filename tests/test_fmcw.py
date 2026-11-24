"""Regression checks for the capture layout, detection state and RF signs."""

from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from radar_diffusion.fmcw import (
    PointCloudProcessor, RANGE_STEP, RAW_FRAME_BYTES, RAW_SHAPE,
    RadarPose, SLOW, VELOCITY_STEP, range_doppler, read_adc,
)
from radar_diffusion.fmcw_simulation import SurfaceSampler, synthesize_adc


class FmcwTests(unittest.TestCase):
    def setUp(self):
        self.pose = RadarPose(np.array([0., 0., 2.275]), np.eye(3))

    def test_adc_layout_and_short_read(self):
        data = np.arange(np.prod(RAW_SHAPE), dtype="<i2").reshape(RAW_SHAPE)
        self.assertEqual(data.nbytes, RAW_FRAME_BYTES)
        stream = BytesIO(data.tobytes())
        np.testing.assert_array_equal(read_adc(stream), data)
        self.assertIsNone(read_adc(stream))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            read_adc(BytesIO(data.tobytes()[:-1]))

    def test_moving_scatterer_recovers_signed_doppler_and_coupled_angles(self):
        processor = PointCloudProcessor(self.pose)
        sin_b, sin_e = np.sin(np.deg2rad([12., -8.]))
        distance = 30 * RANGE_STEP
        expected_xyz = self.pose.world(distance * np.array([
            -sin_b, sin_e, -np.sqrt(1 - sin_b**2 - sin_e**2),
        ]))
        for velocity_bin in (7, -7):
            target = np.array([[distance, velocity_bin * VELOCITY_STEP, sin_b, sin_e, 1., 0.]])
            adc, clipped = synthesize_adc(target, np.random.default_rng(0), gain=1000., noise_std=0.)
            self.assertEqual(clipped, 0)
            rd = range_doppler(adc)
            power = np.sum(np.abs(rd)**2, axis=(0, 1))
            peak = np.unravel_index(power.argmax(), power.shape)
            self.assertEqual(peak, (SLOW // 2 + velocity_bin, 30))
            mask = np.zeros_like(power, dtype=bool)
            mask[peak] = True
            points = processor.estimate_points(rd, mask)
            self.assertEqual(points.shape, (1, 4))
            self.assertAlmostEqual(points[0, 3], velocity_bin * VELOCITY_STEP)
            np.testing.assert_allclose(points[0, :3], expected_xyz, atol=.035)

    def test_background_updates_only_at_undetected_cells(self):
        initial = np.array([[False, True], [False, False]])
        processor = PointCloudProcessor(self.pose, initial_cfar=lambda power: initial)
        np.testing.assert_array_equal(processor.detect(np.array([[1., 90.], [2., 3.]])), initial)
        np.testing.assert_array_equal(processor.background, [[1., 2.], [2., 3.]])
        expected = np.array([[True, False], [False, False]])
        np.testing.assert_array_equal(processor.detect(np.array([[8., 5.], [2., 1.]])), expected)
        np.testing.assert_allclose(processor.background, [[1., 2.0003], [2., 2.9998]])

    def test_higher_background_threshold_uses_same_first_frame_initializer(self):
        initial = np.array([[False, True], [False, False]])
        processor = PointCloudProcessor(self.pose, initial_cfar=lambda power: initial,
                                        background_power_ratio=14.)
        np.testing.assert_array_equal(processor.detect(np.array([[1., 90.], [2., 3.]])), initial)
        np.testing.assert_array_equal(processor.background, [[1., 2.], [2., 3.]])
        np.testing.assert_array_equal(processor.detect(np.array([[8., 29.], [2., 1.]])),
                                      [[False, True], [False, False]])

    def test_rd_top_k_ranks_only_detected_cells_and_preserves_background(self):
        initial = np.asfortranarray([[True, False, True], [True, True, False]])
        limited = PointCloudProcessor(self.pose, initial_cfar=lambda _: initial, rd_top_k=2)
        baseline = PointCloudProcessor(self.pose, initial_cfar=lambda _: initial)
        # An even stronger cell outside CFAR is ineligible. Ties use RD array order.
        first = np.array([[[[3., 9., 4.], [3., 2., 1.]]]], dtype=complex)
        later = np.array([[[[.5, 1., 1.], [1., 1., 1.]]]], dtype=complex)
        with (patch("radar_diffusion.fmcw.range_doppler", side_effect=[first, first, later, later]),
              patch.object(limited, "estimate_points") as angle,
              patch.object(baseline, "estimate_points")):
            _, _, mask = limited.process(None)
            baseline.process(None)
            np.testing.assert_array_equal(mask, initial)
            np.testing.assert_array_equal(angle.call_args.args[1],
                                          [[True, False, True], [False, False, False]])
            np.testing.assert_array_equal(limited.background, baseline.background)
            limited.process(None)
            baseline.process(None)
            np.testing.assert_array_equal(limited.angle_mask, np.zeros_like(initial))
            np.testing.assert_array_equal(limited.background, baseline.background)

    def test_nearer_mesh_occludes_other_person(self):
        front = np.array([[0., 0., -1.], [.3, 0., -1.], [0., .3, -1.]])
        geometry = SimpleNamespace(faces=np.array([[0, 1, 2]]), template_vertices=front)
        sampler = SurfaceSampler(geometry, self.pose, patches=1, seed=0)
        scatterers = sampler.scatterers({0: front[None, :], 1: 2 * front[None, :]}, [])
        self.assertEqual(scatterers.shape, (1, 6))
        self.assertAlmostEqual(scatterers[0, 0], np.linalg.norm(front.mean(axis=0)))


if __name__ == "__main__":
    unittest.main()
