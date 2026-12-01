import unittest

import numpy as np

from scripts.analysis.analyze_quantization_route import first_sustained, interpolate


class RouteAlignmentTests(unittest.TestCase):
    def test_no_extrapolation_or_bridging_long_camera_gap(self):
        x = np.array([0.0, 1.0, 10.0])
        time = np.array([0.0, 0.04, 0.5])
        xyz = np.column_stack([x, x, x])
        result = interpolate(x, time, xyz, np.array([-1.0, 0.5, 5.0, 11.0]))
        self.assertTrue(np.isnan(result[[0, 2, 3]]).all())
        np.testing.assert_allclose(result[1], [0.5, 0.5, 0.5])

    def test_sustained_threshold_requires_three_adjacent_valid_rows(self):
        self.assertEqual(
            first_sustained(np.arange(6), np.array([0, 3, 3, 3, 0, 0]), 2), 1
        )
        self.assertIsNone(first_sustained(np.arange(4), np.array([3, np.nan, 3, 3]), 2))

    def test_exact_measurement_survives_adjacent_long_gap(self):
        x = np.array([0.0, 1.0, 10.0])
        time = np.array([0.0, 0.04, 0.5])
        xyz = np.column_stack([x, x, x])
        np.testing.assert_allclose(
            interpolate(x, time, xyz, np.array([1.0])), [[1.0, 1.0, 1.0]]
        )
