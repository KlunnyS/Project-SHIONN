import unittest

import numpy as np

from models.imitation.puzzle_landmarks import ExitAperture, observe_floor_button


class FloorButtonTests(unittest.TestCase):
    def test_yellow_held_cube_cannot_mask_red_pad(self):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[98:124, 136:172] = [38, 175, 222]
        self.assertIsNone(observe_floor_button(frame))
        frame[151:164, 170:205] = [35, 37, 112]
        button = observe_floor_button(frame)
        self.assertIsNotNone(button)
        self.assertAlmostEqual(button.x, 187 / 320)
        self.assertEqual(button.area, 455)


class ExitApertureTests(unittest.TestCase):
    def test_open_bearing_requires_open_appearance(self):
        random = np.random.default_rng(42)
        opened = random.integers(0, 256, (36, 42, 3), dtype=np.uint8)
        closed = random.integers(0, 256, opened.shape, dtype=np.uint8)
        detector = ExitAperture([opened], [closed])
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        self.assertIsNone(detector.observe(frame))
        frame[63:99, 161:203] = closed
        self.assertIsNone(detector.observe(frame))
        frame[63:99, 161:203] = opened
        x, confidence = detector.observe(frame)
        self.assertAlmostEqual(x, 182 / 320)
        self.assertGreater(confidence, .95)
