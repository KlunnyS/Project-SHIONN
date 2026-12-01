import unittest

from models.imitation.cube_approach import CubeApproach


class CubeApproachTests(unittest.TestCase):
    def setUp(self):
        self.policy = CubeApproach.__new__(CubeApproach)
        self.policy.guarded_pulse = False
        self.policy.reset()

    def test_requires_stable_alignment_and_latches_loss(self):
        self.assertEqual(self.policy.decide(.8, .5, .08), {})
        self.assertEqual(self.policy.decide(.8, .5, .08), {})
        self.assertEqual(self.policy.decide(.8, .5, .08), {"move_w": 1})
        self.assertEqual(self.policy.decide(.49, .5, .08), {})
        self.assertEqual(self.policy.stop, "lost_target")
        self.assertEqual(self.policy.decide(.9, .5, .08), {})

    def test_scan_is_bounded_and_never_moves_forward(self):
        for _ in range(104):
            self.assertEqual(self.policy.decide(.1, .5, .08), {"mouse_dx": -55})
        self.assertEqual(self.policy.decide(.1, .5, .08), {})
        self.assertEqual(self.policy.stop, "scan_budget")

    def test_turn_precedes_forward_and_close_cue_stops(self):
        self.policy.decide(.8, .4, .07)
        self.policy.decide(.8, .4, .07)
        self.assertLess(self.policy.decide(.8, .4, .07)["mouse_dx"], 0)
        self.assertEqual(self.policy.decide(.8, .47, .15), {})
        self.assertEqual(self.policy.stop, "uncalibrated_close_cue")


    def test_guarded_trial_issues_only_one_short_pulse(self):
        self.policy.guarded_pulse = True
        for _ in range(3):
            self.policy.decide(.8, .44, .2)
        actions = [self.policy.decide(.8, .5, .2) for _ in range(30)]
        self.assertEqual(sum(a.get("move_w", 0) for a in actions), 12)
        self.assertEqual(self.policy.stop, "forward_budget")
        self.policy.reset()
        for _ in range(3):
            self.policy.decide(.8, .44, .08)
        self.assertEqual(self.policy.decide(.8, .5, .08), {"move_w": 1})
        self.assertEqual(self.policy.decide(.8, .57, .08), {})
        self.assertEqual(self.policy.stop, "bearing_changed_during_pulse")

    def test_guarded_trial_does_not_drive_at_a_centered_first_detection(self):
        self.policy.guarded_pulse = True
        self.policy.decide(.8, .5, .08)
        self.policy.decide(.8, .5, .08)
        self.assertEqual(self.policy.decide(.8, .5, .08), {})
        self.assertEqual(self.policy.stop, "no_target_guided_turn")

    def test_guarded_search_ignores_borderline_door_detection(self):
        self.policy.guarded_pulse = True
        for _ in range(6):
            self.assertEqual(self.policy.decide(.519, .675, .33), {"mouse_dx": -55})
        self.assertFalse(self.policy.acquired)
        for _ in range(3):
            action = self.policy.decide(.58, .41, .15)
        self.assertLess(action["mouse_dx"], 0)
        self.assertTrue(self.policy.acquired)
        self.assertEqual(self.policy.decide(.53, .49, .15), {"move_w": 1})


class SustainedCubeApproachTests(unittest.TestCase):
    def setUp(self):
        from models.imitation.cube_approach import SustainedCubeApproach

        self.policy = SustainedCubeApproach.__new__(SustainedCubeApproach)
        self.policy.reset()

    def align(self):
        for _ in range(3):
            self.policy.decide_sustained(.58, .44, .58, 40)

    def test_pulses_recheck_alignment_and_stop_on_visual_candidate(self):
        self.align()
        step = self.policy.decide_sustained
        actions = [step(.58, .50, .58, 40) for _ in range(12)]
        self.assertEqual(actions[:8], [{"move_w": 1}] * 8)
        self.assertEqual(actions[8:11], [{}] * 3)
        self.assertEqual(actions[11], {"move_w": 1})
        self.assertEqual(step(.58, .43, .58, 40), {"mouse_dx": -17})
        self.assertEqual([step(.58, .50, .58, 420) for _ in range(3)], [{}] * 3)
        self.assertEqual(self.policy.stop, "pickup_alignment_candidate")

    def test_loss_releases_forward_then_only_turns_until_reacquired(self):
        self.align()
        step = self.policy.decide_sustained
        self.assertEqual(step(.58, .49, .58, 40), {"move_w": 1})
        self.assertEqual(step(.49, .49, .58, 0), {})
        for _ in range(8):
            self.assertEqual(step(.49, .49, .58, 0), {"mouse_dx": -36})
        self.assertEqual(step(.49, .49, .58, 0), {})
        self.assertEqual(self.policy.stop, "recovery_target_lost")

    def test_two_stationary_pulses_stop(self):
        import numpy as np

        self.align()
        self.policy.previous_patch = np.zeros((10, 10), dtype=np.uint8)
        actions = [self.policy.decide_sustained(.58, .5, .58, 40) for _ in range(30)]
        self.assertEqual(actions.count({"move_w": 1}), 16)
        self.assertEqual(self.policy.stop, "visual_stall")

    def test_unchanged_bearing_stops_ineffective_turns(self):
        actions = [self.policy.decide_sustained(.58, .34, .58, 100) for _ in range(25)]
        self.assertEqual(sum("mouse_dx" in action for action in actions), 12)
        self.assertEqual(self.policy.stop, "visual_turn_stall")

    def test_pickup_aim_is_stationary_and_centers_both_axes(self):
        self.policy.pickup_aim = True
        step = self.policy.decide_sustained
        for _ in range(5):
            self.assertEqual(step(.58, .456, .733, 635), {})
        for _ in range(3):
            self.assertEqual(step(.58, .456, .733, 635), {})
        self.assertEqual(step(.58, .456, .733, 635), {"mouse_dx": -9, "mouse_dy": 40})
        for x, y in ((.47, .64), (.48, .55), (.49, .52)):
            self.assertNotIn("move_w", step(.58, x, y, 0))
        self.assertEqual(step(.58, .49, .52, 0), {})
        self.assertEqual(step(.58, .49, .52, 0), {})
        self.assertEqual(self.policy.stop, "pickup_probe_ready")

    def test_pickup_vertical_deadband_can_suppress_small_reversing_correction(self):
        self.policy.pickup_aim = True
        self.policy.aim_last = (.5, .5)
        self.policy.aim_frames = 3
        self.assertEqual(
            self.policy._aim_for_pickup(.58, .56, .456),
            {"mouse_dx": 12, "mouse_dy": -9},
        )

        self.policy.aim_last = (.5, .5)
        self.policy.aim_frames = 3
        self.policy.aim_stable = 0
        self.policy.pickup_aim_vertical_deadband = 0.045
        self.assertEqual(
            self.policy._aim_for_pickup(.58, .56, .456),
            {"mouse_dx": 12, "mouse_dy": 0},
        )
        self.assertEqual(self.policy.aim_stable, 0)

    def test_pickup_aim_latches_on_loss(self):
        self.policy.pickup_aim = True
        step = self.policy.decide_sustained
        for _ in range(5):
            step(.58, .456, .733, 635)
        self.assertEqual(step(.49, .456, .733, 0), {})
        self.assertEqual(self.policy.stop, "pickup_aim_lost_target")

    def test_close_in_releases_between_short_centered_advances(self):
        self.policy.pickup_aim = self.policy.close_in = True
        step = self.policy.decide_sustained
        actions = [step(.58, .5, .5, 480) for _ in range(65)]
        from itertools import groupby
        pulses = [len(list(group)) for moving, group in groupby(bool(a.get("move_w")) for a in actions) if moving]
        self.assertEqual(pulses, [6, 6, 6])
        self.assertEqual(self.policy.stop, "pickup_probe_ready")

    def test_close_in_stops_when_target_is_lost(self):
        self.policy.pickup_aim = self.policy.close_in = True
        step = self.policy.decide_sustained
        for _ in range(11):
            step(.58, .5, .5, 480)
        self.assertGreater(self.policy.close_ticks, 0)
        self.assertEqual(step(.49, .5, .5, 0), {})
        self.assertEqual(self.policy.stop, "pickup_aim_lost_target")


class SpawnFloorSearchTests(unittest.TestCase):
    def test_floor_mask_resolves_a_higher_wall_peak_to_next_cube_peak(self):
        from unittest.mock import patch

        import numpy as np
        import torch
        from models.imitation.cube_heatmap import ExtentCubeHeatmap

        detector = ExtentCubeHeatmap()
        heat = torch.full((1, 90, 160), -10.)
        heat[0, 2, 42] = 3.
        heat[0, 52, 72] = 2.
        heat[0, 86, 137] = 2.5
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        with patch.object(detector, "maps", return_value=(heat, torch.zeros_like(heat))):
            self.assertLess(detector.observe(frame)[2], .20)
            self.assertGreater(detector.observe(frame, min_y=.20)[2], .86)
            confidence, x, y, _ = detector.observe(frame, min_y=.20, max_y=.86)
        self.assertGreater(y, .55)
        self.assertAlmostEqual(x, .45)
        self.assertGreater(confidence, .5)
