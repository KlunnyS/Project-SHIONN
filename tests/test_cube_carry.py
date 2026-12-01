import unittest
from unittest.mock import patch

from models.imitation.cube_carry import CubeCarry
from models.imitation.cube_pickup import CubePickup
from models.imitation.puzzle_landmarks import FloorButton


class CubeCarryTests(unittest.TestCase):
    def setUp(self):
        self.policy = CubeCarry.__new__(CubeCarry)
        self.policy.reset()

    def test_goal_switch_requires_visual_pickup_confirmation(self):
        def confirm(policy, _frame):
            policy.stop = "pickup_visual_confirmation"
            return {}, {"approach_stop": policy.stop}

        with patch.object(CubePickup, "predict_with_diagnostics", confirm):
            action, info = self.policy.predict_with_diagnostics(None)
        self.assertEqual(action, {})
        self.assertEqual(info["carry_transition"], "pickup_confirmed")
        self.assertTrue(self.policy.carrying)
        self.policy.reset()
        self.assertFalse(self.policy.carrying)
        self.assertIsNone(self.policy.release_age)

    def test_coordinated_start_uses_one_pulse_then_reacquires(self):
        self.policy.place_cube = self.policy.coordinated_carry_start = True
        pad = FloorButton(.80, .56, .16, 412, 1.)
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(pad, 100, 0), {})
        self.assertEqual(self.policy.carry_step(pad, 100, 0), {"mouse_dx": 32, "move_d": 1})
        for _ in range(4):
            self.assertEqual(self.policy.carry_step(None, 100, 0), {})
        for _ in range(10):
            self.assertNotIn("move_d", self.policy.carry_step(pad, 100, 0))

    def test_coordinated_start_requires_early_wide_pad_observation(self):
        self.policy.place_cube = self.policy.coordinated_carry_start = True
        fragment = FloorButton(.8, .56, .05, 120, .8)
        for _ in range(6):
            self.assertNotIn("move_d", self.policy.carry_step(fragment, 100, 0))
        self.policy.carry_forward = 5
        pad = FloorButton(.80, .56, .16, 412, 1.)
        for _ in range(3):
            self.assertNotIn("move_d", self.policy.carry_step(pad, 100, 0))
        self.assertFalse(self.policy.coordinated_start_used)

    def test_centered_approach_turns_before_forward_at_the_old_offset(self):
        self.policy.place_cube = True
        pad = FloorButton(.68, .67, .17, 930, 1.)
        for _ in range(3):
            action = self.policy.carry_step(pad, 100, 0)
        self.assertEqual(action, {"move_w": 1})
        self.policy.reset()
        self.policy.carry_side_offset = 0.08
        for _ in range(3):
            action = self.policy.carry_step(pad, 100, 0)
        self.assertGreater(action.get("mouse_dx", 0), 0)
        self.assertNotIn("move_w", action)
        centered = FloorButton(.58, .67, .17, 930, 1.)
        self.assertEqual(self.policy.carry_step(centered, 100, 0), {"move_w": 1})

    def test_centered_approach_preserves_early_visibility_offset(self):
        self.policy.place_cube = True
        self.policy.carry_side_offset = 0.08
        pad = FloorButton(.64, .555, .044, 100, .67)
        for _ in range(3):
            action = self.policy.carry_step(pad, 100, 0)
        self.assertEqual(action, {"move_w": 1})

    def test_no_forward_without_a_visible_button_or_held_cue(self):
        target = FloorButton(.64, .6, .10, 250, 1.)
        self.assertEqual(self.policy.carry_step(None, 100, 0), {"mouse_dx": 32})
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(target, 100, 0), {})
        self.assertEqual(self.policy.carry_step(target, 100, 0), {"move_w": 1})
        self.assertEqual(self.policy.carry_step(target, 0, 0), {})
        self.assertEqual(self.policy.carry_step(None, 100, 0), {})
        self.assertEqual(self.policy.carry_step(None, 100, 0), {})
        self.assertEqual(self.policy.carry_step(None, 100, 0), {"mouse_dx": -24})

    def test_release_is_opt_in_and_requires_settled_visible_placement(self):
        target = FloorButton(.44, .96, .11, 350, 1.)
        for _ in range(7):
            self.assertEqual(self.policy.carry_step(target, 100, 0), {})
        self.assertEqual(self.policy.stop, "placement_pose_candidate")
        self.policy.reset()
        self.policy.place_cube = True
        actions = [self.policy.carry_step(target, 100, 0) for _ in range(6)]
        self.assertEqual(actions.count({"move_w": 1}), 0)
        self.assertEqual(actions.count({"use": 1}), 1)
        for _ in range(3):
            self.assertEqual(self.policy.carry_step(None, 100, 500), {})
        self.assertIsNone(self.policy.stop)
        for _ in range(14):
            self.assertEqual(self.policy.carry_step(None, 0, 500), {})
        self.assertIsNone(self.policy.stop)
        self.assertEqual(self.policy.carry_step(None, 0, 500), {})
        self.assertEqual(self.policy.stop, "placement_visual_confirmation")

    def test_near_occlusion_waits_without_blind_input(self):
        target = FloorButton(.44, .96, .11, 350, 1.)
        self.policy.carry_step(target, 100, 0)
        for _ in range(3):
            self.assertEqual(self.policy.carry_step(None, 100, 0), {})
            self.assertIsNone(self.policy.stop)
        for _ in range(16):
            self.assertEqual(self.policy.carry_step(None, 100, 0), {"mouse_dy": 16})
        self.assertEqual(self.policy.carry_step(None, 100, 0), {})
        self.assertEqual(self.policy.stop, "button_occluded_near_placement")

    def test_static_camera_stops_carry_turns(self):
        import numpy as np

        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        action = {"mouse_dx": 32}
        for _ in range(12):
            self.assertEqual(self.policy._check_visual_motion(frame, action), action)
        self.assertEqual(self.policy._check_visual_motion(frame, action), {})
        self.assertEqual(self.policy.stop, "carry_visual_turn_stall")

    def test_raises_view_when_the_button_appears_high_after_pickup(self):
        target = FloorButton(.64, .40, .10, 250, 1.)
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(target, 100, 0), {})
        self.assertEqual(self.policy.carry_step(target, 100, 0), {"mouse_dy": -28})
        leveled = FloorButton(.64, .58, .10, 250, 1.)
        self.assertEqual(self.policy.carry_step(leveled, 100, 0), {"move_w": 1})

    def test_large_near_pad_latches_no_forward_and_holds_cube(self):
        large = FloorButton(.55, .77, .18, 900, 1.)
        actions = [self.policy.carry_step(large, 100, 0) for _ in range(5)]
        self.assertEqual(actions[-1], {"mouse_dy": -18})
        weak = FloorButton(.45, .94, .05, 90, .6)
        self.assertEqual(self.policy.carry_step(weak, 100, 0), {})
        aligned = FloorButton(.45, .94, .12, 350, 1.)
        actions = [self.policy.carry_step(aligned, 100, 0) for _ in range(4)]
        self.assertTrue(all(action == {} for action in actions))
        self.assertEqual(self.policy.stop, "placement_pose_candidate")

    def test_default_carry_leaves_experimental_correction_disabled(self):
        self.policy.place_cube = True
        pad = FloorButton(.717, .634, .18, 990, 1.)
        for _ in range(3):
            self.policy.carry_step(pad, 100, 0)
        self.assertFalse(self.policy.carry_correction_pending)
        self.assertEqual(self.policy.carry_correction_turn, 0)

    def test_early_carry_correction_uses_one_lateral_pulse(self):
        self.policy.early_carry_correction = True
        for x, sign, key in ((.68, 1, "move_d"), (.32, -1, "move_a")):
            with self.subTest(key=key):
                self.policy.reset()
                self.policy.place_cube = True
                pad = FloorButton(x, .64, .16, 800, 1.)
                for _ in range(2):
                    self.assertEqual(self.policy.carry_step(pad, 100, 0), {})
                self.assertEqual(self.policy.carry_step(pad, 100, 0), {"mouse_dx": 28 * sign})
                for _ in range(5):
                    self.assertEqual(self.policy.carry_step(pad, 100, 0), {})
                self.assertEqual(self.policy.carry_step(pad, 100, 0), {key: 1})
                for _ in range(16):
                    action = self.policy.carry_step(pad, 100, 0)
                    self.assertNotIn(key, action)
                    self.assertNotIn("use", action)

    def test_early_correction_waits_for_the_final_approach_view(self):
        self.policy.early_carry_correction = True
        self.policy.place_cube = True
        far = FloorButton(.702, .569, .12, 463, 1.)
        for _ in range(3):
            self.policy.carry_step(far, 100, 0)
        self.assertEqual(self.policy.carry_correction_turn, 0)

    def test_completed_lateral_correction_keeps_baseline_approach_offset(self):
        self.policy.place_cube = True
        self.policy.early_carry_correction = True
        self.policy.carry_correction_turn = 28
        self.policy.carry_correction_step = "move_d"
        self.policy.button_side = 1
        self.policy.button_stable = 3
        self.policy.last_button = FloorButton(.68, .64, .16, 800, 1.)

        action = self.policy.carry_step(
            FloorButton(.68, .64, .16, 800, 1.), 100, 0
        )

        self.assertEqual(action, {"move_w": 1})

    def test_repeated_occlusion_after_correction_stops_carry(self):
        self.policy.place_cube = True
        self.policy.carry_correction_turn = 28
        self.policy.button_side = 1
        fragment = FloorButton(.65, .57, .08, 175, 1.)
        for _ in range(3):
            for _ in range(3):
                action = self.policy.carry_step(None, 100, 0)
                self.assertNotIn("move_w", action)
                self.assertNotIn("use", action)
            self.policy.carry_step(fragment, 100, 0)
        self.assertEqual(self.policy.stop, "carry_correction_repeated_occlusion")

    def test_lost_pad_during_early_correction_stops_with_cube_held(self):
        self.policy.early_carry_correction = True
        self.policy.place_cube = True
        pad = FloorButton(.68, .64, .16, 800, 1.)
        for _ in range(3):
            self.policy.carry_step(pad, 100, 0)
        for _ in range(7):
            self.assertEqual(self.policy.carry_step(None, 100, 0), {})
        self.assertEqual(self.policy.stop, "carry_correction_pad_lost")
        self.assertIsNone(self.policy.release_age)

    def test_exposed_near_pad_aligns_horizontally_and_vertically(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        pad = FloorButton(.871, .89, .263, 2583, 1.)
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(pad, 100, 0), {})
        self.assertEqual(self.policy.carry_step(pad, 100, 0), {"mouse_dx": 35, "mouse_dy": -6})

    def test_slow_visible_pad_motion_is_not_a_turn_stall(self):
        import numpy as np

        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        action = {"mouse_dy": -6}
        for tick in range(30):
            button = FloorButton(.85, .87 + tick * .001, .25, 2200, 1.)
            self.assertEqual(self.policy._check_visual_motion(frame, action, button), action)
        self.assertIsNone(self.policy.stop)

    def test_direct_placement_requires_stable_strip_after_close_observation(self):
        self.policy.place_cube = self.policy.direct_placement = True
        strip = FloorButton(.46, .97, .05, 100, .8)
        for _ in range(8):
            self.assertNotIn("use", self.policy.carry_step(strip, 100, 0))
        self.policy.carry_step(FloorButton(.48, .77, .20, 1100, 1.), 100, 0)
        for _ in range(3):
            self.assertEqual(self.policy.carry_step(strip, 100, 0), {})
        self.assertEqual(self.policy.carry_step(strip, 100, 0), {"use": 1})
        self.assertIsNone(self.policy.placement_probe_age)

    def test_partial_strip_requires_a_previous_close_pad_observation(self):
        self.policy.place_cube = True
        strip = FloorButton(.47, .97, .05, 85, 0.6)
        actions = [self.policy.carry_step(strip, 100, 0) for _ in range(8)]
        self.assertNotIn({"use": 1}, actions)
        self.policy.carry_step(FloorButton(.48, .77, .20, 1100, 1.), 100, 0)
        actions = [self.policy.carry_step(strip, 100, 0) for _ in range(10)]
        self.assertEqual(actions.count({"move_w": 1}), 0)
        self.assertNotIn({"use": 1}, actions)
        self.assertIn({"mouse_dy": 16}, actions)
        actions = [self.policy.carry_step(strip, 100, 0) for _ in range(40)]
        self.assertTrue(all("use" not in action and "move_w" not in action for action in actions))
        self.assertEqual(self.policy.stop, "placement_reposition_budget")

    def test_reveal_continues_when_strip_leaves_initial_band(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        initial = FloorButton(.479, .953, .065, 219, 1.)
        for _ in range(3):
            action = self.policy.carry_step(initial, 100, 0)
        self.assertEqual(action, {"mouse_dy": 16})
        partial = FloorButton(.48, .941, .062, 206, 1.)
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(partial, 100, 0), {})
        self.assertEqual(self.policy.carry_step(partial, 100, 0), {"mouse_dy": 16})

    def test_persistent_strip_triggers_sideways_reveal_without_movement(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        strip = FloorButton(.479, .953, .065, 219, 1.)
        actions = [self.policy.carry_step(strip, 100, 0) for _ in range(42)]
        self.assertEqual(actions.count({"mouse_dx": -24}), 4)
        self.assertTrue(all("move_w" not in action and "use" not in action for action in actions))
        self.assertEqual(self.policy.stop, "placement_reposition_budget")

    def test_clear_pad_allows_bounded_settled_reposition_before_release(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        strip = FloorButton(.45, .97, .06, 165, 1.)
        for _ in range(3):
            action = self.policy.carry_step(strip, 100, 0)
        self.assertEqual(action, {"mouse_dy": 16})
        pad = FloorButton(.50, .80, .18, 1200, 1.)
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(pad, 100, 0), {})
        self.assertEqual(self.policy.carry_step(pad, 100, 0), {"move_w": 1})
        for _ in range(4):
            self.assertEqual(self.policy.carry_step(None, 100, 0), {})
        actions = [self.policy.carry_step(pad, 100, 0) for _ in range(14)]
        self.assertEqual(actions.count({"move_w": 1}), 1)
        self.assertNotIn({"use": 1}, actions)
        aligned = FloorButton(.45, .96, .12, 350, 1.)
        actions = [self.policy.carry_step(aligned, 100, 0) for _ in range(8)]
        self.assertEqual(actions.count({"use": 1}), 1)

    def test_exit_check_only_turns_then_stops_on_three_consistent_open_views(self):
        self.assertEqual(self.policy.exit_check_step(None), {"mouse_dx": -42})
        self.assertEqual(self.policy.exit_check_step((.47, .8)), {})
        self.assertEqual(self.policy.exit_check_step((.46, .8)), {})
        self.assertEqual(self.policy.exit_check_step((.46, .8)), {})
        self.assertEqual(self.policy.stop, "open_exit_visual_confirmation")

    def test_exit_traversal_aligns_then_stops_when_aperture_is_lost(self):
        self.policy.traverse_exit = True
        for _ in range(2):
            self.assertEqual(self.policy.exit_check_step((.44, .8)), {})
        self.assertLess(self.policy.exit_check_step((.43, .8))["mouse_dx"], 0)
        self.assertEqual(self.policy.exit_check_step((.48, .8)), {"move_w": 1})
        for _ in range(6):
            self.assertEqual(self.policy.exit_check_step(None), {})
        self.assertEqual(self.policy.stop, "exit_view_lost")

    def test_weak_held_cue_can_search_but_cannot_walk_or_release(self):
        self.policy.place_cube = True
        self.assertEqual(self.policy.carry_step(None, 0, 0, weak_hold=True), {"mouse_dx": 24})
        button = FloorButton(.45, .96, .12, 350, 1.)
        for _ in range(10):
            self.assertEqual(self.policy.carry_step(button, 0, 0, weak_hold=True), {})

    def test_reposition_deadline_allows_stationary_confirmation(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        self.policy.placement_probe_age = 36
        self.policy.placement_probe_settle = 1
        late = FloorButton(.478, .955, .10, 222, 1.)
        actions = [self.policy.carry_step(late, 100, 0) for _ in range(8)]
        self.assertEqual([action for action in actions if action], [{"use": 1}])

    def test_late_candidate_loss_stops_without_moving_or_releasing(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        self.policy.placement_probe_age = 36
        late = FloorButton(.478, .955, .10, 222, 1.)
        self.assertEqual(self.policy.carry_step(late, 100, 0), {})
        self.assertEqual(self.policy.carry_step(None, 100, 0, weak_hold=True), {})
        self.assertEqual(self.policy.stop, "placement_reposition_budget")

    def test_aligned_release_veto_keeps_cube_held_until_rechecked(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        miss = FloorButton(.455, .937, .072, 281, 1.)
        actions = [self.policy.carry_step(miss, 100, 0) for _ in range(6)]
        self.assertIn({"mouse_dy": -6}, actions)
        self.assertNotIn({"use": 1}, actions)
        good = FloorButton(.481, .955, .10, 247, 1.)
        actions = [self.policy.carry_step(good, 100, 0) for _ in range(8)]
        self.assertEqual(actions.count({"use": 1}), 1)

    def test_edge_contact_veto_rejects_recorded_miss_and_accepts_staged_views(self):
        self.policy.place_cube = self.policy.reject_edge_contact = True
        self.policy.near_button = True
        edge = FloorButton(.777, .788, .322, 2033, 1.)
        for _ in range(20):
            self.assertNotIn("use", self.policy.carry_step(edge, 264, 833, activation_x=.498))
        smaller_edge = FloorButton(.619, .740, .134, 406, 1.)
        for _ in range(20):
            self.assertNotIn("use", self.policy.carry_step(smaller_edge, 224, 746, activation_x=.441))
        self.assertEqual(self.policy.held_contact_stable, 0)
        self.policy.reset()
        self.policy.place_cube = self.policy.reject_edge_contact = True
        self.policy.near_button = True
        fragmented_edge = FloorButton(.624, .799, .075, 147, .98)
        for _ in range(20):
            self.assertNotIn(
                "use",
                self.policy.carry_step(
                    fragmented_edge, 226, 818, activation_x=.499
                ),
            )
        self.assertEqual(self.policy.held_contact_stable, 0)
        for aligned in (FloorButton(.420, .921, .184, 1242, 1.),
                        FloorButton(.389, .913, .163, 671, 1.)):
            self.policy.reset()
            self.policy.near_button = True
            for _ in range(15):
                self.assertEqual(self.policy.carry_step(aligned, 224, 746, activation_x=.5), {})
            self.assertEqual(self.policy.carry_step(aligned, 224, 746, activation_x=.5), {"use": 1})

    def test_held_contact_at_edge_cannot_authorize_release(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        edge = FloorButton(.495, .704, .125, 803, 1.)
        for _ in range(8):
            self.assertNotIn("use", self.policy.carry_step(edge, 216, 838))
        self.assertIsNone(self.policy.release_age)

    def test_staged_contact_cannot_steer_or_drop_after_contact_loss(self):
        self.policy.place_cube = self.policy.near_button = self.policy.contact_only = True
        for _ in range(15):
            self.assertEqual(self.policy.carry_step(None, 207, 792), {})
        self.assertEqual(self.policy.carry_step(None, 207, 0), {})
        self.assertEqual(self.policy.stop, "staged_contact_lost")
        self.assertIsNone(self.policy.release_age)

    def test_staged_contact_tolerates_one_glow_miss_and_requires_glow_to_release(self):
        self.policy.place_cube = self.policy.near_button = self.policy.contact_only = True
        for _ in range(15):
            self.assertEqual(self.policy.carry_step(None, 207, 715), {})
        self.assertEqual(self.policy.carry_step(None, 28, 715), {})
        self.assertEqual(self.policy.carry_step(None, 90, 715), {"use": 1})

    def test_staged_contact_stops_after_two_missing_glow_frames(self):
        self.policy.place_cube = self.policy.near_button = self.policy.contact_only = True
        self.assertEqual(self.policy.carry_step(None, 90, 715), {})
        for _ in range(2):
            self.assertEqual(self.policy.carry_step(None, 28, 715), {})
        self.assertEqual(self.policy.stop, "staged_contact_lost")

    def test_staged_contact_releases_once_then_uses_normal_visual_confirmation(self):
        self.policy.place_cube = self.policy.near_button = self.policy.contact_only = True
        actions = [self.policy.carry_step(None, 207, 792) for _ in range(16)]
        self.assertEqual([action for action in actions if action], [{"use": 1}])
        for _ in range(18):
            self.assertEqual(self.policy.carry_step(None, 0, 792), {})
        self.assertEqual(self.policy.stop, "placement_visual_confirmation")

    def test_sustained_held_contact_can_release_when_pad_is_obscured(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        for _ in range(15):
            self.assertEqual(self.policy.carry_step(None, 207, 792), {})
        self.assertEqual(self.policy.carry_step(None, 207, 792), {"use": 1})
        self.assertEqual(self.policy.carry_step(None, 207, 792), {})
        self.assertEqual(self.policy.activation_stable, 0)

    def test_interrupted_contact_requires_a_new_stationary_check(self):
        self.policy.place_cube = True
        self.policy.near_button = True
        for _ in range(10):
            self.assertEqual(self.policy.carry_step(None, 207, 792), {})
        self.assertEqual(self.policy.carry_step(None, 207, 0), {})
        for _ in range(15):
            self.assertEqual(self.policy.carry_step(None, 207, 792), {})
        self.assertEqual(self.policy.carry_step(None, 207, 792), {"use": 1})

    def test_off_axis_exit_loss_can_turn_but_cannot_walk(self):
        self.policy.traverse_exit = True
        for _ in range(3):
            self.policy.exit_check_step((.12, .75))
        for _ in range(2):
            self.assertEqual(self.policy.exit_check_step(None), {})
        for _ in range(18):
            self.assertEqual(self.policy.exit_check_step(None), {"mouse_dx": -24})
        self.assertEqual(self.policy.exit_check_step(None), {})
        self.assertEqual(self.policy.stop, "exit_view_lost")
