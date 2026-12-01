import unittest
from unittest.mock import patch

from models.imitation.cube_approach import SustainedCubeApproach
from models.imitation.cube_pickup import CubePickup
import run_imitation


class CubePickupTests(unittest.TestCase):
    def setUp(self):
        self.policy = CubePickup.__new__(CubePickup)
        self.policy.reset()
        self.policy.close_ticks = 6

    def test_stops_before_one_press_and_requires_persistent_glow(self):
        with patch.object(SustainedCubeApproach, "predict_with_diagnostics", return_value=({"move_w": 1}, {})):
            with patch("models.imitation.cube_pickup.pickup_visual_observation", return_value=(1100, 5, None)):
                actions = [self.policy.predict_with_diagnostics(None)[0] for _ in range(4)]
        self.assertEqual(actions, [{}, {}, {}, {"use": 1}])
        with patch("models.imitation.cube_pickup.pickup_visual_observation", return_value=(500, 55, None)):
            self.assertEqual([self.policy.predict_with_diagnostics(None)[0] for _ in range(3)], [{}] * 3)
        self.assertEqual(self.policy.stop, "pickup_visual_confirmation")

    def test_missing_confirmation_ends_without_a_second_press(self):
        self.policy.pickup_wait = 0
        with patch("models.imitation.cube_pickup.pickup_visual_observation", return_value=(0, 0, None)):
            self.assertEqual([self.policy.predict_with_diagnostics(None)[0] for _ in range(30)], [{}] * 30)
        self.assertEqual(self.policy.stop, "pickup_visual_uncertain")

    def test_loss_during_stationary_check_does_not_restart_forward(self):
        self.policy.near_frames = 2
        with patch.object(SustainedCubeApproach, "predict_with_diagnostics", return_value=({"move_w": 1}, {})):
            with patch("models.imitation.cube_pickup.pickup_visual_observation", return_value=(600, 0, None)):
                action, _ = self.policy.predict_with_diagnostics(None)
        self.assertEqual(action, {})
        self.assertEqual(self.policy.stop, "pickup_close_view_lost")

    def test_default_area_gate_stays_at_900(self):
        self.assertEqual(self.policy.minimum_pickup_area, 900)
        with patch.object(SustainedCubeApproach, "predict_with_diagnostics", return_value=({}, {})):
            with patch("models.imitation.cube_pickup.pickup_visual_observation", return_value=(827, 0, None)):
                actions = [self.policy.predict_with_diagnostics(None)[0] for _ in range(4)]
        self.assertNotIn({"use": 1}, actions)

    def test_lower_experimental_area_gate_allows_stationary_probe(self):
        self.policy.minimum_pickup_area = 800
        with patch.object(SustainedCubeApproach, "predict_with_diagnostics", return_value=({}, {})):
            with patch("models.imitation.cube_pickup.pickup_visual_observation", return_value=(827, 0, None)):
                actions = [self.policy.predict_with_diagnostics(None)[0] for _ in range(4)]
        self.assertEqual(actions, [{}, {}, {}, {"use": 1}])

    def test_local_aim_uses_two_consistent_blue_centroids_when_peak_jumps(self):
        self.policy.pickup_local_aim_enabled = True
        self.policy.aim_last = (0.419, 0.911)
        self.policy.aim_frames = 3
        self.policy._update_local_aim(45, (0.445, 0.690))
        self.assertIsNone(self.policy.pickup_local_aim_point)
        self.policy._update_local_aim(44, (0.450, 0.700))
        self.assertEqual(self.policy.pickup_local_aim_point, (0.450, 0.700))

        action = self.policy._aim_for_pickup(0.582, 0.412, 0.789)

        self.assertIsNone(self.policy.stop)
        self.assertTrue(self.policy.pickup_local_aim_active)
        self.assertEqual(action["mouse_dy"], 40)

    def test_local_aim_does_not_override_without_horizontal_association(self):
        self.policy.pickup_local_aim_enabled = True
        self.policy.aim_last = (0.419, 0.911)
        self.policy.pickup_local_aim_point = (0.70, 0.69)
        self.policy.pickup_local_aim_area = 44
        self.policy.pickup_local_aim_consistent_frames = 2

        self.assertEqual(self.policy._aim_for_pickup(0.582, 0.412, 0.789), {})
        self.assertEqual(self.policy.stop, "pickup_aim_lost_target")
        self.assertFalse(self.policy.pickup_local_aim_active)

    def test_cli_records_experimental_area_gate_argument(self):
        args = run_imitation.parse_args([
            "--checkpoint", "unused.pt", "--cube-minimum-pickup-area", "800",
        ])
        self.assertEqual(args.cube_minimum_pickup_area, 800)
        run_imitation.validate_cube_minimum_pickup_area(800, True)

    def test_cli_records_local_pickup_aim_flag(self):
        args = run_imitation.parse_args([
            "--checkpoint", "unused.pt", "--cube-pickup-local-aim",
        ])
        self.assertTrue(args.cube_pickup_local_aim)
        run_imitation.validate_cube_pickup_local_aim(True, True, True)

    def test_local_pickup_aim_requires_autonomous_pickup_and_aim(self):
        with self.assertRaisesRegex(ValueError, "requires --cube-autonomous-pickup and --cube-pickup-aim"):
            run_imitation.validate_cube_pickup_local_aim(True, False, True)
        with self.assertRaisesRegex(ValueError, "requires --cube-autonomous-pickup and --cube-pickup-aim"):
            run_imitation.validate_cube_pickup_local_aim(True, True, False)

    def test_experimental_area_gate_requires_autonomous_pickup_and_bounds(self):
        with self.assertRaisesRegex(ValueError, "requires --cube-autonomous-pickup"):
            run_imitation.validate_cube_minimum_pickup_area(800, False)
        for invalid in (0, 20001):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "between 1 and 20000"):
                run_imitation.validate_cube_minimum_pickup_area(invalid, True)

    def test_vertical_deadband_is_opt_in_to_pickup_aim_and_bounded(self):
        args = run_imitation.parse_args([
            "--checkpoint", "unused.pt", "--cube-pickup-vertical-deadband", "0.045",
        ])
        self.assertAlmostEqual(args.cube_pickup_vertical_deadband, 0.045)
        run_imitation.validate_cube_pickup_vertical_deadband(0.045, True)
        with self.assertRaisesRegex(ValueError, "requires --cube-pickup-aim"):
            run_imitation.validate_cube_pickup_vertical_deadband(0.045, False)
        with self.assertRaisesRegex(ValueError, "between 0.005 and 0.20"):
            run_imitation.validate_cube_pickup_vertical_deadband(0.25, True)

    def test_lift_growth_then_settled_ring_confirms_without_glow(self):
        self.policy.pickup_wait = 0
        self.policy.area_before_use = 1300
        feature = "models.imitation.cube_pickup.pickup_visual_observation"
        with patch(feature, return_value=(1850, 0, (.49, .63))):
            for _ in range(3):
                self.assertEqual(self.policy.predict_with_diagnostics(None)[0], {})
        self.assertTrue(self.policy.lift_seen)
        self.assertIsNone(self.policy.stop)
        with patch(feature, return_value=(730, 0, (.5, .62))):
            for _ in range(9):
                self.assertEqual(self.policy.predict_with_diagnostics(None)[0], {})
        self.assertEqual(self.policy.stop, "pickup_visual_confirmation")
