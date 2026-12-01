import unittest
from unittest.mock import patch

import cv2
import numpy as np

from models.imitation.cube_carry import CubeCarry
from models.imitation.memory_aware_carry import MemoryAwareCubeCarry
import run_imitation


class MemoryAwareCubeCarryTests(unittest.TestCase):
    def test_cli_exposes_memory_variant_flag(self):
        args = run_imitation.parse_args([
            "--checkpoint", "unused.pt", "--cube-visual-memory",
        ])
        self.assertTrue(args.cube_visual_memory)

    def test_cli_exposes_early_carry_correction_flag(self):
        args = run_imitation.parse_args([
            "--checkpoint", "unused.pt", "--cube-early-carry-correction",
        ])
        self.assertTrue(args.cube_early_carry_correction)

    def test_cli_exposes_controlled_button_loss_probe(self):
        args = run_imitation.parse_args([
            "--checkpoint", "unused.pt", "--cube-button-loss-probe",
        ])
        self.assertTrue(args.cube_button_loss_probe)
        fingerprints = run_imitation.cube_policy_source_fingerprints(
            visual_memory=False, button_loss_probe=True,
        )
        self.assertIn("models/imitation/button_loss_probe.py", fingerprints)

    @staticmethod
    def policy():
        policy = MemoryAwareCubeCarry.__new__(MemoryAwareCubeCarry)
        policy.reset()
        policy.carrying = True
        policy.exit_check = False
        policy.near_button = False
        policy.button_missing = 0
        return policy

    @staticmethod
    def frame(with_button):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        if with_button:
            cv2.rectangle(frame, (100, 250), (180, 285), (0, 0, 255), -1)
        return frame

    def test_visible_button_memory_is_saved_without_replacing_base_controller(self):
        policy = self.policy()
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, {"carry": {}})
        ):
            _, visible_info = policy.predict_with_diagnostics(self.frame(True))
            self.assertTrue(visible_info["visual_memory"]["button_visible"])
            self.assertEqual(policy.button_reacquirer.updates, 0)

            action, missing_info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(action, {})
        self.assertFalse(missing_info["visual_memory"]["button_visible"])
        self.assertEqual(missing_info["visual_memory"]["reacquisition_updates"], 0)
        self.assertTrue(missing_info["visual_memory"]["reacquisition_deferred_for_base_controller"])
        self.assertNotIn("move_w", action)
        self.assertNotIn("use", action)

    def test_missing_button_preserves_base_carry_action_until_budget(self):
        policy = self.policy()
        base_action = {"move_w": 1}
        with patch.object(
            CubeCarry, "predict_with_diagnostics",
            return_value=(base_action, {"carry": {}}),
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertIs(action, base_action)
        self.assertFalse(info["visual_memory"]["reacquisition_active"])
        self.assertTrue(info["visual_memory"]["reacquisition_deferred_for_base_controller"])
        self.assertEqual(policy.button_reacquirer.updates, 0)

    def test_memory_takes_over_after_three_misses_before_blind_base_sweep(self):
        policy = self.policy()
        policy.button_side = 1
        policy.button_missing = 3
        policy.visual_memory.observe("pressure_button", 0.2, 0.9)
        base_action = {"mouse_dx": -24}
        with patch.object(
            CubeCarry, "predict_with_diagnostics",
            return_value=(base_action, {"carry": {}}),
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(action, {"mouse_dx": 32})
        self.assertTrue(info["visual_memory"]["reacquisition_active"])
        self.assertEqual(info["visual_memory"]["reacquisition_updates"], 1)
        self.assertFalse(
            info["visual_memory"]["reacquisition_deferred_for_base_controller"]
        )

    def test_memory_search_continues_after_base_button_occlusion_budget(self):
        policy = self.policy()
        policy.button_missing = 17
        policy.stop = "button_occlusion_budget"
        policy.visual_memory.observe("pressure_button", 0.2, 0.9)
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, {"carry": {}})
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertIsNone(policy.stop)
        self.assertEqual(action, {"mouse_dx": 32})
        self.assertTrue(info["visual_memory"]["reacquisition_active"])
        self.assertEqual(info["visual_memory"]["reacquisition_updates"], 1)
        self.assertIsNone(info["approach_stop"])

    def test_memory_search_can_recover_pad_after_base_near_placement_stop(self):
        policy = self.policy()
        policy.near_button = True
        policy.button_missing = 4
        policy.stop = "button_occluded_near_placement"
        policy.visual_memory.observe("pressure_button", 0.2, 0.9)
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, {"carry": {}})
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertIsNone(policy.stop)
        self.assertEqual(action, {"mouse_dx": 32})
        self.assertTrue(info["visual_memory"]["reacquisition_active"])
        self.assertEqual(info["visual_memory"]["reacquisition_updates"], 1)
        self.assertIsNone(info["approach_stop"])

    def test_memory_search_resumes_repeated_correction_occlusion_stop(self):
        policy = self.policy()
        policy.carry_correction_turn = 28
        policy.button_missing = 3
        policy.button_side = 1
        policy.stop = "carry_correction_repeated_occlusion"
        policy.visual_memory.observe("pressure_button", 0.2, 0.9)
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, {"carry": {}})
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertIsNone(policy.stop)
        self.assertEqual(action, {"mouse_dx": 32})
        self.assertTrue(info["visual_memory"]["reacquisition_active"])
        self.assertEqual(info["visual_memory"]["reacquisition_updates"], 1)
        self.assertIsNone(info["approach_stop"])

    def test_memory_search_does_not_clear_unrelated_base_stop(self):
        policy = self.policy()
        policy.button_missing = 17
        policy.stop = "carry_state_lost"
        policy.visual_memory.observe("pressure_button", 0.2, 0.9)
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, {"carry": {}})
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(policy.stop, "carry_state_lost")
        self.assertEqual(action, {})
        self.assertFalse(info["visual_memory"]["reacquisition_active"])
        self.assertEqual(info["visual_memory"]["reacquisition_updates"], 0)

    def test_button_is_remembered_during_cube_approach_before_pickup(self):
        policy = self.policy()
        policy.carrying = False
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, {"pickup": {}})
        ):
            _, info = policy.predict_with_diagnostics(self.frame(True))
        record = policy.visual_memory.get("pressure_button")
        self.assertIsNotNone(record)
        self.assertTrue(info["visual_memory"]["button_visible"])
        self.assertEqual(record.state, "visually_detected")

    def test_cube_memory_tracks_bearing_and_target_loss_after_camera_turn(self):
        policy = self.policy()
        policy.carrying = False
        detections = [
            ({"mouse_dx": 24}, {"cube": {"confidence": 0.9, "x": 0.7}}),
            ({}, {}),
        ]
        with patch.object(
            CubeCarry, "predict_with_diagnostics", side_effect=detections,
        ):
            _, visible_info = policy.predict_with_diagnostics(self.frame(False))
            _, lost_info = policy.predict_with_diagnostics(self.frame(False))

        visible = visible_info["visual_memory"]["cube"]
        self.assertTrue(visible["visible"])
        self.assertAlmostEqual(visible["bearing"], 0.2)
        self.assertEqual(visible["state"], "grounded")
        lost = lost_info["visual_memory"]["cube"]
        self.assertFalse(lost["visible"])
        self.assertIsNone(lost["bearing"])
        self.assertTrue(lost["needs_reacquisition"])
        self.assertEqual(lost["state"], "grounded")

    def test_visible_cube_can_resume_one_exhausted_approach_recovery(self):
        policy = self.policy()
        policy.carrying = False
        policy.acquired = True
        policy.cube_memory_tracking = True
        policy.stop = "recovery_budget"
        visible = {"cube": {"confidence": 0.566, "x": 0.5375}}
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, visible),
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(action, {})
        self.assertIsNone(policy.stop)
        self.assertEqual(policy.cube_recovery_budget_resumes, 1)
        self.assertEqual(info["visual_memory"]["cube_recovery_budget_resumes"], 1)
        self.assertIsNone(info["approach_stop"])

        policy.stop = "recovery_budget"
        with patch.object(
            CubeCarry, "predict_with_diagnostics", return_value=({}, visible),
        ):
            _, capped_info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(policy.stop, "recovery_budget")
        self.assertEqual(policy.cube_recovery_budget_resumes, 1)
        self.assertEqual(capped_info["approach_stop"], "recovery_budget")

    def test_cube_reacquisition_waits_for_local_pickup_confirmation(self):
        policy = self.policy()
        policy.carrying = False
        policy.acquired = True
        policy.cube_memory_tracking = True
        policy.near_frames = 2
        pickup_diagnostics = {
            "near_blue_area": 976,
            "stationary_frames": 2,
            "observation_frames_after_use": None,
        }
        with patch.object(
            CubeCarry, "predict_with_diagnostics",
            return_value=({}, {"pickup": pickup_diagnostics}),
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(action, {})
        self.assertTrue(
            info["visual_memory"]["cube_reacquisition_suppressed_for_pickup"]
        )
        self.assertFalse(info["visual_memory"]["cube_reacquisition_active"])
        self.assertEqual(info["visual_memory"]["cube_reacquisition_updates"], 0)

    def test_cube_reacquisition_waits_after_use_for_pickup_visual_receipt(self):
        policy = self.policy()
        policy.carrying = False
        policy.acquired = True
        policy.cube_memory_tracking = True
        policy.pickup_wait = 3
        with patch.object(
            CubeCarry, "predict_with_diagnostics",
            return_value=({}, {"pickup": {"observation_frames_after_use": 3}}),
        ):
            action, info = policy.predict_with_diagnostics(self.frame(False))

        self.assertEqual(action, {})
        self.assertTrue(
            info["visual_memory"]["cube_reacquisition_suppressed_for_pickup"]
        )
        self.assertFalse(info["visual_memory"]["cube_reacquisition_active"])
        self.assertEqual(info["visual_memory"]["cube_reacquisition_updates"], 0)

    def test_pickup_confirmation_updates_cube_memory_state_and_keeps_last_bearing(self):
        policy = self.policy()
        policy.carrying = False
        detections = [
            ({}, {"cube": {"confidence": 0.9, "x": 0.7}}),
            ({}, {"carry_transition": "pickup_confirmed"}),
        ]
        with patch.object(
            CubeCarry, "predict_with_diagnostics", side_effect=detections,
        ):
            policy.predict_with_diagnostics(self.frame(False))
            _, info = policy.predict_with_diagnostics(self.frame(False))

        cube = info["visual_memory"]["cube"]
        self.assertEqual(cube["state"], "held")
        self.assertFalse(cube["visible"])
        self.assertAlmostEqual(cube["bearing"], 0.2)

    def test_supported_held_cube_ring_refreshes_visual_memory(self):
        policy = self.policy()
        with (
            patch.object(
                CubeCarry, "predict_with_diagnostics",
                return_value=({}, {"carry": {
                    "held_ring_supported": True,
                    "held_ring": (0.62, 0.64),
                }}),
            ),
        ):
            _, info = policy.predict_with_diagnostics(self.frame(False))

        cube = info["visual_memory"]["cube"]
        self.assertTrue(cube["visible"])
        self.assertAlmostEqual(cube["bearing"], 0.12)
        self.assertEqual(cube["state"], "held")
        self.assertAlmostEqual(cube["confidence"], 0.8)

    def test_unsupported_held_cube_ring_does_not_refresh_memory(self):
        policy = self.policy()
        policy.visual_memory.observe("cube", 0.1, 0.8, state="held")
        with patch.object(
            CubeCarry, "predict_with_diagnostics",
            return_value=({}, {"carry": {
                "held_ring_supported": False,
                "held_ring": (0.62, 0.64),
            }}),
        ):
            _, info = policy.predict_with_diagnostics(self.frame(False))

        cube = info["visual_memory"]["cube"]
        self.assertFalse(cube["visible"])
        self.assertAlmostEqual(cube["bearing"], 0.1)
        self.assertEqual(cube["state"], "held")

    def test_near_placement_pitch_reveal_is_not_replaced_by_blind_scan(self):
        policy = self.policy()
        policy.near_button = True
        with patch.object(
            CubeCarry,
            "predict_with_diagnostics",
            return_value=({"mouse_dy": 16}, {"carry": {}}),
        ):
            action, _ = policy.predict_with_diagnostics(self.frame(False))
        self.assertEqual(action, {"mouse_dy": 16})

    def test_focus_reset_clears_visual_memory_and_stops_policy(self):
        policy = self.policy()
        self.assertEqual(policy.button_reacquirer.max_updates, 48)
        policy.visual_memory.observe("pressure_button", -0.2, 0.9)
        policy.reset_memory()
        self.assertIsNone(policy.visual_memory.get("pressure_button"))
        self.assertEqual(policy.stop, "focus_interrupted")


if __name__ == "__main__":
    unittest.main()
