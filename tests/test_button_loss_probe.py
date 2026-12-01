import unittest

from models.imitation.button_loss_probe import ButtonTargetLossProbe


class ButtonLossProbeTests(unittest.TestCase):
    def setUp(self):
        self.probe = ButtonTargetLossProbe(
            acquire_frames=2,
            miss_frames=3,
            max_turn_updates=6,
            mouse_step=32,
            max_wait_updates=8,
        )
        self.visible = {"x": 0.60, "confidence": 0.9}
        self.ready = {
            "carrying": True,
            "release_pending": False,
            "controller_stopped": False,
        }

    def test_waits_for_trusted_button_before_mouse_only_probe(self):
        low = {"x": 0.6, "confidence": 0.59}
        self.assertIsNone(self.probe.step(low, **self.ready).action)
        self.assertIsNone(self.probe.step(self.visible, **self.ready).action)
        self.assertEqual(
            self.probe.step(self.visible, **self.ready).action,
            {"mouse_dx": 32},
        )
        self.assertEqual(self.probe.phase, "calibrating_turn_direction")

    def test_calibrates_away_direction_then_finishes_after_three_misses(self):
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        # The first positive mouse step moved the target farther from center.
        self.assertEqual(
            self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready).action,
            {"mouse_dx": 32},
        )
        self.assertEqual(self.probe.turn_direction, 1)
        self.assertEqual(
            self.probe.step(None, **self.ready).action,
            {"mouse_dx": 32},
        )
        self.probe.step(None, **self.ready)
        done = self.probe.step(None, **self.ready)
        self.assertIsNone(done.action)
        self.assertEqual(done.diagnostics["phase"], "complete")
        self.assertEqual(done.diagnostics["stop_reason"], "button_absent_for_required_frames")

    def test_reverses_calibrated_direction_if_target_moves_toward_center(self):
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        result = self.probe.step({"x": 0.57, "confidence": 0.9}, **self.ready)
        self.assertEqual(result.action, {"mouse_dx": -32})
        self.assertEqual(self.probe.turn_direction, -1)

    def test_turn_limit_is_bounded_and_reports_target_still_visible(self):
        self.probe = ButtonTargetLossProbe(
            acquire_frames=1, miss_frames=3, max_turn_updates=2, mouse_step=16,
        )
        self.probe.step(self.visible, **self.ready)
        self.probe.step({"x": 0.7, "confidence": 0.9}, **self.ready)
        result = self.probe.step({"x": 0.8, "confidence": 0.9}, **self.ready)
        self.assertIsNone(result.action)
        self.assertEqual(result.diagnostics["stop_reason"], "turn_bound_reached_before_target_loss")

    def test_probe_aborts_without_actions_after_release_or_controller_stop(self):
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        result = self.probe.step(
            self.visible, carrying=True, release_pending=True, controller_stopped=False,
        )
        self.assertIsNone(result.action)
        self.assertEqual(result.diagnostics["stop_reason"], "controller_state_changed_before_target_loss")

    def test_untrusted_or_invalid_candidates_do_not_arm_probe(self):
        candidates = (
            None,
            {"x": 0.6, "confidence": 0.2},
            {"x": float("nan"), "confidence": 0.9},
            {"x": 1.2, "confidence": 0.9},
        )
        for candidate in candidates:
            self.assertIsNone(self.probe.step(candidate, **self.ready).action)
        self.assertEqual(self.probe.phase, "waiting_for_tracked_button")


if __name__ == "__main__":
    unittest.main()
