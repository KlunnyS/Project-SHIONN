import unittest

from models.imitation.cube_loss_probe import CubeTargetLossProbe


class CubeLossProbeTests(unittest.TestCase):
    def setUp(self):
        self.probe = CubeTargetLossProbe(
            acquire_frames=2,
            settle_updates=2,
            calibration_observations=2,
            miss_frames=3,
            max_turn_updates=6,
            mouse_step=32,
            max_wait_updates=8,
            reacquisition_wait_updates=8,
        )
        self.visible = {"x": 0.60, "confidence": 0.9, "ring_area": 36}
        self.ready = {
            "acquired": True,
            "carrying": False,
            "pickup_window_active": False,
            "controller_stopped": False,
            "controller_searching": False,
        }

    def _start_turn(self):
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        self.assertEqual(self.probe.phase, "settling")
        self.probe.step(self.visible, **self.ready)
        pulse = self.probe.step(self.visible, **self.ready)
        self.assertEqual(pulse.action, {"mouse_dx": 32})
        self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready)
        return self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready)

    def test_waits_for_acquired_cube_then_induces_bounded_mouse_only_loss(self):
        not_acquired = self.probe.step(
            self.visible, **{**self.ready, "acquired": False}
        )
        self.assertIsNone(not_acquired.action)
        self.assertIsNone(self.probe.step(self.visible, **self.ready).action)
        self.assertEqual(self.probe.step(self.visible, **self.ready).action, {})
        settled = self.probe.step(self.visible, **self.ready)
        self.assertEqual(settled.action, {})
        pulse = self.probe.step(self.visible, **self.ready)
        self.assertEqual(pulse.action, {"mouse_dx": 32})
        self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready)
        calibrated = self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready)
        self.assertEqual(calibrated.action, {"mouse_dx": 32})
        self.assertEqual(calibrated.diagnostics["turn_direction"], 1)

        self.assertEqual(self.probe.step(None, **self.ready).action, {"mouse_dx": 32})
        self.assertEqual(self.probe.step(None, **self.ready).action, {"mouse_dx": 32})
        lost = self.probe.step(None, **self.ready)
        self.assertIsNone(lost.action)
        self.assertEqual(lost.diagnostics["phase"], "waiting_for_reacquisition")
        self.assertEqual(lost.diagnostics["stop_reason"], "cube_absent_for_required_frames")

    def test_reports_reacquisition_only_after_controller_search_started(self):
        self._start_turn()
        self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready)
        for _ in range(3):
            self.probe.step(None, **self.ready)
        before_search = self.probe.step(
            self.visible, **{**self.ready, "controller_searching": False}
        )
        self.assertFalse(before_search.diagnostics["reacquired_after_loss"])
        searching = self.probe.step(
            None, **{**self.ready, "controller_searching": True}
        )
        self.assertTrue(searching.diagnostics["controller_search_started"])
        false_candidate = {"x": 0.81875, "y": 0.9667, "width": 0.31,
                           "confidence": 0.5004, "ring_area": 0}
        rejected = self.probe.step(
            false_candidate, **{**self.ready, "controller_searching": False}
        )
        self.assertFalse(rejected.diagnostics["reacquired_after_loss"])
        recovered = None
        for _ in range(self.probe.reacquisition_confirm_frames):
            recovered = self.probe.step(
                self.visible, **{**self.ready, "controller_searching": False}
            )
        self.assertTrue(recovered.diagnostics["reacquired_after_loss"])
        self.assertEqual(recovered.diagnostics["stop_reason"], "cube_reacquired_after_loss")

    def test_aborts_if_pickup_window_or_carry_starts(self):
        self._start_turn()
        result = self.probe.step(
            self.visible, **{**self.ready, "pickup_window_active": True}
        )
        self.assertIsNone(result.action)
        self.assertEqual(result.diagnostics["stop_reason"], "controller_state_changed_before_cube_loss")

    def test_reports_baseline_stop_while_waiting_for_reacquisition(self):
        self._start_turn()
        self.probe.step({"x": 0.64, "confidence": 0.9}, **self.ready)
        for _ in range(3):
            self.probe.step(None, **self.ready)
        result = self.probe.step(
            None, **{**self.ready, "controller_stopped": True}
        )
        self.assertEqual(result.diagnostics["phase"], "complete")
        self.assertEqual(
            result.diagnostics["stop_reason"],
            "controller_stopped_before_cube_reacquisition",
        )

    def test_calibrates_reverse_direction(self):
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        self.probe.step({"x": 0.57, "confidence": 0.9}, **self.ready)
        result = self.probe.step({"x": 0.57, "confidence": 0.9}, **self.ready)
        self.assertEqual(result.action, {"mouse_dx": -32})
        self.assertEqual(result.diagnostics["turn_direction"], -1)

    def test_stops_when_direction_pulse_has_no_clear_visual_response(self):
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)
        self.probe.step(self.visible, **self.ready)  # calibration pulse
        self.probe.step(self.visible, **self.ready)
        result = self.probe.step(
            {"x": 0.601, "confidence": 0.9}, **self.ready
        )
        self.assertEqual(result.action, {})
        self.assertEqual(result.diagnostics["phase"], "complete")
        self.assertIsNone(result.diagnostics["turn_direction"])
        self.assertEqual(
            result.diagnostics["stop_reason"], "cube_turn_direction_unresolved"
        )

    def test_requires_consistent_calibration_support_not_a_noisy_majority(self):
        probe = CubeTargetLossProbe(
            acquire_frames=2, settle_updates=2, calibration_observations=6,
            miss_frames=3, max_turn_updates=6, mouse_step=32,
        )
        for _ in range(2):
            probe.step(self.visible, **self.ready)
        probe.step(self.visible, **self.ready)
        pulse = probe.step(self.visible, **self.ready)
        self.assertEqual(pulse.action, {"mouse_dx": 32})
        offsets = (0.13, 0.12, 0.11, 0.101, 0.097, 0.10)
        result = None
        for offset in offsets:
            result = probe.step(
                {"x": 0.5 + offset, "confidence": 0.9}, **self.ready
            )
        self.assertEqual(result.action, {})
        self.assertEqual(result.diagnostics["phase"], "complete")
        self.assertEqual(
            result.diagnostics["calibration_direction_support"],
            {"positive": 3, "negative": 1, "required": 4},
        )
        self.assertEqual(
            result.diagnostics["stop_reason"], "cube_turn_direction_unresolved"
        )

    def test_rejects_untrusted_candidates_and_has_wait_budget(self):
        for candidate in (None, {"x": 0.6, "confidence": 0.49},
                          {"x": float("nan"), "confidence": 0.9},
                          {"x": 1.1, "confidence": 0.9}):
            result = self.probe.step(candidate, **self.ready)
            self.assertIsNone(result.action)
        for _ in range(4):
            result = self.probe.step(None, **self.ready)
        self.assertEqual(result.diagnostics["phase"], "not_triggered")
        self.assertEqual(result.diagnostics["stop_reason"], "tracked_cube_not_acquired_before_wait_limit")


if __name__ == "__main__":
    unittest.main()
