import unittest
from unittest.mock import Mock, patch

from live_input_telemetry import CameraTelemetry


class CameraPositionAuditTests(unittest.TestCase):
    def test_fresh_bracketed_pose_logs_evaluator_position(self):
        log = Mock()
        telemetry = CameraTelemetry(Mock(), log)
        with patch("live_input_telemetry.time.monotonic", return_value=10):
            telemetry.request(0)
        marker = telemetry.pending["marker"]
        with patch("live_input_telemetry.time.monotonic", return_value=10.1):
            telemetry.consume(
                f"{marker}_BEGIN\nsetpos 1.5 -2 64;setang 0 90 0\n{marker}_END\n", 1
            )
        self.assertEqual(log.write.call_args.kwargs["position"], (1.5, -2.0, 64.0))
        self.assertEqual(log.write.call_args.kwargs["angles"], (0.0, 90.0, 0.0))

    def test_late_pose_does_not_become_valid_position(self):
        log = Mock()
        telemetry = CameraTelemetry(Mock(), log)
        with patch("live_input_telemetry.time.monotonic", return_value=10):
            telemetry.request(0)
        marker = telemetry.pending["marker"]
        with patch("live_input_telemetry.time.monotonic", return_value=11):
            telemetry.consume(
                f"{marker}_BEGIN\nsetpos 1 2 3;setang 0 90 0\n{marker}_END\n", 1
            )
        self.assertIsNone(log.write.call_args.kwargs["position"])
        self.assertEqual(log.write.call_args.kwargs["error"], "late_reply")
