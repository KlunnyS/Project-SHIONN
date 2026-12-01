import json
import tempfile
import unittest
from pathlib import Path

from scripts.analysis.replay_pickup_aim_deadband import analyze_attempt


class PickupAimDeadbandReplayTests(unittest.TestCase):
    def test_replays_logged_commands_without_changing_observations(self):
        rows = [
            {"type": "tick", "tick": 1, "policy": {"pickup_aim_active": True, "cube": {"y": .52}}, "action": {"mouse_dy": 4}},
            {"type": "tick", "tick": 2, "policy": {"pickup_aim_active": True, "cube": {"y": .51}}, "action": {"mouse_dy": 2}},
            {"type": "tick", "tick": 3, "policy": {"pickup_aim_active": True, "cube": {"y": .46}}, "action": {"mouse_dy": -8}},
            {"type": "tick", "tick": 4, "policy": {"pickup_aim_active": False, "cube": {"y": .1}}, "action": {"mouse_dy": 50}},
        ]
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "attempt.jsonl"
            log.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            result = analyze_attempt(log)
        self.assertEqual(result["pickup_aim_rows"], 3)
        self.assertEqual(result["suppressed_vertical_commands"], 3)
        self.assertEqual(result["control_sign_reversals"], 1)
        self.assertEqual(result["candidate_sign_reversals"], 0)
        self.assertEqual(result["replay_type"], "fixed_observation_postfilter")

    def test_rejects_deadband_at_or_below_control_and_out_of_bounds(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "empty.jsonl"
            log.write_text("", encoding="utf-8")
            for value in (.035, .21, float("nan")):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    analyze_attempt(log, deadband=value)


if __name__ == "__main__":
    unittest.main()
