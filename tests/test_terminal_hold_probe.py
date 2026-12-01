import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.experiments.run_terminal_hold_probe as probe
from scripts.analysis.analyze_expert_replay import summarize
from expert_action_replay import ExpertReplay
from tests import test_expert_action_replay as oracle_fixture


class TerminalHoldTests(unittest.TestCase):
    def replay(self, hold):
        source = oracle_fixture.OracleTest().source()
        source["actions"][-1].update(move_w=1, fire_left=1, mouse_dx=11, mouse_dy=-2)
        original = copy.deepcopy(source)
        with patch("expert_action_replay.load_source", return_value=source):
            policy = ExpertReplay("/unused", "raw", terminal_hold_ticks=hold)
        policy.started = True
        return policy, source, original

    def test_synthetic_hold_preserves_source_then_moves_only_for_three_ticks(self):
        policy, source, original = self.replay(3)
        n = len(policy.actions)
        with patch(
            "expert_action_replay.time.monotonic",
            side_effect=[i / 24 for i in range(n + 15)],
        ):
            rows = [policy.predict_with_diagnostics() for _ in range(n + 15)]
        self.assertEqual([a for a, _ in rows[:n]], original["actions"])
        for action, info in rows[n : n + 3]:
            self.assertEqual(action["move_w"], 1)
            self.assertEqual(sum(action.values()), 1)
            self.assertEqual(info["expert_replay"]["phase"], "terminal_hold")
            self.assertIsNone(info["expert_replay"]["source_frame"])
            self.assertIsNone(info["expert_replay"]["source_raw_action"])
        self.assertTrue(all(not any(a.values()) for a, _ in rows[n + 3 :]))
        self.assertTrue(policy.exhausted)
        self.assertEqual(source, original)
        self.assertTrue(policy.describe()["synthetic_terminal_extension"])

    def test_default_release_is_immediate_and_unchanged(self):
        policy, _, _ = self.replay(0)
        n = len(policy.actions)
        with patch(
            "expert_action_replay.time.monotonic",
            side_effect=[i / 24 for i in range(n + 1)],
        ):
            rows = [policy.predict_with_diagnostics() for _ in range(n + 1)]
        self.assertEqual(rows[-1][1]["expert_replay"]["phase"], "release_tail")
        self.assertFalse(any(rows[-1][0].values()))
        self.assertFalse(policy.describe()["synthetic_terminal_extension"])

    def test_normal_replay_scorer_rejects_synthetic_extension(self):
        with self.assertRaisesRegex(ValueError, "Synthetic terminal-hold"):
            summarize(
                [
                    {
                        "type": "metadata",
                        "policy_kind": "expert_replay",
                        "expert_replay": {"terminal_hold_ticks": 3},
                    }
                ]
            )

    def test_out_of_bounds_hold_rejected(self):
        with patch(
            "expert_action_replay.load_source",
            return_value=oracle_fixture.OracleTest().source(),
        ):
            for value in (True, 1, 4, -1):
                with self.assertRaises(ValueError):
                    ExpertReplay("/unused", "raw", terminal_hold_ticks=value)

    def test_probe_commands_fix_release_and_vary_only_hold_and_output(self):
        source = {
            "directory": "/source",
            "metadata": {
                "map": "dataset_test1",
                "oracle": {
                    "checkpoint": "/model",
                    "port": 8020,
                    "capture": {"width": 1920, "height": 1080, "output": "DP-1"},
                },
            },
            "actions": [{}] * 320,
        }
        with patch.object(probe, "load_source", return_value=source):
            items = probe.commands({"source": "/source"}, Path("/output"))
        self.assertEqual([x["terminal_hold_ticks"] for x in items], [0, 3, 3, 0])
        for x in items:
            self.assertIn("--replay-clear-inputs", x["command"])
            self.assertIn("--no-launch", x["command"])
            self.assertIn("--replay-input-guard", x["command"])

    def test_no_execute_without_frozen_plan(self):
        with self.assertRaises(SystemExit):
            probe.main(["--execute"])


if __name__ == "__main__":
    unittest.main()


class TerminalHoldValidationTests(unittest.TestCase):
    def test_extra_action_timing_and_source_identity_are_validated(self):
        def tick(i, phase):
            return {
                "type": "tick",
                "action": {"move_w": 1, "mouse_dx": 0, "mouse_dy": 0},
                "action_applied": True,
                "action_started_monotonic": i / 24,
                "frame_timing": {"age_at_action_seconds": 0.01},
                "desktop_sample": {"portal_focused": True},
                "policy": {
                    "expert_replay": {
                        "phase": phase,
                        "source_frame": i if phase == "source" else None,
                        "source_raw_action": {} if phase == "source" else None,
                        "timing_drift_seconds": 0,
                    }
                },
            }

        rows = [
            {
                "type": "metadata",
                "expert_replay": {
                    "terminal_hold_ticks": 3,
                    "synthetic_terminal_extension": True,
                },
            },
            {"type": "replay_reset", "phase": "input_release", "submitted": True},
            *[
                {"type": "replay_input_ownership", "status": s}
                for s in (
                    "armed_physical_controls_released",
                    "verified_until_control_end",
                )
            ],
            tick(0, "source"),
            tick(1, "source"),
            tick(2, "terminal_hold"),
        ]
        with (
            patch.object(probe, "verify_attempt_provenance"),
            patch.object(
                probe,
                "summarize",
                return_value={"invalid_evidence": [], "unknown_evidence": []},
            ),
        ):
            probe.validate_attempt(
                {"source_frames": 2}, {"terminal_hold_ticks": 3}, rows, "/unused"
            )
            for field, value in [("timing_drift_seconds", 999), ("source_frame", 2)]:
                bad = copy.deepcopy(rows)
                bad[-1]["policy"]["expert_replay"][field] = value
                with self.assertRaises(ValueError):
                    probe.validate_attempt(
                        {"source_frames": 2}, {"terminal_hold_ticks": 3}, bad, "/unused"
                    )
            bad = copy.deepcopy(rows)
            bad[-1]["action_started_monotonic"] = 0
            with self.assertRaisesRegex(ValueError, "scheduling"):
                probe.validate_attempt(
                    {"source_frames": 2}, {"terminal_hold_ticks": 3}, bad, "/unused"
                )
            bad = copy.deepcopy(rows)
            bad[-1]["action_started_monotonic"] += 1
            with self.assertRaisesRegex(ValueError, "scheduling"):
                probe.validate_attempt(
                    {"source_frames": 2}, {"terminal_hold_ticks": 3}, bad, "/unused"
                )
