import unittest
from unittest.mock import Mock

from scripts.analysis.analyze_replay_order import stats
from wrapper import Portal2Controller


class ReplayResetTests(unittest.TestCase):
    def test_unknown_held_state_is_released_explicitly(self):
        controller = Portal2Controller(log_file=None)
        controller.send_command = Mock(return_value=True)
        controller.ui = Mock()
        self.assertTrue(controller.clear_replay_inputs())
        self.assertEqual(controller.send_command.call_count, 9)
        sent = [c.args[0] for c in controller.send_command.call_args_list]
        self.assertIn("-forward", sent)
        self.assertIn("-attack", sent)
        self.assertIn("-duck", sent)
        self.assertEqual(controller.ui.write.call_count, 4)
        self.assertIsNone(controller.last_replay_release["game_consumed"])
        self.assertTrue(all(v == 0 for v in controller._policy_action_state.values()))

    def test_failed_release_is_not_marked_released(self):
        controller = Portal2Controller(log_file=None)
        controller._policy_action_state = {
            "move_w": 1,
            "move_a": 0,
            "move_s": 0,
            "move_d": 0,
            "jump": 0,
            "use": 0,
            "fire_left": 0,
            "fire_right": 0,
        }
        controller.send_command = Mock(side_effect=lambda cmd: cmd != "-forward")
        self.assertFalse(controller.clear_replay_inputs())
        self.assertEqual(controller._policy_action_state["move_w"], 1)

    def test_original_transition_only_release_behavior_is_preserved(self):
        controller = Portal2Controller(log_file=None)
        controller.send_command = Mock(return_value=True)
        controller.release_policy_actions()
        controller.send_command.assert_not_called()

    def test_video_summary_ignores_missing_first_change(self):
        self.assertIsNone(stats([None]))
        self.assertEqual(stats([None, 0, 2])["median"], 1)


if __name__ == "__main__":
    unittest.main()


class ResetProbePlanTests(unittest.TestCase):
    def test_reversed_order_is_explicit_and_invalid_conditions_rejected(self):
        import scripts.experiments.run_reset_release_probe as probe

        self.assertEqual(
            probe.probe_conditions({"conditions": [True, False, False, True]}),
            (True, False, False, True),
        )
        for invalid in ([True, False], [1, False, False, True], [True] * 4):
            with self.assertRaises(ValueError):
                probe.probe_conditions({"conditions": invalid})

    def test_only_release_flag_varies_between_conditions(self):
        from pathlib import Path
        from unittest.mock import patch

        import scripts.experiments.run_reset_release_probe as probe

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
        self.assertEqual([a["clear_inputs"] for a in items], [False, True, True, False])
        for a in items:
            self.assertEqual("--replay-clear-inputs" in a["command"], a["clear_inputs"])
            self.assertIn("--no-launch", a["command"])
            self.assertIn("--replay-input-guard", a["command"])
            self.assertEqual(
                a["command"][a["command"].index("--replay-encoding") + 1], "binned"
            )

    def test_execute_requires_frozen_plan_before_device_access(self):
        import scripts.experiments.run_reset_release_probe as probe

        with self.assertRaises(SystemExit):
            probe.main(["--execute"])


class ResetProbeExecutionTests(unittest.TestCase):
    def test_wrong_release_condition_stops_without_running_later_attempts(self):
        import contextlib
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import scripts.experiments.run_reset_release_probe as probe

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = {
                "directory": str(root / "source"),
                "metadata": {
                    "map": "dataset_test1",
                    "oracle": {
                        "checkpoint": str(root / "model" / "best.pt"),
                        "port": 8020,
                        "capture": {"width": 1920, "height": 1080, "output": "DP-1"},
                    },
                },
                "actions": [{}] * 320,
            }
            plan = {
                "source": source["directory"],
                "raw_reference": "/reference",
                "source_manifest_sha256": "sourcehash",
                "experimental_decoder": None,
            }
            planfile = root / "plan.json"
            planfile.write_text(json.dumps(plan))
            records = [
                {
                    "type": "metadata",
                    "policy_kind": "expert_replay",
                    "replay_input_guard_requested": True,
                    "expert_replay": {
                        "encoding": "binned",
                        "source_manifest_sha256": "sourcehash",
                        "experimental_decoder": None,
                    },
                },
                {
                    "type": "replay_input_ownership",
                    "status": "verified_until_control_end",
                },
                {"type": "replay_reset", "phase": "input_release", "submitted": True},
            ]

            def run(command, mouse):
                directory = Path(command[command.index("--recording-dir") + 1])
                directory.mkdir(parents=True)
                (directory / "attempt.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in records)
                )
                return 0

            def inspect(directory):
                return "goal_reached", directory / "attempt.jsonl", None

            with (
                patch.object(probe, "plan_for", return_value=plan),
                patch.object(probe, "load_source", return_value=source),
                patch.object(
                    probe,
                    "summarize",
                    return_value={"invalid_evidence": [], "unknown_evidence": []},
                ),
                patch(
                    "run_model_sequence.persistent_virtual_mouse",
                    return_value=contextlib.nullcontext(object()),
                ),
                patch(
                    "run_model_sequence.run_persistent_attempt", side_effect=run
                ) as execute,
                patch("run_model_sequence.inspect_attempt", side_effect=inspect),
                self.assertRaisesRegex(ValueError, "Release condition mismatch"),
            ):
                probe.main(
                    [
                        "--plan",
                        str(planfile),
                        "--execute",
                        "--recording-root",
                        str(root / "outputs"),
                    ]
                )
            self.assertEqual(execute.call_count, 1)
            report = json.loads(
                next((root / "outputs").glob("*/report.json")).read_text()
            )
            self.assertEqual(report["status"], "stopped_invalid_or_interrupted")
            self.assertEqual(len(report["attempts"]), 1)
