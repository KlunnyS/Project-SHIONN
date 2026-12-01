import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.experiments.run_counterbalanced_replay as runner

SOURCE = {
    "directory": "/not-real/source",
    "manifest_sha256": "sourcehash",
    "metadata": {
        "map": "dataset_test1",
        "oracle": {
            "checkpoint": "/not-real/model/best.pt",
            "port": 8020,
            "capture": {"width": 1920, "height": 1080, "output": "DP-1"},
        },
    },
    "actions": [{}] * 80,
}
REVIEW = {
    "encoding": "raw",
    "outcome": "goal_reached",
    "source_manifest_sha256": "sourcehash",
    "invalid_evidence": [],
    "unknown_evidence": [],
}


class CounterbalancedTests(unittest.TestCase):
    def patches(self):
        stack = contextlib.ExitStack()
        stack.enter_context(patch.object(runner, "load_source", return_value=SOURCE))
        stack.enter_context(
            patch.object(
                runner, "event_script_fingerprints", return_value={"fake": "hash"}
            )
        )
        stack.enter_context(patch.object(runner, "read_records", return_value=[]))
        stack.enter_context(patch.object(runner, "summarize", return_value=REVIEW))
        stack.enter_context(patch("builtins.print"))
        return stack

    def test_plan_only_creates_only_explicit_plan_and_no_input(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            root = Path(tmp)
            reference = root / "raw.jsonl"
            reference.write_text("reference")
            plan = root / "plan.json"
            output = root / "output"
            with patch("run_model_sequence.persistent_virtual_mouse") as mouse:
                self.assertEqual(
                    runner.main(
                        [
                            "--episode",
                            "/source",
                            "--raw-reference",
                            str(reference),
                            "--write-plan",
                            str(plan),
                            "--recording-root",
                            str(output),
                        ]
                    ),
                    0,
                )
                mouse.assert_not_called()
            self.assertTrue(plan.is_file())
            self.assertFalse(output.exists())
            frozen = json.loads(plan.read_text())
            self.assertEqual(
                frozen["order"],
                [
                    ["raw", "binned"],
                    ["binned", "raw"],
                    ["binned", "raw"],
                    ["raw", "binned"],
                ],
            )
            self.assertIn("models/imitation/mouse_bins.py", frozen["code_sha256"])
            commands = runner.commands(frozen, root / "session")
            self.assertEqual(len(commands), 8)
            self.assertTrue(
                all(
                    "--replay-input-guard" in a["command"]
                    and "--no-launch" in a["command"]
                    for a in commands
                )
            )
            with self.assertRaises(FileExistsError):
                runner.main(
                    [
                        "--episode",
                        "/source",
                        "--raw-reference",
                        str(reference),
                        "--write-plan",
                        str(plan),
                    ]
                )

    def test_frozen_plan_rejects_contract_change_and_failed_raw_reference(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            reference = Path(tmp) / "raw.jsonl"
            reference.write_text("reference")
            plan = runner.build_plan("/source", reference)
            plan["fps"] = 12
            with self.assertRaisesRegex(ValueError, "Frozen experiment"):
                runner.revalidate(plan)
            bad = {**REVIEW, "outcome": "expert_replay_exhausted"}
            with patch.object(runner, "summarize", return_value=bad):
                with self.assertRaisesRegex(ValueError, "successful raw"):
                    runner.build_plan("/source", reference)

    def test_valid_noncompletion_is_retained_in_all_eight_fixed_slots(self):
        with tempfile.TemporaryDirectory() as tmp, self.patches():
            root = Path(tmp)
            reference = root / "raw.jsonl"
            reference.write_text("reference")
            plan = runner.build_plan("/source", reference)
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))

            def run(command, mouse):
                directory = Path(command[command.index("--recording-dir") + 1])
                directory.mkdir(parents=True)
                encoding = command[command.index("--replay-encoding") + 1]
                records = [
                    {
                        "type": "metadata",
                        "policy_kind": "expert_replay",
                        "replay_input_guard_requested": True,
                        "expert_replay": {
                            "encoding": encoding,
                            "source_manifest_sha256": "sourcehash",
                            "experimental_decoder": None,
                        },
                    },
                    {
                        "type": "replay_input_ownership",
                        "status": "verified_until_control_end",
                    },
                ]
                (directory / "attempt.jsonl").write_text(
                    "\n".join(json.dumps(r) for r in records)
                )
                return 0

            def read(path):
                if Path(path) == reference:
                    return []
                return [json.loads(s) for s in Path(path).read_text().splitlines()]

            def inspect(directory):
                return "expert_replay_exhausted", directory / "attempt.jsonl", None

            with (
                patch.object(runner, "read_records", side_effect=read),
                patch(
                    "run_model_sequence.persistent_virtual_mouse",
                    return_value=contextlib.nullcontext(object()),
                ),
                patch(
                    "run_model_sequence.run_persistent_attempt", side_effect=run
                ) as call,
                patch("run_model_sequence.inspect_attempt", side_effect=inspect),
            ):
                self.assertEqual(
                    runner.main(
                        [
                            "--plan",
                            str(plan_path),
                            "--execute",
                            "--recording-root",
                            str(root / "output"),
                        ]
                    ),
                    0,
                )
                self.assertEqual(call.call_count, 8)
            report = json.loads(
                next((root / "output").glob("*/report.json")).read_text()
            )
            self.assertEqual(len(report["attempts"]), 8)
            self.assertEqual(report["status"], "completed_pending_review")

    def test_wrong_source_or_decoder_or_external_log_rejected(self):
        plan = {"source_manifest_sha256": "sourcehash", "experimental_decoder": None}
        attempt = {"encoding": "raw", "directory": "/output/raw"}
        records = [
            {
                "type": "metadata",
                "policy_kind": "expert_replay",
                "replay_input_guard_requested": True,
                "expert_replay": {
                    "encoding": "raw",
                    "source_manifest_sha256": "sourcehash",
                },
            }
        ]
        runner.verify_attempt_provenance(
            plan, attempt, records, "/output/raw/attempt.jsonl"
        )
        with self.assertRaisesRegex(ValueError, "outside"):
            runner.verify_attempt_provenance(
                plan, attempt, records, "/elsewhere/log.jsonl"
            )
        records[0]["expert_replay"]["source_manifest_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "provenance"):
            runner.verify_attempt_provenance(
                plan, attempt, records, "/output/raw/attempt.jsonl"
            )

    def test_execution_requires_saved_plan(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            runner.main(
                ["--episode", "/source", "--raw-reference", "/raw", "--execute"]
            )

    def test_experimental_policy_profile_rejects_other_fps_before_game_access(self):
        import run_imitation

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "best.pt"
            checkpoint.touch()
            with patch.object(run_imitation, "is_game_running") as game:
                with self.assertRaisesRegex(ValueError, "24Hz"):
                    run_imitation.main(
                        [
                            "--checkpoint",
                            str(checkpoint),
                            "--fps",
                            "30",
                            "--model-fps",
                            "30",
                            "--experimental-mouse-decoder-manifest",
                            str(Path(tmp) / "decoder.json"),
                            "--experimental-mouse-decoder-id",
                            "signed_median",
                        ]
                    )
                game.assert_not_called()
