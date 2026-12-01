import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.analysis.analyze_counterbalanced_replay as analyzer


class CounterbalancedReviewTests(unittest.TestCase):
    def make_report(self, root):
        attempts = []
        for pair, order in enumerate(analyzer.ORDER, 1):
            for slot, encoding in enumerate(order, 1):
                directory = root / f"{pair:02d}_{slot}_{encoding}"
                directory.mkdir(exist_ok=True)
                log = directory / "attempt.jsonl"
                metadata = {
                    "type": "metadata",
                    "policy_kind": "expert_replay",
                    "replay_input_guard_requested": True,
                    "expert_replay": {
                        "encoding": encoding,
                        "source_manifest_sha256": "source-hash",
                        "experimental_decoder": None,
                    },
                }
                ownership_armed = {
                    "type": "replay_input_ownership",
                    "status": "armed_physical_controls_released",
                    "fixture_slot": [pair, slot],
                }
                ownership_end = {
                    "type": "replay_input_ownership",
                    "status": "verified_until_control_end",
                    "fixture_slot": [pair, slot],
                }
                log.write_text(
                    "\n".join(
                        json.dumps(row)
                        for row in (metadata, ownership_armed, ownership_end)
                    )
                    + "\n"
                )
                attempts.append(
                    {
                        "pair": pair,
                        "slot": slot,
                        "encoding": encoding,
                        "directory": str(directory),
                        "log": str(log),
                        "log_sha256": analyzer.sha256(log),
                        "outcome": "goal_reached"
                        if encoding == "raw"
                        else "expert_replay_exhausted",
                    }
                )
        plan = {
            "schema": "shionn_counterbalanced_replay_plan_v1",
            "source_manifest_sha256": "source-hash",
            "raw_reference_sha256": "reference-hash",
            "experimental_decoder": None,
            "order": [list(pair) for pair in analyzer.ORDER],
            "input_guard_required": True,
            "training_approved": False,
            "historical_trials_included": False,
        }
        plan_file = root / "frozen_plan.json"
        plan_file.write_text(json.dumps(plan))
        return {
            "schema": "shionn_counterbalanced_replay_report_v1",
            "status": "completed_pending_review",
            "plan": plan,
            "plan_file": str(plan_file),
            "plan_sha256": analyzer.sha256(plan_file),
            "attempts": attempts,
        }

    def test_reviews_only_complete_fixed_counterbalanced_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session"
            session.mkdir()
            report = self.make_report(session)
            (session / "report.json").write_text(json.dumps(report))

            def summarize(records):
                encoding = next(
                    row for row in records if row.get("type") == "metadata"
                )["expert_replay"]["encoding"]
                return {
                    "outcome": "goal_reached"
                    if encoding == "raw"
                    else "expert_replay_exhausted",
                    "invalid_evidence": [],
                    "unknown_evidence": [],
                    "camera_response_windows": [],
                    "source_manifest_sha256": "source-hash",
                }

            with (
                patch.object(analyzer, "summarize", side_effect=summarize),
                patch.object(analyzer, "compare", return_value={"position": 1.0}),
                patch(
                    "sys.argv",
                    [
                        "analyze",
                        "--session",
                        str(session),
                        "--output",
                        str(root / "review.json"),
                    ],
                ),
            ):
                self.assertEqual(analyzer.main(), 0)
            output = json.loads((root / "review.json").read_text())
            self.assertEqual(
                output["counts"]["raw"], {"goal_reached": 4, "attempts": 4}
            )
            self.assertEqual(
                output["counts"]["binned"], {"goal_reached": 0, "attempts": 4}
            )
            self.assertFalse(output["training_approved"])
            self.assertEqual(output["status"], "pending_manual_video_and_route_review")

    def test_rejects_incomplete_or_reordered_block_without_writing_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session"
            session.mkdir()
            report = self.make_report(session)
            report["attempts"].pop()
            (session / "report.json").write_text(json.dumps(report))
            output = root / "review.json"
            with (
                patch(
                    "sys.argv",
                    ["analyze", "--session", str(session), "--output", str(output)],
                ),
                self.assertRaisesRegex(ValueError, "Complete fixed eight-attempt"),
            ):
                analyzer.main()
            self.assertFalse(output.exists())

            report = self.make_report(session)
            report["attempts"][0]["encoding"] = "binned"
            (session / "report.json").write_text(json.dumps(report))
            with (
                patch(
                    "sys.argv",
                    ["analyze", "--session", str(session), "--output", str(output)],
                ),
                self.assertRaisesRegex(ValueError, "order changed"),
            ):
                analyzer.main()
            self.assertFalse(output.exists())

    def test_rejects_tampered_saved_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session = root / "session"
            session.mkdir()
            report = self.make_report(session)
            output = root / "review.json"
            Path(report["plan_file"]).write_text("{}\n")
            (session / "report.json").write_text(json.dumps(report))
            with (
                patch("sys.argv", ["analyze", "--session", str(session), "--output", str(root / "review.json")]),
                self.assertRaisesRegex(ValueError, "fingerprint changed"),
            ):
                analyzer.main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
