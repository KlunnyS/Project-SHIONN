import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.analysis.analyze_reset_release_probe as audit


class ResetReviewTests(unittest.TestCase):
    def report(self, root):
        plan = {
            "schema": "shionn_reset_release_probe_v1",
            "conditions": [False, True, True, False],
            "training_approved": False,
        }
        path = root / "plan.json"
        path.write_text(json.dumps(plan))
        return {
            "schema": "shionn_reset_release_probe_report_v1",
            "status": "completed_pending_review",
            "plan": plan,
            "plan_file": str(path),
            "plan_sha256": audit.sha256(path),
            "attempts": [
                {"index": i, "clear_inputs": clear, "encoding": "binned"}
                for i, clear in enumerate((False, True, True, False), 1)
            ],
        }

    def test_changed_or_partial_frozen_block_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            report = self.report(Path(temp))
            audit.validate_report(report)
            partial = copy.deepcopy(report)
            partial["attempts"].pop()
            with self.assertRaisesRegex(ValueError, "Four fixed"):
                audit.validate_report(partial)
            changed = copy.deepcopy(report)
            changed["attempts"][0]["clear_inputs"] = True
            with self.assertRaisesRegex(ValueError, "Four fixed"):
                audit.validate_report(changed)
            Path(report["plan_file"]).write_text("{}")
            with self.assertRaisesRegex(ValueError, "Frozen plan changed"):
                audit.validate_report(report)

    def test_unexpected_release_and_skipped_source_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "attempt.jsonl"
            log.write_text("fixture")
            item = {
                "log": str(log),
                "log_sha256": audit.sha256(log),
                "clear_inputs": False,
                "outcome": "goal_reached",
            }
            rows = [
                {"type": "replay_input_ownership", "status": s}
                for s in (
                    "armed_physical_controls_released",
                    "verified_until_control_end",
                )
            ]
            review = {
                "invalid_evidence": [],
                "unknown_evidence": [],
                "outcome": "goal_reached",
            }
            with (
                patch.object(audit, "verify_attempt_provenance"),
                patch.object(audit, "summarize", return_value=review),
            ):
                with self.assertRaisesRegex(ValueError, "Release condition"):
                    audit.validate_attempt(
                        {"source_frames": 2},
                        item,
                        rows
                        + [
                            {
                                "type": "replay_reset",
                                "phase": "input_release",
                                "submitted": True,
                            }
                        ],
                    )
                with self.assertRaisesRegex(ValueError, "Source action indices"):
                    audit.validate_attempt({"source_frames": 2}, item, rows)
                ticks = [
                    {
                        "type": "tick",
                        "policy": {
                            "expert_replay": {"phase": "source", "source_frame": i}
                        },
                    }
                    for i in range(2)
                ]
                self.assertEqual(
                    audit.validate_attempt({"source_frames": 2}, item, rows + ticks),
                    review,
                )


if __name__ == "__main__":
    unittest.main()
