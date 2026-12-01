import csv
import tempfile
import unittest
from pathlib import Path

from scripts.analysis.analyze_action_transitions import summarize
from models.imitation.dataset import ACTION_COLUMNS


class TransitionReportTests(unittest.TestCase):
    def report(self, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison.csv"
            fields = ["episode", "frame_idx"] + [
                p + k for p in ("expected_", "predicted_") for k in ACTION_COLUMNS
            ]
            with path.open("w") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for episode, index, action in rows:
                    row = {key: 0 for key in fields}
                    row.update(episode=episode, frame_idx=index)
                    row.update({"expected_" + k: v for k, v in action.items()})
                    writer.writerow(row)
            return summarize(path)

    def test_episode_boundaries_and_transition_groups(self):
        result = self.report(
            [
                ("a", 0, {}),
                ("a", 1, {"move_w": 1, "mouse_dx": 3}),
                ("a", 2, {"move_w": 1, "mouse_dx": -2}),
                ("b", 0, {}),
            ]
        )
        self.assertEqual(result["groups"]["first_observed_row"]["frames"], 2)
        self.assertEqual(result["groups"]["binary_change"]["frames"], 1)
        self.assertEqual(result["groups"]["binary_sustained"]["frames"], 1)
        self.assertEqual(result["groups"]["mouse_onset"]["frames"], 1)
        self.assertEqual(result["groups"]["mouse_direction_reversal"]["frames"], 1)

    def test_gap_is_excluded_not_called_transition(self):
        result = self.report([("a", 0, {}), ("a", 2, {"move_w": 1})])
        self.assertEqual(result["excluded_nonconsecutive_pairs"], 1)
        self.assertEqual(result["groups"]["binary_change"]["frames"], 0)

    def test_nonfinite_duplicate_and_nonbinary_rejected(self):
        for rows in [
            [("a", 0, {"mouse_dx": float("nan")})],
            [("a", 0, {}), ("a", 0, {})],
            [("a", 0, {"move_w": 0.5})],
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.report(rows)
