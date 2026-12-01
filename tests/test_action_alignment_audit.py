"""Known-time ownership examples, without changing production training targets."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.analysis.action_alignment_audit import (
    analyze_episode,
    candidate_index,
    motion_comparisons,
    timing_candidates,
)


def trace(count=8, episode="one"):
    return [
        dict(
            frame_idx=i,
            frame_id=i,
            episode_id=episode,
            input_discard_count=0,
            frame_received_monotonic=10 + i * 0.04 - 0.01,
            frame_sampled_monotonic=10 + i * 0.04 + 0.002,
            input_snapshot_started_monotonic=10 + i * 0.04 - 0.001,
            input_snapshot_finished_monotonic=10 + i * 0.04 + 0.001,
            **{
                k: 0
                for k in (
                    "move_w",
                    "move_a",
                    "move_s",
                    "move_d",
                    "jump",
                    "use",
                    "fire_left",
                    "fire_right",
                    "mouse_dx",
                    "mouse_dy",
                )
            },
        )
        for i in range(count)
    ]


class ActionAlignmentTests(unittest.TestCase):
    def test_positive_offsets_are_future_labels_not_prior_response(self):
        rows = trace()
        self.assertEqual([candidate_index(rows, 2, k) for k in (0, 1, 2)], [2, 3, 4])
        self.assertIsNone(candidate_index(rows, 7, 1))
        self.assertIsNone(candidate_index(rows, 6, 2))

    def test_no_episode_session_or_discard_crossing(self):
        for field, value in (
            ("episode_id", "two"),
            ("session_id", "new"),
            ("input_discard_count", 1),
            ("frame_idx", 0),
        ):
            rows = trace()
            rows[3][field] = value
            self.assertIsNone(candidate_index(rows, 2, 1))
            self.assertIsNone(candidate_index(rows, 1, 2))
        with self.assertRaises(ValueError):
            candidate_index(trace(), 0, -1)

    def test_known_events_owned_by_reset_interval_can_straddle_image_receipt(self):
        rows = trace()
        # Exact synthetic resets at 10.00,10.04,10.08; real reset instants
        # are only bracketed. Two events around receipt10.03 BOTH belong to A1.
        events = [(10.025, 3), (10.035, 7), (10.055, 11)]
        resets = [10 + i * 0.04 for i in range(len(rows))]
        for i in range(1, len(rows)):
            rows[i]["mouse_dx"] = sum(
                v for t, v in events if resets[i - 1] < t <= resets[i]
            )
        self.assertEqual(rows[1]["mouse_dx"], 10)
        self.assertEqual(rows[2]["mouse_dx"], 11)
        candidates = timing_candidates(rows)
        same = next(
            v for v in candidates["0"]["intervals"] if v["observation_row"] == 1
        )
        self.assertLess(
            same["possible_mouse_interval_relative_to_image_receipt_ms"][0], 0
        )
        self.assertGreater(
            same["possible_mouse_interval_relative_to_image_receipt_ms"][1], 0
        )
        future = next(
            v for v in candidates["1"]["intervals"] if v["observation_row"] == 1
        )
        self.assertGreater(
            future["possible_mouse_interval_relative_to_image_receipt_ms"][0], 0
        )
        self.assertLess(
            future["possible_mouse_interval_relative_to_observation_sample_ms"][0], 0
        )
        # +1 is after receipt, but starts before sample/inference availability.
        self.assertEqual(rows[candidate_index(rows, 1, 1)]["mouse_dx"], 11)

    def test_unknown_initial_and_discard_intervals_excluded(self):
        rows = trace()
        rows[4]["input_discard_count"] = 1
        rows[5]["input_discard_count"] = 1
        rows[6]["input_discard_count"] = 1
        rows[7]["input_discard_count"] = 1
        result = timing_candidates(rows)
        same = [v["target_row"] for v in result["0"]["intervals"]]
        self.assertNotIn(0, same)
        self.assertNotIn(4, same)
        for offset in result.values():
            for item in offset["intervals"]:
                a, b = item["observation_row"], item["target_row"]
                self.assertEqual(
                    rows[a]["input_discard_count"], rows[b]["input_discard_count"]
                )

    def test_comparison_offsets_share_cohort_and_handle_stationary_trace(self):
        result = motion_comparisons(trace(), [[0.0, 0.0, 0.0]] * 8)
        values = result["candidate_label_correlations_response_proxy_only"].values()
        self.assertEqual({v["common_observation_rows"] for v in values}, {5})
        self.assertTrue(
            all(
                v["incoming_horizontal_flow_vs_mouse_dx_correlation"] is None
                for v in values
            )
        )

    def test_source_video_length_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            ep = Path(tmp)
            (ep / "actions.csv").write_text("fake")
            with (
                patch("action_alignment_audit.csv.DictReader", return_value=trace()),
                patch("action_alignment_audit.cv2.VideoCapture") as capture,
            ):
                capture.return_value.read.return_value = (False, None)
                with self.assertRaisesRegex(ValueError, "shorter"):
                    analyze_episode(ep, 10)
                capture.return_value.release.assert_called_once()

    def test_response_lag_never_crosses_late_episode_boundary_or_crouch(self):
        rows = trace(12)
        for row in rows[6:]:
            row["episode_id"] = "two"
        result = motion_comparisons(rows, [[0.0, 0.0, 0.0]] * 12)
        # Only t1 (window0..5) and t7 (window6..11) stay within an episode.
        self.assertEqual(
            result["input_to_visible_response_lag_rows"]["0"]["common_input_rows"], 2
        )
        for row in rows:
            row["crouch"] = 1
        result = motion_comparisons(rows, [[0.0, 0.0, 0.0]] * 12)
        self.assertEqual(
            result["input_to_visible_response_lag_rows"]["0"]["common_input_rows"], 0
        )

    def test_real_tracker_short_W_press_is_latched_not_instantaneous_state(self):
        from types import SimpleNamespace

        from recorder import InputTracker

        tracker = InputTracker([], [])
        device = SimpleNamespace(path="/synthetic/keyboard")
        # Known-time trace: press at .010, release at .020, snapshot at .040.
        for timestamp, value in ((0.010, 1), (0.020, 0)):
            tracker._update_physical_key("W", device, 17, value)
        self.assertFalse(tracker.keys_held["W"])
        self.assertEqual(tracker.get_snapshot_and_reset()["move_w"], 1)
        self.assertEqual(tracker.get_snapshot_and_reset()["move_w"], 0)

    def test_timestamp_validation_rejects_backwards_receipt_and_repeated_samples(self):
        from scripts.analysis.action_alignment_audit import validate_trace

        rows = trace()
        rows[3]["frame_received_monotonic"] = 9
        with self.assertRaisesRegex(ValueError, "Backwards frame receipt"):
            validate_trace(rows)
        rows = trace()
        for row in rows:
            row["frame_sampled_monotonic"] = 100
        with self.assertRaisesRegex(ValueError, "Nonincreasing sample"):
            validate_trace(rows)
        rows = trace()
        rows[3]["frame_received_monotonic"] = rows[2]["frame_received_monotonic"]
        validate_trace(rows)  # A reused received frame is allowed and reported.

    def test_live_latency_is_separate_from_image_response_lag(self):
        from scripts.analysis.action_alignment_audit import live_latency_summary

        records = [
            dict(
                type="tick",
                action_applied=True,
                action_started_monotonic=10 + i + 0.01,
                frame_timing=dict(
                    sampled_monotonic=10 + i, received_monotonic=10 + i - 0.02
                ),
            )
            for i in range(5)
        ]
        result = live_latency_summary(records)
        self.assertAlmostEqual(
            result["all_applied"]["sample_to_submission_ms"]["median"], 10
        )
        self.assertAlmostEqual(
            result["all_applied"]["receipt_to_submission_ms"]["median"], 30
        )
        self.assertEqual(result["after_first_three_applied"]["applied_ticks"], 2)
        records[0]["action_started_monotonic"] = 9
        with self.assertRaisesRegex(ValueError, "order"):
            live_latency_summary(records)

    def test_motion_cohorts_exclude_reused_and_skipped_image_pairs(self):
        rows=trace(12)
        for i,row in enumerate(rows):row['frame_id']=i
        rows[5]['frame_id']=4
        report=motion_comparisons(rows,[[0.,0.,0.]]*12)
        candidates=report['candidate_label_correlations_response_proxy_only']
        self.assertEqual(candidates['0']['common_observation_rows'],7)
        self.assertEqual(report['input_to_visible_response_lag_rows']['0']['common_input_rows'],1)
