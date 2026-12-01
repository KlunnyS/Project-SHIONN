import unittest

from scripts.analysis.analyze_recording_timing import summarize_rows


def row(i, start, receive, discard=0):
    return {
        "frame_idx": i,
        "input_snapshot_started_monotonic": start,
        "input_snapshot_finished_monotonic": start + 0.001,
        "frame_received_monotonic": receive,
        "frame_sampled_monotonic": start + 0.002,
        "input_discard_count": discard,
    }


class TimingWindowAuditTests(unittest.TestCase):
    def test_known_trace_with_events_straddling_receipt_is_not_shift_proof(self):
        # Input reset at 1.001; frame receipt 1.02; mouse events may occur
        # at both 1.01 and 1.03 before snapshot 1.04. A sum cannot split them.
        result = summarize_rows([row(0, 1.0, 0.99), row(1, 1.04, 1.02)])
        self.assertEqual(
            result["window_relationships"]["receipt_inside_action_window"], 1
        )
        self.assertEqual(result["window_relationships"]["unknown_initial_window"], 1)

    def test_discard_boundary_is_not_a_continuous_action_interval(self):
        result = summarize_rows([row(0, 1, 0.99), row(1, 1.04, 1.02, discard=1)])
        self.assertEqual(result["window_relationships"]["discard_boundary"], 1)
        self.assertEqual(
            result["window_relationships"]["receipt_inside_action_window"], 0
        )

    def test_old_frame_and_reset_boundary_remain_distinct(self):
        result = summarize_rows(
            [row(0, 1, 0.99), row(1, 1.04, 0.98), row(2, 1.08, 1.0405)]
        )
        self.assertEqual(
            result["window_relationships"]["receipt_before_action_window"], 1
        )
        self.assertEqual(result["window_relationships"]["reset_boundary_uncertain"], 1)

    def test_nonfinite_and_invalid_order_rejected(self):
        for trace in [[row(0, 1, float("nan"))], [row(0, 1, 2)], [row(1, 1, 0.99)]]:
            with self.subTest(trace=trace), self.assertRaises(ValueError):
                summarize_rows(trace)
