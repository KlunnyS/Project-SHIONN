import unittest

from scripts.analysis.analyze_expert_replay import summarize


def fixture():
    rows = [
        {
            "type": "metadata",
            "policy_kind": "expert_replay",
            "expert_replay": {"encoding": "raw", "source_manifest_sha256": "a" * 64},
        },
        {
            "type": "expert_replay_start_verified",
            "comparison": {"position_distance": 0, "max_angle_error_degrees": 0},
        },
        {
            "type": "camera_response",
            "requested_monotonic": 0.95,
            "angles": [0, 0, 0],
            "position": [0, 0, 64],
        },
        {
            "type": "camera_response",
            "requested_monotonic": 1.05,
            "angles": [0, 2, 0],
            "position": [1, 0, 64],
        },
        {"type": "summary", "stop_reason": "goal_reached", "injection_failures": 0},
    ]
    for i in range(2):
        rows.append(
            {
                "type": "tick",
                "policy": {
                    "expert_replay": {
                        "phase": "source",
                        "source_frame": i,
                        "timing_drift_seconds": 0,
                    }
                },
                "action_started_monotonic": 1 + i / 24,
                "action_applied": True,
                "action": {"mouse_dx": 10, "mouse_dy": 0},
                "desktop_sample": {"portal_focused": True},
                "frame_timing": {"frame_id": i},
            }
        )
    return rows


class ReplayAnalysisTests(unittest.TestCase):
    def test_response_is_explicitly_proxy_and_human_drift_unknown(self):
        result = summarize(fixture())
        self.assertEqual(result["source_ticks"], 2)
        self.assertAlmostEqual(
            result["camera_response_windows"][0]["yaw_per_mouse_count_proxy"], 0.1
        )
        self.assertIsNone(result["human_reference_angle_drift"])
        self.assertEqual(result["final_measured_position"], [1, 0, 64])
        self.assertEqual(result["status"], "pending_manual_capture_and_route_review")

    def test_unapplied_or_nonconsecutive_source_actions_are_invalid(self):
        rows = fixture()
        rows[-1]["action_applied"] = False
        rows[-1]["policy"]["expert_replay"]["source_frame"] = 4
        result = summarize(rows)
        self.assertEqual(result["status"], "invalid")
        self.assertIn("source_indices_missing_or_repeated", result["invalid_evidence"])

    def test_model_ticks_cannot_be_relabelled_replay(self):
        rows = fixture()
        rows[0]["policy_kind"] = "neural"
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_missing_camera_and_summary_are_explicitly_unknown(self):
        rows = [r for r in fixture() if r["type"] not in ("camera_response", "summary")]
        result = summarize(rows)
        self.assertIn("camera_measurements_missing", result["unknown_evidence"])
        self.assertIn("terminal_summary_missing", result["unknown_evidence"])

    def test_nonfinite_camera_or_mouse_values_rejected(self):
        rows = fixture()
        rows[2]["requested_monotonic"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(rows)
        rows = fixture()
        rows[-1]["action"]["mouse_dx"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_stale_capture_cannot_support_valid_replay_comparison(self):
        for age in (-0.01, 0.251, float("nan")):
            rows = fixture()
            rows[-1]["frame_timing"]["age_at_action_seconds"] = age
            result = summarize(rows)
            self.assertIn(
                "stale_or_invalid_capture_at_submission", result["invalid_evidence"]
            )
        rows = fixture()
        for tick in rows[-2:]:
            tick["frame_timing"].update(
                age_at_action_seconds=0.02, reused=True, skipped_frames=1
            )
        result = summarize(rows)
        self.assertEqual(result["reused_observation_ticks"], 2)
        self.assertEqual(result["skipped_capture_frames"], 2)
        self.assertEqual(result["maximum_capture_age_at_action_seconds"], 0.02)
        self.assertNotIn("capture_age_missing", result["unknown_evidence"])

    def test_raw_binned_drift_is_paired_and_never_claims_human_drift(self):
        import copy

        from scripts.analysis.analyze_expert_replay import compare_replays

        raw = fixture()
        binned = copy.deepcopy(raw)
        binned[0]["expert_replay"]["encoding"] = "binned"
        binned[3]["angles"][1] += 3
        binned[3]["position"][0] += 4
        result = compare_replays(raw, binned)
        self.assertEqual(result["maximum_wrapped_angle_difference_degrees"], 3)
        self.assertEqual(result["maximum_position_distance"], 4)
        self.assertIsNone(result["human_reference_drift"])
        binned[0]["expert_replay"]["source_manifest_sha256"] = "other"
        with self.assertRaisesRegex(ValueError, "same source"):
            compare_replays(raw, binned)
