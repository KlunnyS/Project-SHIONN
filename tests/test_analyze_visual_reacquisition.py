import unittest

from scripts.analysis.analyze_visual_reacquisition import summarize_target


class VisualReacquisitionAnalysisTests(unittest.TestCase):
    def test_cube_scan_fields_are_read_from_parent_visual_memory_record(self):
        records = [
            {
                "type": "tick",
                "tick": 10,
                "elapsed_seconds": 1.0,
                "action": {"mouse_dx": -32},
                "policy": {"visual_memory": {
                    "cube": {"visible": False},
                    "cube_reacquisition_active": True,
                    "cube_reacquisition_updates": 1,
                    "cube_reacquisition_stop": None,
                }},
            },
            {
                "type": "tick",
                "tick": 11,
                "elapsed_seconds": 1.1,
                "action": {"mouse_dx": 32},
                "policy": {"visual_memory": {
                    "cube": {"visible": False},
                    "cube_reacquisition_active": True,
                    "cube_reacquisition_updates": 2,
                    "cube_reacquisition_stop": None,
                }},
            },
            {
                "type": "tick",
                "tick": 12,
                "elapsed_seconds": 1.2,
                "action": {},
                "policy": {"visual_memory": {
                    "cube": {"visible": False},
                    "cube_reacquisition_active": False,
                    "cube_reacquisition_updates": 2,
                    "cube_reacquisition_stop": "target_lost",
                }},
            },
        ]

        result = summarize_target(records, "cube")

        self.assertEqual(result["attempt_count"], 1)
        attempt = result["attempts"][0]
        self.assertEqual(attempt["start_tick"], 10)
        self.assertEqual(attempt["end_tick"], 12)
        self.assertEqual(attempt["active_scan_ticks"], 2)
        self.assertEqual(attempt["active_mouse_ticks"], 2)
        self.assertEqual(attempt["stationary_ticks"], 2)
        self.assertEqual(attempt["max_updates"], 2)
        self.assertEqual(attempt["outcome"], "search_budget_exhausted")

    def test_base_policy_stop_is_reported_as_scan_interruption(self):
        records = [
            {
                "type": "tick", "tick": 1, "elapsed_seconds": 0.1,
                "action": {"mouse_dx": -32},
                "policy": {"approach_stop": None, "visual_memory": {
                    "cube": {"visible": False},
                    "cube_reacquisition_active": True,
                    "cube_reacquisition_updates": 1,
                    "cube_reacquisition_stop": None,
                }},
            },
            {
                "type": "tick", "tick": 2, "elapsed_seconds": 0.2,
                "action": {},
                "policy": {"approach_stop": "pickup_visual_uncertain",
                            "visual_memory": {
                    "cube": {"visible": False},
                    "cube_reacquisition_active": False,
                    "cube_reacquisition_updates": 1,
                    "cube_reacquisition_stop": None,
                }},
            },
        ]

        result = summarize_target(records, "cube")

        self.assertEqual(result["attempts"][0]["outcome"], "interrupted_by_policy_stop")


if __name__ == "__main__":
    unittest.main()
