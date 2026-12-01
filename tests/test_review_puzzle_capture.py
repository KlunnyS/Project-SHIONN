import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.review.review_puzzle_capture import review_episode


class PuzzleCaptureReviewTests(unittest.TestCase):
    def test_maps_console_receipt_to_candidate_frames_and_checks_sequence(self):
        with TemporaryDirectory() as directory:
            episode = Path(directory)
            (episode / "actions.csv").write_text(
                "frame_idx,frame_sampled_monotonic,use\n0,100.0,0\n1,100.1,1\n2,100.2,0\n"
            )
            metadata = {
                "capture_valid": True,
                "capture_outcome": "goal_reached",
                "puzzle_events": [
                    {"milestone": "cube_picked_up", "received_monotonic": 100.15},
                    {"milestone": "button_activated", "received_monotonic": 100.25},
                ],
            }
            metadata_path = episode / "metadata.json"
            metadata_path.write_text(json.dumps(metadata))
            result = review_episode(episode)
            self.assertEqual(result["use_frames"], [1])
            pickup, activation = result["candidate_transitions"]
            self.assertEqual(pickup["first_frame_at_or_after_receipt"], 2)
            self.assertIsNone(activation["first_frame_at_or_after_receipt"])
            self.assertEqual(result["status"], "requires_visual_review")

            metadata["puzzle_events"].append(
                {"milestone": "button_released", "received_monotonic": 100.3}
            )
            metadata_path.write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "button activation"):
                review_episode(episode)
