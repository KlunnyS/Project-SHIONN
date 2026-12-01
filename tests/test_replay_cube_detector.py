import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.analysis import replay_cube_detector


class FakeCapture:
    def __init__(self, _path):
        self.frame_index = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        values = {
            replay_cube_detector.cv2.CAP_PROP_FRAME_COUNT: 3,
            replay_cube_detector.cv2.CAP_PROP_FPS: 24.0,
            replay_cube_detector.cv2.CAP_PROP_FRAME_WIDTH: 640,
            replay_cube_detector.cv2.CAP_PROP_FRAME_HEIGHT: 360,
        }
        return values[prop]

    def set(self, prop, value):
        if prop == replay_cube_detector.cv2.CAP_PROP_POS_FRAMES:
            self.frame_index = int(value)
            return True
        return False

    def read(self):
        return True, np.zeros((360, 640, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeDetector:
    def observe(self, _frame):
        return 0.75, 0.4, 0.6, 0.2


class ReplayCubeDetectorTests(unittest.TestCase):
    def test_frame_indices_are_sorted_and_reject_duplicates_or_negatives(self):
        self.assertEqual(replay_cube_detector.validate_frame_indices([48, 2]), [2, 48])
        with self.assertRaises(ValueError):
            replay_cube_detector.validate_frame_indices([1, 1])
        with self.assertRaises(ValueError):
            replay_cube_detector.validate_frame_indices([-1])

    def test_replay_records_hash_metadata_and_selected_predictions(self):
        capture = FakeCapture("unused")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mp4"
            video.write_bytes(b"fixture video bytes")
            with patch.object(replay_cube_detector.cv2, "VideoCapture", return_value=capture):
                report = replay_cube_detector.replay_video(video, [2, 0], FakeDetector())

        self.assertEqual(report["schema"], "shionn_cube_detector_video_replay_v1")
        self.assertEqual([row["frame_index"] for row in report["samples"]], [0, 2])
        self.assertTrue(all(row["above_threshold"] for row in report["samples"]))
        self.assertEqual(report["video"]["frame_count"], 3)
        self.assertEqual(len(report["video"]["sha256"]), 64)
        self.assertTrue(capture.released)

    def test_out_of_range_frame_releases_video(self):
        capture = FakeCapture("unused")
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "video.mp4"
            video.write_bytes(b"fixture video bytes")
            with patch.object(replay_cube_detector.cv2, "VideoCapture", return_value=capture):
                with self.assertRaisesRegex(ValueError, "outside the video"):
                    replay_cube_detector.replay_video(video, [3], FakeDetector())
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
