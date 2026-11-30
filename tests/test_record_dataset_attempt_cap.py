"""Focused coverage for bounded skill-recording attempts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from record_dataset import (
    RecordingProgress,
    parse_args,
    record_episodes,
    validate_args,
)


class FakeRecorder:
    def __init__(self):
        self.starts = []
        self.tracker = SimpleNamespace(
            get_snapshot_and_reset=lambda: {},
            pop_control_events=lambda: [],
        )

    def start_recording(self, **kwargs):
        self.starts.append(kwargs)

    def stop_recording(self, outcome):
        return outcome


class BoundedRecordingArgsTest(unittest.TestCase):
    def test_max_attempts_must_be_positive(self):
        args = parse_args(["--max-attempts", "0"])
        with self.assertRaisesRegex(ValueError, "at least one"):
            validate_args(args)

    def test_skill_focus_is_recorded_and_timeout_cap_stops_retry_loop(self):
        with TemporaryDirectory() as directory:
            args = parse_args([
                "--map", "shionn_cube_button_v1",
                "--episodes", "0",
                "--duration", "30",
                "--max-attempts", "1",
                "--skill-focus", "carry_place",
                "--episodes-root", directory,
            ])
            validate_args(args)
            recorder = FakeRecorder()
            progress = RecordingProgress()
            with (
                patch("record_dataset.load_map_and_wait_for_ready"),
                patch("record_dataset.wait_for_terminal_event", return_value="timeout"),
            ):
                record_episodes(recorder, SimpleNamespace(), object(), args, progress)

            self.assertEqual(progress.attempts, 1)
            self.assertEqual(progress.successes, 0)
            self.assertEqual(len(recorder.starts), 1)
            self.assertEqual(
                recorder.starts[0]["metadata_extra"]["collection_focus"],
                "carry_place",
            )


if __name__ == "__main__":
    unittest.main()
