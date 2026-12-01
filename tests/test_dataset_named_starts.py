"""Named-start setup for human demonstrations stays outside action labels."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from episode_events import EpisodeEventStream
from record_dataset import (
    RecordingProgress,
    parse_args,
    prepare_registered_start,
    record_episodes,
    validate_args,
)


class DatasetNamedStartTests(unittest.TestCase):
    def make_files(self, root):
        config = root / "starts.json"
        config.write_text(json.dumps({
            "schema": "shionn_registered_starts_v1",
            "starts": [{
                "id": "layout_start_yaw90",
                "map": "dev_layout",
                "position": [10.0, 20.0, 64.0],
                "angles": [0.0, 90.0, 0.0],
            }],
        }))
        bsp = root / "dev_layout.bsp"
        bsp.write_bytes(b"fingerprinted dev layout")
        return config, bsp

    def test_cli_requires_ordered_capture_and_matching_bsp(self):
        with tempfile.TemporaryDirectory() as temp:
            config, bsp = self.make_files(Path(temp))
            args = parse_args([
                "--map", "dev_layout", "--registered-start", "layout_start_yaw90",
                "--start-config", str(config), "--map-file", str(bsp),
                "--ordered-camera-frames",
            ])
            validate_args(args)
            self.assertEqual(args.registered_start_record["id"], "layout_start_yaw90")
            self.assertEqual(len(args.map_sha256), 64)

            args = parse_args([
                "--map", "dev_layout", "--registered-start", "layout_start_yaw90",
                "--start-config", str(config), "--map-file", str(bsp),
            ])
            with self.assertRaisesRegex(ValueError, "ordered-camera-frames"):
                validate_args(args)

    def test_setup_restores_verifies_and_discards_input_before_capture(self):
        start = {
            "id": "layout_start_yaw90", "map": "dev_layout",
            "position": [10.0, 20.0, 64.0], "angles": [0.0, 90.0, 0.0],
        }
        args = SimpleNamespace(registered_start_record=start, ready_timeout=5.0)
        zeros = {key: 0 for key in (
            "move_w", "move_a", "move_s", "move_d", "jump", "crouch",
            "use", "fire_left", "fire_right", "mouse_dx", "mouse_dy",
        )}
        recorder = SimpleNamespace(
            tracker=SimpleNamespace(get_snapshot_and_reset=Mock(return_value=zeros))
        )
        controller = SimpleNamespace(
            event_buffer=[], read_console=Mock(return_value=""),
            release_policy_actions=Mock(return_value=True),
            console_observer=None, _reject_setup_terminals=False,
        )
        stream = EpisodeEventStream()

        def ready(ctrl, event_stream, map_name, timeout):
            self.assertEqual((map_name, timeout), ("dev_layout", 5.0))
            ctrl.console_observer("EVT|chamber_ready|\n")

        restored = {"start_id": start["id"], "restore_attempts": 1}
        final = {"verified": True, "samples": []}
        with patch("record_dataset.load_map_and_wait_for_ready", side_effect=ready), \
             patch("registered_starts.restore_start", return_value=restored) as restore, \
             patch("registered_starts.verify_start", return_value=final) as verify:
            result = prepare_registered_start(recorder, controller, stream, args)

        self.assertEqual(result["pre_recording_verification"], final)
        controller.release_policy_actions.assert_called_once_with()
        restore.assert_called_once_with(controller, start)
        verify.assert_called_once_with(controller, start)
        self.assertEqual(recorder.tracker.get_snapshot_and_reset.call_count, 2)
        self.assertIsNone(controller.console_observer)
        self.assertFalse(controller._reject_setup_terminals)
        self.assertFalse(hasattr(controller, "_setup_event_guard"))

    def test_setup_terminal_event_rejects_start_before_restore(self):
        start = {
            "id": "layout_start_yaw90", "map": "dev_layout",
            "position": [10.0, 20.0, 64.0], "angles": [0.0, 90.0, 0.0],
        }
        args = SimpleNamespace(registered_start_record=start, ready_timeout=5.0)
        recorder = SimpleNamespace(tracker=SimpleNamespace(get_snapshot_and_reset=Mock()))
        controller = SimpleNamespace(
            event_buffer=[], read_console=Mock(return_value=""),
            release_policy_actions=Mock(return_value=True),
            console_observer=None, _reject_setup_terminals=False,
        )

        def invalid_setup(ctrl, event_stream, map_name, timeout):
            ctrl.console_observer("EVT|chamber_ready|\nEVT|goal_reached|1\n")

        with patch("record_dataset.load_map_and_wait_for_ready", side_effect=invalid_setup), \
             patch("registered_starts.restore_start") as restore:
            with self.assertRaisesRegex(RuntimeError, "setup consumed goal_reached"):
                prepare_registered_start(recorder, controller, EpisodeEventStream(), args)
        restore.assert_not_called()
        self.assertFalse(hasattr(controller, "_setup_event_guard"))

    @patch("record_dataset.time.sleep")
    @patch("record_dataset.wait_for_terminal_event", return_value="goal_reached")
    @patch("record_dataset.prepare_registered_start")
    def test_named_start_metadata_is_development_only_and_fingerprinted(
        self, prepare, _wait, _sleep
    ):
        start = {
            "id": "layout_start_yaw90", "map": "dev_layout",
            "position": [10.0, 20.0, 64.0], "angles": [0.0, 90.0, 0.0],
            "config_sha256": "a" * 64,
        }
        prepare.return_value = {"start_id": start["id"], "pre_recording_verification": {"verified": True}}
        args = SimpleNamespace(
            registered_start="layout_start_yaw90", registered_start_record=start,
            map_names=["dev_layout"], episodes=1, ready_timeout=5.0,
            duration=30.0, restart_delay=0.0, map_sha256="b" * 64,
            map_file_resolved="/maps/dev_layout.bsp", fps=24, width=1920,
            height=1080, crf=20, output="DP-1", ordered_camera_frames=True,
        )
        recorder = Mock()
        recorder.stop_recording.return_value = "complete"
        progress = RecordingProgress()
        record_episodes(recorder, Mock(), EpisodeEventStream(), args, progress)

        metadata = recorder.start_recording.call_args.kwargs["metadata_extra"]
        self.assertEqual(metadata["source"], "human_demonstration")
        self.assertEqual(metadata["dataset_role"], "development_pending")
        self.assertFalse(metadata["training_approved"])
        self.assertEqual(metadata["map_sha256"], "b" * 64)
        self.assertEqual(metadata["registered_start"]["start_id"], start["id"])
        self.assertEqual(len(metadata["configuration_fingerprint"]), 64)


if __name__ == "__main__":
    unittest.main()
