import contextlib
import csv
import io
import json
import os
import socket
from pathlib import Path
import shutil
import subprocess
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import evdev
import numpy as np

from shionn_recorder import chambers, cli, config, recorder, storage
from shionn_recorder.capture import camera_for
from shionn_recorder.episode_events import EpisodeEvent, EpisodeEventStream
from shionn_recorder.export import export_episode
from shionn_recorder.review import build_review
from shionn_recorder.recording_events import load_map_and_wait_for_ready, read_events, wait_for_terminal_event
from shionn_recorder.sessions import capture_episode, register_start
from shionn_recorder.registered_starts import load_start
from shionn_recorder.wrapper import Portal2Controller
from shionn_recorder.validation import KEYS, check_actions, validate, validate_session


class TemporaryTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patch.dict(os.environ, {"XDG_DATA_HOME": temp.name}).start()
        os.environ.pop("SHIONN_PORTAL2", None)


class DiscoveryTests(TemporaryTest):
    def test_custom_root_and_steam_library(self):
        steam = self.root / ".local/share/Steam/steamapps"
        steam.mkdir(parents=True)
        library = self.root / "library with spaces"
        (steam / "libraryfolders.vdf").write_text(f'"libraryfolders" {{ "1" {{ "path" "{library}" }} }}')
        game = library / "steamapps/common/Portal 2/portal2"
        (game / "maps").mkdir(parents=True)
        (game / "gameinfo.txt").touch()
        self.assertEqual(config.find_portal(home=self.root), game)
        self.assertEqual(config.find_portal(game.parent), game)
        self.assertEqual(config.find_portal(game), game)
        with self.assertRaises(ValueError):
            config.find_portal(self.root)

    def test_capture_transports(self):
        with patch.dict(os.environ, {"WAYLAND_DISPLAY": "", "DISPLAY": ":7"}):
            backend, camera = camera_for("auto", None, None, None, 640, 360)
        self.assertEqual(backend, "x11")
        self.assertIn(":7", camera.capture_command())
        backend, camera = camera_for("auto", None, None, "31", 640, 360)
        self.assertEqual(backend, "pipewire")
        self.assertIn("drop-only=true", camera.capture_command())
        with self.assertRaises(ValueError):
            camera_for("pipewire", None, None, "31", 642, 360)

    def test_input_selection_and_ownership(self):
        c = evdev.ecodes
        keyboard = Mock(path="/dev/input/event1")
        keyboard.name = "USB Keyboard"
        keyboard.capabilities.return_value = {c.EV_KEY: [c.KEY_W, c.KEY_A, c.KEY_S, c.KEY_D]}
        pointer = Mock(path="/dev/input/event2")
        pointer.name = "Actual Mouse"
        pointer.capabilities.return_value = {c.EV_REL: [c.REL_X, c.REL_Y], c.EV_KEY: [c.BTN_LEFT]}
        alias = Mock(path="/dev/input/event3")
        alias.name = "uinput virtual"
        alias.capabilities.return_value = {c.EV_REL: [c.REL_X, c.REL_Y]}
        devices = {device.path: device for device in (keyboard, pointer, alias)}
        with patch.object(evdev, "list_devices", return_value=list(devices)):
            with patch.object(evdev, "InputDevice", side_effect=devices.__getitem__), patch.object(
                recorder, "_is_virtual_device", side_effect=lambda device: device is alias
            ):
                self.assertEqual(recorder.find_input_devices(), ([keyboard], [pointer]))
                alias.close.assert_called_once()
                with self.assertRaisesRegex(RuntimeError, "matched no pointer"):
                    recorder.find_input_devices("nonexistent")
        tracker = recorder.InputTracker([keyboard], [pointer])
        tracker._update_physical_key("W", keyboard, c.KEY_W, 1)
        tracker._update_physical_key("W", keyboard, c.KEY_W, 0)
        self.assertEqual(tracker.get_snapshot_and_reset()["move_w"], 1)
        self.assertEqual(tracker.get_snapshot_and_reset()["move_w"], 0)

    def test_event_chunking(self):
        stream = EpisodeEventStream()
        stream.feed("noise\nEVT|waypoint_")
        self.assertIsNone(stream.pop())
        stream.feed("reached|B\nEVT|goal_reached|1\n")
        self.assertEqual(stream.pop(), EpisodeEvent("waypoint_reached", "B"))
        self.assertEqual(stream.pop(), EpisodeEvent("goal_reached", "1"))


class WorkflowTests(TemporaryTest):
    def test_require_map_epoch_and_keep_following_event(self):
        console = Mock()
        console.read_console.side_effect = [
            "",
            "EVT|chamber_ready|stale\nHost_NewGame on map dataset_",
            "test1\r\nEVT|chamber_ready|5\nEVT|episode_failed|timeout\n",
            "",
        ]
        stream = EpisodeEventStream()
        ready = load_map_and_wait_for_ready(console, stream, "dataset_test1", timeout=1)
        self.assertEqual(ready.value, "5")
        self.assertEqual(read_events(console, stream), [EpisodeEvent("episode_failed", "timeout")])

    def test_capture_workflow_outcomes_and_events(self):
        for goal, payload, expected in (
            (None, "EVT|goal_reached|1\n", "goal_reached"),
            (None, "EVT|episode_failed|out_of_bounds\n", "out_of_bounds"),
            ("A", "EVT|waypoint_reached|A\n", "waypoint_reached"),
            ("B", "EVT|waypoint_reached|A\n", "wrong_waypoint"),
            (None, "EVT|puzzle_progress|cube_picked_up\nEVT|goal_reached|1\n", "goal_reached"),
        ):
            with self.subTest(goal=goal, payload=payload):
                port = Mock()
                port.read_console.return_value = payload
                all_events, puzzle = [], []
                result = wait_for_terminal_event(
                    port, EpisodeEventStream(), 1, requested_waypoint=goal,
                    all_events=all_events, puzzle_events=puzzle,
                )
                self.assertEqual(result, expected)
                self.assertTrue(all_events)
                if "cube" in payload:
                    self.assertEqual(puzzle[0]["milestone"], "cube_picked_up")

    def test_netconsole_disconnect_and_strict_pause(self):
        port = Portal2Controller(log_file=None)
        client, peer = socket.socketpair()
        self.addCleanup(client.close)
        port.sock = client
        peer.close()
        with self.assertRaises(ConnectionError):
            wait_for_terminal_event(port, EpisodeEventStream(), .01)
        tracker = Mock()
        tracker.pop_control_events.return_value = ["pause", "pause"]
        strict = SimpleNamespace(tracker=tracker, strict_no_pause=True, paused=False)
        self.assertEqual(wait_for_terminal_event(Mock(), EpisodeEventStream(), 1, recorder=strict), "interrupted")

    def test_capture_loop_refuses_reused_frame(self):
        sample = recorder.FrameSample(np.zeros((2, 2, 3), dtype=np.uint8), 3, 5.0)
        instance = recorder.EpisodeRecorder.__new__(recorder.EpisodeRecorder)
        instance.fps = 24
        instance.recording = True
        instance.paused = False
        instance.resume_deadline = None
        instance.sync_lock = threading.Lock()
        instance.frame_idx = 0
        instance.tracker = Mock()
        instance.tracker.pause_is_pending.return_value = False
        instance.tracker.get_snapshot_and_reset.return_value = dict.fromkeys((*KEYS, "mouse_dx", "mouse_dy"), 0)
        instance.camera = Mock()
        instance.camera.get_latest_frame_sample.return_value = sample
        instance.video_writer = Mock()
        instance.csv_writer = Mock()
        instance.csv_file = Mock()
        with patch.object(time, "monotonic", return_value=5.01), patch.object(time, "sleep"):
            instance._sync_loop()
        self.assertEqual(instance.capture_failure_reason, "camera frame was reused")
        self.assertEqual(instance.frame_idx, 1)
        instance.video_writer.write.assert_called_once()
        instance.csv_writer.writerow.assert_called_once()

    def test_register_start_preserves_tolerances(self):
        path = self.root / "poses.json"
        args = SimpleNamespace(
            map="dataset_test1", start_config=path, id=None, position=[1, 2, 3],
            angles=[4, 5, 6], description="test pose", position_tolerance=2, angle_tolerance=1,
        )
        identifier = register_start(args)
        start = load_start(path, identifier, args.map)
        self.assertEqual(start["position_tolerance_units"], 2)
        self.assertEqual(start["angles"], args.angles)
        self.assertEqual(start["config_sha256"], storage.sha256(path))


class ChamberTests(TemporaryTest):
    def setUp(self):
        super().setUp()
        self.game = self.root / "portal2"
        self.source = self.root / "source"
        (self.game / "maps").mkdir(parents=True)
        (self.source / "maps").mkdir(parents=True)
        self.chamber = chambers.registry()["dataset_test13"]
        self.relative = self.chamber["assets"][0]["path"]
        self.bsp = self.source / self.relative
        entity = b'"vscripts" "shionn_events.nut" SignalChamberReady SignalGoalReached SignalTimeout'
        self.bsp.write_bytes(b"VBSP" + struct.pack("<iiiii", 21, 24, len(entity), 0, 0) + entity)
        self.pins = {self.relative: storage.sha256(self.bsp)}

    def test_confirm_backup_verify_and_restore(self):
        destination = self.game / self.relative
        destination.write_bytes(b"VBSP previous version")
        with self.assertRaisesRegex(ValueError, "cancelled"):
            chambers.install(self.game, [self.chamber], self.source, self.pins, confirm=lambda _: False)
        self.assertFalse((self.game / chambers.MANIFEST).exists())
        manifest = chambers.install(self.game, [self.chamber], self.source, self.pins, confirm=lambda _: True)
        self.assertTrue(manifest[self.relative]["backup"])
        self.assertTrue(all(a["status"] == "verified" for a in chambers.check(self.game, self.chamber).values()))
        with self.assertRaisesRegex(ValueError, "altered"):
            destination.write_text("modified")
            chambers.remove(self.game, [self.chamber], confirm=lambda _: True)
        destination.write_bytes(self.bsp.read_bytes())
        chambers.remove(self.game, [self.chamber], confirm=lambda _: True)
        self.assertEqual(destination.read_bytes(), b"VBSP previous version")

    def test_wrong_checksum_and_symlink(self):
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            chambers.install(self.game, [self.chamber], self.source, {self.relative: "0" * 64}, confirm=lambda _: True)
        (self.game / self.relative).symlink_to(self.bsp)
        with self.assertRaisesRegex(ValueError, "symlink"):
            chambers.check(self.game, self.chamber)


@unittest.skipUnless(shutil.which("ffprobe") and shutil.which("ffmpeg"), "requires FFmpeg")
class EpisodeTests(TemporaryTest):
    def setUp(self):
        super().setUp()
        self.session = self.root / "session"
        self.episode = self.session / "goal_reached/episode_fixture"
        self.episode.mkdir(parents=True)
        storage.write_json(self.session / "session.json", {
            "schema": "shionn_recorder_session_v1", "session_id": "session",
            "map": "shionn_cube_button_v1", "recording_mode": "puzzle", "recorder_version": "test",
        })
        subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=24",
             "-frames:v", "3", "-c:v", "libx264", str(self.episode / "video.mp4")],
            check=True, capture_output=True,
        )
        for name, value in (("chamber_ready", "1"), ("puzzle_progress", "cube_picked_up"),
                            ("puzzle_progress", "button_activated"), ("goal_reached", "1")):
            if name == "chamber_ready":
                self.events = []
            self.events.append({"name": name, "value": value, "received_monotonic": 1 + len(self.events) * .1})
        self.row = dict.fromkeys(KEYS, 0)
        self.row.update(timestamp=7, frame_idx=0, frame_id=0, mouse_dx=0, mouse_dy=0,
                        frame_received_monotonic=1, frame_sampled_monotonic=1.02, frame_age_seconds=.02,
                        input_snapshot_started_monotonic=1.01, input_snapshot_finished_monotonic=1.015,
                        frame_reused=False, input_discard_count=0)
        self.rows = []
        for frame in range(3):
            row = dict(self.row, frame_idx=frame, frame_id=frame)
            for key in ("frame_received_monotonic", "frame_sampled_monotonic",
                        "input_snapshot_started_monotonic", "input_snapshot_finished_monotonic"):
                row[key] += frame / 24
            row["use"] = int(frame == 1)
            self.rows.append(row)
        self.metadata = {
            "schema": "shionn_recorder_episode_v1", "episode_id": self.episode.name,
            "session_id": "session", "recorder_version": "test", "map": "shionn_cube_button_v1",
            "recording_mode": "puzzle", "capture_status": "complete", "capture_valid": True,
            "capture_outcome": "goal_reached", "input_owner": "human_physical_evdev",
            "input_devices": {"keyboards": [{"path": "/dev/input/event1", "name": "keyboard"}],
                              "pointers": [{"path": "/dev/input/event2", "name": "mouse"}]},
            "capture_config": {"fps": 24, "width": 64, "height": 64, "backend": "wayland"},
            "started_utc": "2026-11-21T00:00:00+00:00", "ended_utc": "2026-11-21T00:00:01+00:00",
            "started_monotonic": 1.005, "ended_monotonic": 2,
            "installed_assets_sha256": {a["path"]: a["sha256"] for a in chambers.registry()["shionn_cube_button_v1"]["assets"]},
            "training_approved": False,
        }
        self.write_episode()

    def write_episode(self):
        actions = self.episode / "actions.csv"
        with actions.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, self.row)
            writer.writeheader()
            writer.writerows(self.rows)
        storage.write_json(self.episode / "events.json", self.events)
        self.metadata["files_sha256"] = {
            name: storage.sha256(self.episode / name) for name in ("actions.csv", "video.mp4", "events.json")
        }
        storage.write_json(self.episode / "metadata.json", self.metadata)

    def test_validation_review_export_and_cli(self):
        self.assertTrue(validate(self.episode)["valid"])
        self.assertTrue(validate_session(self.session)["valid"])
        review = self.root / "review.html"
        build_review(self.episode, review)
        self.assertIn("Matched action", review.read_text())
        destination = self.root / "bundle"
        manifest = export_episode(self.episode, destination)
        self.assertEqual(manifest["label_offset_frames"], 0)
        for path, digest in manifest["sha256"].items():
            self.assertEqual(storage.sha256(destination / path), digest)
        self.assertEqual((destination / self.episode.name / "actions.csv").read_bytes(),
                         (self.episode / "actions.csv").read_bytes())
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(cli.main(["validate", str(self.episode)]), 0)
        self.assertTrue(json.loads(stdout.getvalue())["valid"])

    def test_reject_reuse_gap_and_checksum_tampering(self):
        self.rows[1]["frame_id"] = 0
        self.write_episode()
        with self.assertRaisesRegex(ValueError, "Skipped, reused"):
            check_actions(self.episode / "actions.csv")
        self.rows[1]["frame_id"] = 2
        self.write_episode()
        self.assertFalse(validate(self.episode)["valid"])
        self.rows[1]["frame_id"] = 1
        self.write_episode()
        with (self.episode / "events.json").open("a") as handle:
            handle.write(" ")
        self.assertIn("Episode file checksum mismatch", validate(self.episode)["errors"])
        destination = self.root / "rejected"
        with self.assertRaises(ValueError):
            export_episode(self.episode, destination)
        self.assertFalse(destination.exists())

    def test_reject_puzzle_completion_after_release(self):
        self.events.insert(-1, {"name": "puzzle_progress", "value": "button_released", "received_monotonic": 1.25})
        self.write_episode()
        self.assertFalse(validate(self.episode)["valid"])

    def test_failed_encoder_start_is_quarantined(self):
        failed_session = self.root / "writer_failure"
        failed_session.mkdir()
        mock_camera = Mock()
        mock_camera.output_name = "Test output"
        fake_device = SimpleNamespace(path="/dev/input/event8", name="test")
        with patch.object(recorder, "find_input_devices", return_value=([fake_device], [fake_device])):
            capture = recorder.EpisodeRecorder(
                width=64, height=64, camera=mock_camera, controller=Mock(), episodes_root=failed_session,
            )
        capture.defer_publication = True
        manifest = json.loads((self.session / "session.json").read_text())
        hashes = self.metadata["installed_assets_sha256"]
        installed = {name: {"sha256": digest, "verification": "registry"} for name, digest in hashes.items()}
        with patch.object(recorder, "FFmpegVideoWriter", side_effect=RuntimeError("encoder initialization failed")):
            result = capture_episode(
                SimpleNamespace(map=manifest["map"], camera_sampling="latest", goal=None, input_timing=False),
                capture, EpisodeEventStream(), self.events[:1], failed_session, manifest,
                installed, None, "wayland", 10,
            )
        self.assertFalse(result["validation"]["valid"])
        self.assertEqual(Path(result["episode"]).parent.name, "invalid")
        self.assertIn("encoder initialization failed", (Path(result["episode"]) / "metadata.json").read_text())
        self.assertEqual(list((failed_session / ".in_progress").iterdir()), [])

    def test_reject_cadence_pause_and_bounds(self):
        for key in ("frame_received_monotonic", "frame_sampled_monotonic",
                    "input_snapshot_started_monotonic", "input_snapshot_finished_monotonic"):
            self.rows[2][key] += 1
        self.metadata["ended_monotonic"] = 3
        self.write_episode()
        self.assertTrue(any("cadence" in error for error in validate(self.episode)["errors"]))
        self.rows[0]["input_discard_count"] = 1
        self.write_episode()
        self.assertTrue(any("Input discarded" in error for error in validate(self.episode)["errors"]))
        self.rows[0]["input_discard_count"] = 0
        self.metadata["ended_monotonic"] = 1.1
        self.write_episode()
        self.assertTrue(any("boundaries" in error for error in validate(self.episode)["errors"]))

    def test_reject_video_frame_count_mismatch(self):
        self.rows.pop()
        self.write_episode()
        self.assertIn("Video and action frame counts differ", validate(self.episode)["errors"])


if __name__ == "__main__":
    unittest.main()
