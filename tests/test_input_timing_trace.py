"""Diagnostic hooks use fake devices; no physical input or gameplay."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.analysis.analyze_input_timing_trace import summarize
from input_timing_trace import InputTimingTrace
from recorder import InputTracker


class TimingTraceTests(unittest.TestCase):
    def test_trace_is_optional_and_preserves_short_tap_and_mouse_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = InputTimingTrace(Path(tmp) / "trace.json")
            tracker = InputTracker([], [])
            tracker.timing_trace = trace
            device = SimpleNamespace(path="/fake/kbd")
            event = SimpleNamespace(sec=123, usec=45)
            tracker._update_physical_key("W", device, 17, 1, event=event)
            tracker._update_physical_key("W", device, 17, 0, event=event)
            tracker.mouse_dx = 9
            snapshot = tracker.get_snapshot_and_reset()
            self.assertEqual(snapshot["move_w"], 1)
            self.assertEqual(snapshot["mouse_dx"], 9)
            keys = next(e for e in trace.events if e["kind"] == "key_snapshot")
            self.assertFalse(keys["held"]["W"])
            self.assertTrue(keys["pressed"]["W"])
            self.assertEqual(trace.events[0]["kernel_sec"], 123)
            self.assertEqual(tracker.get_snapshot_and_reset()["mouse_dx"], 0)
            trace.close()
            trace.record("late_worker_call")
            result = json.loads((Path(tmp) / "trace.json").read_text())
            self.assertEqual(result["status"], "incomplete")
            self.assertEqual(
                result["kernel_clock"], "unspecified_do_not_subtract_from_host"
            )

    def test_overflow_and_existing_path_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            trace = InputTimingTrace(path, max_events=1)
            trace.record("first")
            trace.record("recording_finished")
            trace.close()
            result = json.loads(path.read_text())
            self.assertEqual(result["dropped_events"], 1)
            self.assertEqual(result["status"], "incomplete")
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                InputTimingTrace(path)
            self.assertEqual(path.read_bytes(), before)

    def test_calibration_profile_is_bounded_and_loads_map(self):
        from record_recovery import parse_args

        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "--map",
                "dataset_test1",
                "--load-map",
                "--manual-focus",
                "--session-controls",
                "--max-seconds",
                "20",
                "--input-timing-trace",
                str(Path(tmp) / "trace.json"),
                "--episodes-root",
                str(Path(tmp) / "diagnostics"),
            ]
            self.assertTrue(parse_args(argv).load_map)
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args(argv + ["--result-file", str(Path(tmp) / "trace.json")])
            with patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    parse_args([v for v in argv if v != "--load-map"])
                with self.assertRaises(SystemExit):
                    parse_args(argv + ["--max-seconds", "0"])

    def test_event_ownership_and_W_latch_match_CSV_snapshot_brackets(self):
        rows = [
            dict(
                frame_idx=0,
                input_discard_count=0,
                input_snapshot_started_monotonic=10.0,
                input_snapshot_finished_monotonic=10.1,
                frame_received_monotonic=9.99,
                frame_sampled_monotonic=10.11,
                mouse_dx=3,
                mouse_dy=0,
                move_w=1,
            )
        ]
        keys = {
            v: False
            for v in (
                "W",
                "A",
                "S",
                "D",
                "SPACE",
                "E",
                "BTN_LEFT",
                "BTN_RIGHT",
                "CROUCH",
            )
        }
        emitted = {**keys, "W": True}
        events = [
            dict(kind="recording_begin", handled_monotonic=9.0),
            dict(kind="mouse_reset", handled_monotonic=9.1, mouse_dx=0, mouse_dy=0),
            dict(
                kind="mouse_event", handled_monotonic=9.9, event_type=2, code=0, value=3
            ),
            dict(kind="mouse_reset", handled_monotonic=10.02, mouse_dx=3, mouse_dy=0),
            dict(
                kind="key_snapshot",
                handled_monotonic=10.05,
                keys=emitted,
                held=keys,
                pressed=emitted,
            ),
            dict(kind="recording_finished", handled_monotonic=10.2, outcome="timeout"),
        ]
        trace = dict(
            schema="shionn_input_timing_trace_v1",
            status="complete",
            dropped_events=0,
            events=events,
        )
        metadata = {"capture_valid": True, "capture_status": "complete"}
        self.assertEqual(summarize(trace, rows, metadata)["status"], "pass")
        self.assertEqual(summarize(trace, rows)["status"], "warning")
        self.assertIn(
            "capture_invalid_or_incomplete",
            summarize(trace, rows, {"capture_valid": False})["failure_reasons"],
        )
        events[-1]["outcome"] = "invalid"
        self.assertIn(
            "recording_outcome_invalid",
            summarize(trace, rows, metadata)["failure_reasons"],
        )
        events[-1]["outcome"] = "timeout"
        events[4]["pressed"] = keys.copy()
        self.assertIn(
            "key_latch_contract_mismatch",
            summarize(trace, rows, metadata)["failure_reasons"],
        )
        events[4]["pressed"] = emitted
        rows[0]["mouse_dx"] = 4
        self.assertIn(
            "mouse_reset_label_mismatch", summarize(trace, rows)["failure_reasons"]
        )

    def test_mouse_loop_trace_preserves_REL_accumulation(self):
        import evdev

        with tempfile.TemporaryDirectory() as tmp:
            sink = InputTimingTrace(Path(tmp) / "trace.json")
            mouse = SimpleNamespace(path="/fake/mouse")
            tracker = InputTracker([], [mouse])
            tracker.timing_trace = sink

            def events():
                yield SimpleNamespace(
                    type=evdev.ecodes.EV_REL,
                    code=evdev.ecodes.REL_X,
                    value=7,
                    sec=100,
                    usec=1,
                )
                yield SimpleNamespace(
                    type=evdev.ecodes.EV_REL,
                    code=evdev.ecodes.REL_X,
                    value=-2,
                    sec=100,
                    usec=2,
                )
                yield SimpleNamespace(
                    type=evdev.ecodes.EV_REL,
                    code=evdev.ecodes.REL_Y,
                    value=3,
                    sec=100,
                    usec=3,
                )
                tracker.running = False

            mouse.read_loop = events
            tracker.get_snapshot_and_reset()
            tracker._mouse_loop(mouse)
            labels = tracker.get_snapshot_and_reset()
            self.assertEqual((labels["mouse_dx"], labels["mouse_dy"]), (5, 3))
            recorded = [e for e in sink.events if e["kind"] == "mouse_event"]
            self.assertEqual(sum(e["value"] for e in recorded if e["code"] == 0), 5)
            self.assertEqual(sum(e["value"] for e in recorded if e["code"] == 1), 3)
            self.assertEqual(recorded[0]["kernel_usec"], 1)
            self.assertEqual(tracker.capture_errors(), ())
            sink.close()

    def test_trace_finalizes_even_when_setup_and_cleanup_raise(self):
        from unittest.mock import Mock

        import record_recovery

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            controller = Mock()
            controller.disconnect.side_effect = OSError("cleanup failed")
            recorder = Mock(recording=False, controller=controller)
            argv = [
                "--map",
                "dataset_test1",
                "--load-map",
                "--manual-focus",
                "--session-controls",
                "--max-seconds",
                "20",
                "--episodes-root",
                str(Path(tmp) / "diagnostic"),
                "--input-timing-trace",
                str(path),
            ]
            with (
                patch.object(record_recovery, "is_game_running", return_value=True),
                patch.object(
                    record_recovery, "Portal2Controller", return_value=controller
                ),
                patch.object(record_recovery, "EpisodeRecorder", return_value=recorder),
                patch.object(
                    record_recovery,
                    "connect_controller",
                    side_effect=RuntimeError("setup failed"),
                ),
            ):
                with self.assertRaisesRegex(OSError, "cleanup failed"):
                    record_recovery.main(argv)
            self.assertIsNone(recorder.tracker.timing_trace)
            self.assertEqual(json.loads(path.read_text())["status"], "incomplete")
