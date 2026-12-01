"""Offline checks for the agent-operated calibration supervisor."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import calibrate_puzzle


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.bundle = self.root / "bundle"
        self.bundle.mkdir()
        self.manifest = b"fixture fingerprint\n"
        (self.bundle / "SHA256SUMS").write_bytes(self.manifest)
        self.execution_manifest = b"fixture execution fingerprint\n"
        (self.bundle / "EXECUTION_SHA256SUMS").write_bytes(self.execution_manifest)
        self.attempts = self.root / "model_attempts"
        self.attempts.mkdir()
        self.sessions = self.root / "sessions"
        for name, value in (("ROOT", self.root), ("SESSION_ROOT", self.sessions)):
            context = patch.object(calibrate_puzzle, name, value)
            context.start()
            self.addCleanup(context.stop)

    def write_logs(self, *, interrupted=False, include_execution=True, cleanup_verified=False):
        folder = self.attempts / "cube_fixture"
        folder.mkdir(exist_ok=True)
        (folder / "configuration.sha256").write_bytes(self.manifest)
        if include_execution:
            (folder / "execution.sha256").write_bytes(self.execution_manifest)
        rows = [
            {"type": "puzzle_progress", "milestone": "cube_picked_up", "tick": 1, "monotonic_seconds": 1},
            {"type": "tick", "tick": 2, "action": {"use": 1}, "action_applied": True,
             "action_started_monotonic": 2, "policy": {"carry": {"release_age": 0}}},
            {"type": "puzzle_progress", "milestone": "button_activated", "tick": 3, "monotonic_seconds": 3},
            {"type": "tick", "tick": 4, "elapsed_seconds": 4,
             "policy": {"carry": {"placement_confirmed": True}}},
        ]
        if not interrupted:
            rows.append({"type": "terminal", "outcome": "goal_reached"})
        summary = {
            "type": "summary", "stop_reason": "keyboard_interrupt" if interrupted else "goal_reached",
            "mouse_preflight": "passed", "input_ready": True, "focus_losses": 0,
            "injection_failures": 0, "telemetry": {"cursor_exits": 0},
        }
        if cleanup_verified:
            summary.update(
                cleanup_status="verified",
                main_menu_cleanup={
                    "status": "verified",
                    "verification": "Source confirmed disconnect",
                },
            )
        rows.append(summary)
        (folder / "attempt.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return folder

    def test_scores_release_and_goal(self):
        attempt = calibrate_puzzle.score_attempt(
            self.write_logs(include_execution=False), self.manifest
        )
        self.assertTrue(attempt["valid"])
        self.assertTrue(attempt["pickup"])
        self.assertTrue(attempt["placement"])
        self.assertTrue(attempt["full_completion"])

    def test_terminal_event_without_visual_confirmation_does_not_pass(self):
        folder = self.write_logs()
        log = folder / "attempt.jsonl"
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[3]["policy"]["carry"]["placement_confirmed"] = False
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        attempt = calibrate_puzzle.score_attempt(folder, self.manifest)
        self.assertTrue(attempt["valid"])
        self.assertEqual(attempt["stage"], "after_release")
        self.assertFalse(attempt["full_completion"])

    def test_fingerprint_mismatch_rejects_attempt(self):
        attempt = calibrate_puzzle.score_attempt(self.write_logs(), b"different configuration")
        self.assertFalse(attempt["valid"])
        self.assertEqual(attempt["reason"], "fingerprint_mismatch")

    def test_legacy_attempt_without_execution_fingerprint_remains_scoreable(self):
        attempt = calibrate_puzzle.score_attempt(
            self.write_logs(include_execution=False), self.manifest
        )
        self.assertTrue(attempt["valid"])

    def test_new_attempt_requires_matching_execution_fingerprint(self):
        attempt = calibrate_puzzle.score_attempt(
            self.write_logs(), self.manifest, self.execution_manifest,
            require_execution_manifest=True,
        )
        self.assertTrue(attempt["valid"])

    def test_new_attempt_rejects_missing_execution_fingerprint(self):
        attempt = calibrate_puzzle.score_attempt(
            self.write_logs(include_execution=False), self.manifest,
            self.execution_manifest, require_execution_manifest=True,
        )
        self.assertFalse(attempt["valid"])
        self.assertEqual(attempt["reason"], "execution_fingerprint_missing")

    def test_execution_fingerprint_mismatch_rejects_attempt(self):
        attempt = self.write_logs()
        (attempt / "execution.sha256").write_bytes(b"different execution\n")
        result = calibrate_puzzle.score_attempt(
            attempt, self.manifest, self.execution_manifest
        )
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "execution_fingerprint_mismatch")

    def test_supervisor_stops_on_interruption(self):
        self.write_logs(interrupted=True)
        (self.bundle / "run.fish").write_text('echo model_attempts/cube_fixture\n')
        with (patch.object(calibrate_puzzle, "readiness", return_value=[]),
              patch.object(calibrate_puzzle, "ensure_game"),
              patch.object(calibrate_puzzle, "return_game_to_main_menu",
                           return_value={"status": "verified", "cleanup_status": "verified"}) as cleanup,
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(calibrate_puzzle.run_batch(self.bundle, 3, False), 1)
        cleanup.assert_called_once_with(calibrate_puzzle.PORT)
        cleanup_path, = self.sessions.glob("*/main_menu_cleanup.json")
        self.assertEqual(json.loads(cleanup_path.read_text())["status"], "verified")
        session_config, = self.sessions.glob("*/configuration.sha256")
        self.assertEqual(session_config.read_bytes(), self.manifest)
        session_execution, = self.sessions.glob("*/execution.sha256")
        self.assertEqual(session_execution.read_bytes(), self.execution_manifest)
        report_path, = self.sessions.glob("*/summary.json")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["requested_attempts"], 3)
        self.assertEqual(report["attempts"], 1)
        self.assertEqual(report["valid"], 0)
        self.assertEqual(report["stops"], {"keyboard_interrupt": 1})

    def test_supervisor_returns_to_menu_after_attempt_exception(self):
        (self.bundle / "run.fish").write_text('exit 1\n')
        with (patch.object(calibrate_puzzle, "readiness", return_value=[]),
              patch.object(calibrate_puzzle, "ensure_game"),
              patch.object(calibrate_puzzle, "run_attempt", side_effect=RuntimeError("runner failed")),
              patch.object(calibrate_puzzle, "return_game_to_main_menu",
                           return_value={"status": "verified", "cleanup_status": "verified"}) as cleanup,
              self.assertRaisesRegex(RuntimeError, "runner failed")):
            calibrate_puzzle.run_batch(self.bundle, 1, False)
        cleanup.assert_called_once_with(calibrate_puzzle.PORT)

    def test_batch_reuses_verified_attempt_cleanup_without_second_disconnect(self):
        attempt = self.write_logs(cleanup_verified=True)
        trial = {"path": str(attempt)}
        with patch.object(calibrate_puzzle, "return_game_to_main_menu") as fallback, \
             patch("wrapper.is_game_running", return_value=True):
            result = calibrate_puzzle.batch_menu_cleanup([trial])

        fallback.assert_not_called()
        self.assertEqual(result["cleanup_status"], "verified")
        self.assertTrue(result["portal_2_running"])
        self.assertEqual(result["attempt_main_menu_cleanup"]["status"], "verified")

    def test_verified_attempt_cleanup_reads_post_menu_sidecar(self):
        attempt = self.attempts / "cube_sidecar"
        attempt.mkdir()
        (attempt / "cleanup.json").write_text(json.dumps({
            "schema": "shionn_gameplay_cleanup_v1",
            "status": "verified",
            "main_menu_cleanup": {"status": "verified"},
        }))
        self.assertEqual(calibrate_puzzle.verified_attempt_cleanup(attempt), {
            "status": "verified",
        })

    def test_batch_uses_fallback_when_attempt_cleanup_is_unverified(self):
        attempt = self.write_logs(cleanup_verified=False)
        expected = {"status": "verified", "cleanup_status": "verified"}
        with patch.object(calibrate_puzzle, "return_game_to_main_menu", return_value=expected) as fallback:
            result = calibrate_puzzle.batch_menu_cleanup([{"path": str(attempt)}])

        fallback.assert_called_once_with(calibrate_puzzle.PORT)
        self.assertEqual(result, expected)

    def test_desktop_lock_rejects_another_batch(self):
        with calibrate_puzzle.desktop_lock():
            with self.assertRaisesRegex(RuntimeError, "owns the desktop"):
                with calibrate_puzzle.desktop_lock():
                    self.fail("A second batch obtained the desktop lock")

    def test_already_open_game_never_starts_steam(self):
        with (patch.object(calibrate_puzzle, "netconsole_ready", return_value=True),
              patch.object(calibrate_puzzle.subprocess, "Popen") as launch):
            calibrate_puzzle.ensure_game(allow_launch=True)
        launch.assert_not_called()

    def test_closed_game_requires_launch_authorization(self):
        with (patch.object(calibrate_puzzle, "netconsole_ready", return_value=False),
              patch.object(calibrate_puzzle.subprocess, "Popen") as launch,
              self.assertRaisesRegex(RuntimeError, "netconsole is unavailable")):
            calibrate_puzzle.ensure_game(allow_launch=False)
        launch.assert_not_called()

    def test_authorized_launch_waits_until_netconsole_is_ready(self):
        with (patch.object(calibrate_puzzle, "netconsole_ready", side_effect=[False, False, True]),
              patch.object(calibrate_puzzle.subprocess, "Popen") as launch,
              patch.object(calibrate_puzzle.time, "sleep") as wait,
              patch.object(calibrate_puzzle, "steam_environment", return_value={"DISPLAY": ":1"})):
            launch.return_value.poll.return_value = 0
            calibrate_puzzle.ensure_game(allow_launch=True)
        launch.assert_called_once()
        self.assertEqual(launch.call_args.args[0], ["steam", "-applaunch", "620", "-netconport", "8020"])
        self.assertEqual(launch.call_args.kwargs["env"]["DISPLAY"], ":1")
        wait.assert_called_once_with(1)

    def test_bundle_verification_uses_offline_python_verifier(self):
        from subprocess import CompletedProcess

        with patch.object(calibrate_puzzle.subprocess, "run",
                          return_value=CompletedProcess([], 0)) as verify:
            self.assertTrue(calibrate_puzzle.verify_bundle(self.bundle))
        self.assertEqual(verify.call_args.args[0], [
            sys.executable, "-m", "scripts.diagnostics.verify_teacher_bundle",
            "--bundle", str(self.bundle),
        ])

    def test_desktop_reidentifies_a_missing_session(self):
        from subprocess import CompletedProcess

        responses = [
            CompletedProcess([], 1, "", ""),
            CompletedProcess([], 0, '[{"instance":"desktop","wl_socket":"wayland-1"}]', ""),
            CompletedProcess([], 0, '[{"name":"DP-1"}]', ""),
        ]
        with (patch.dict(calibrate_puzzle.os.environ, {}, clear=True),
              patch.object(calibrate_puzzle.subprocess, "run", side_effect=responses)):
            self.assertEqual(calibrate_puzzle.desktop_monitors(), [{"name": "DP-1"}])
            self.assertEqual(calibrate_puzzle.os.environ["HYPRLAND_INSTANCE_SIGNATURE"], "desktop")
            self.assertEqual(calibrate_puzzle.os.environ["WAYLAND_DISPLAY"], "wayland-1")

    def test_steam_receives_only_missing_desktop_settings(self):
        from subprocess import CompletedProcess

        result = CompletedProcess([], 0, "DISPLAY=:1\nXAUTHORITY=/tmp/cookie\nOTHER=value\n", "")
        with (patch.dict(calibrate_puzzle.os.environ, {"DISPLAY": ":2"}, clear=True),
              patch.object(calibrate_puzzle.subprocess, "run", return_value=result)):
            self.assertEqual(calibrate_puzzle.steam_environment(),
                             {"DISPLAY": ":2", "XAUTHORITY": "/tmp/cookie"})
