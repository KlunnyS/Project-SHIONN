import signal
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from gameplay_cleanup import (
    GameplaySignalHandlers,
    GameplaySignalInterrupt,
    cleanup_live_controller,
    request_main_menu,
    read_cleanup_record,
    run_cleanup_steps,
    run_gameplay_child,
    write_cleanup_record,
)


class GameplayCleanupTests(unittest.TestCase):
    def test_cleanup_steps_run_after_normal_exit_and_continue_after_failure(self):
        events = []

        def failing_step():
            events.append("release")
            raise OSError("uinput is gone")

        results = run_cleanup_steps([
            ("release_inputs", failing_step),
            ("disconnect", lambda: events.append("disconnect")),
        ])

        self.assertEqual(events, ["release", "disconnect"])
        self.assertEqual(results["release_inputs"]["status"], "failed")
        self.assertEqual(results["disconnect"]["status"], "ok")

    def test_cleanup_steps_propagate_structured_failure_and_continue(self):
        events = []
        detail = {"status": "failed", "error": "netconsole refused disconnect"}

        results = run_cleanup_steps([
            ("return_to_menu", lambda: events.append("menu") or detail),
            ("disconnect_controller", lambda: events.append("disconnect")),
        ])

        self.assertEqual(events, ["menu", "disconnect"])
        self.assertEqual(results["return_to_menu"]["status"], "failed")
        self.assertEqual(results["return_to_menu"]["result"], detail)
        self.assertEqual(results["disconnect_controller"]["status"], "ok")

    def test_finally_cleanup_runs_after_exception_and_signal_interruption(self):
        for interrupt in (RuntimeError("attempt failed"), GameplaySignalInterrupt(signal.SIGINT)):
            with self.subTest(interrupt=type(interrupt).__name__):
                events = []
                with self.assertRaises(type(interrupt)):
                    try:
                        raise interrupt
                    finally:
                        run_cleanup_steps([
                            ("release", lambda: events.append("release")),
                            ("menu", lambda: events.append("menu")),
                        ])
                self.assertEqual(events, ["release", "menu"])

    def test_signal_handlers_raise_catchable_interrupt_and_restore(self):
        previous_int = signal.getsignal(signal.SIGINT)
        previous_term = signal.getsignal(signal.SIGTERM)
        handlers = GameplaySignalHandlers()
        handlers.install()
        try:
            with self.assertRaises(GameplaySignalInterrupt) as caught:
                handlers._handle(signal.SIGTERM, None)
            self.assertEqual(caught.exception.signum, signal.SIGTERM)
            handlers.begin_cleanup()
            self.assertIs(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
        finally:
            handlers.restore()
        self.assertIs(signal.getsignal(signal.SIGINT), previous_int)
        self.assertIs(signal.getsignal(signal.SIGTERM), previous_term)

    def test_batch_forwards_parent_interruption_to_child_process_group(self):
        child = Mock()
        child.pid = 2345
        child.poll.side_effect = [None, None]
        child.wait.side_effect = [GameplaySignalInterrupt(signal.SIGTERM), 0]
        with patch("gameplay_cleanup.subprocess.Popen", return_value=child) as popen, \
             patch("gameplay_cleanup.os.killpg") as kill_group:
            with self.assertRaises(GameplaySignalInterrupt):
                run_gameplay_child(["python", "run_imitation.py"], cwd="/repo")

        popen.assert_called_once_with(
            ["python", "run_imitation.py"], cwd="/repo", start_new_session=True,
        )
        kill_group.assert_called_once_with(2345, signal.SIGINT)
        child.wait.assert_called_with(timeout=15)

    def test_batch_escalates_even_if_a_repeat_interrupt_hits_cleanup(self):
        child = Mock()
        child.pid = 2346
        child.poll.side_effect = [None, None, None]
        child.wait.side_effect = [
            GameplaySignalInterrupt(signal.SIGTERM),
            GameplaySignalInterrupt(signal.SIGINT),
            0,
        ]
        with patch("gameplay_cleanup.subprocess.Popen", return_value=child), \
             patch("gameplay_cleanup.os.killpg") as kill_group:
            with self.assertRaises(GameplaySignalInterrupt):
                run_gameplay_child(["python", "run_imitation.py"])

        self.assertEqual(
            kill_group.call_args_list,
            [unittest.mock.call(2346, signal.SIGINT),
             unittest.mock.call(2346, signal.SIGTERM)],
        )

    def test_main_menu_request_requires_source_acknowledgement(self):
        controller = Mock()
        controller.send_command.return_value = True
        controller.read_console.return_value = "Dropped test-user from server (Server shutting down)"

        result = request_main_menu(controller, timeout=0.1, poll_interval=0)

        self.assertEqual(result["status"], "verified")
        controller.send_command.assert_called_once_with("disconnect")

    def test_main_menu_request_reports_unverified_command(self):
        controller = Mock()
        controller.send_command.return_value = True
        controller.read_console.return_value = ""

        with patch("gameplay_cleanup.time.monotonic", side_effect=[0.0, 1.0]):
            result = request_main_menu(controller, timeout=0.1, poll_interval=0)

        self.assertEqual(result["status"], "failed")
        self.assertIn("no Source disconnect acknowledgement", result["error"])

    def test_batch_fallback_attempts_menu_even_if_input_release_raises(self):
        controller = Mock()
        controller.connect.return_value = True
        controller.clear_replay_inputs.side_effect = OSError("uinput unavailable")
        controller.send_command.return_value = True
        controller.read_console.return_value = "Dropped player from server"
        with patch("wrapper.Portal2Controller", return_value=controller), \
             patch("wrapper.is_game_running", return_value=True):
            from gameplay_cleanup import return_game_to_main_menu
            result = return_game_to_main_menu()

        controller.send_command.assert_called_once_with("disconnect")
        controller.disconnect.assert_called_once()
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["cleanup_status"], "failed")
        self.assertFalse(result["key_release_submitted"])
        self.assertIn("uinput unavailable", result["release_error"])

    def test_batch_fallback_reports_menu_failure_and_still_disconnects(self):
        controller = Mock()
        controller.connect.return_value = True
        controller.clear_replay_inputs.return_value = True
        controller.send_command.return_value = False
        with patch("wrapper.Portal2Controller", return_value=controller), \
             patch("wrapper.is_game_running", return_value=True):
            from gameplay_cleanup import return_game_to_main_menu
            result = return_game_to_main_menu()

        controller.disconnect.assert_called_once()
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["cleanup_status"], "failed")
        self.assertTrue(result["key_release_submitted"])
        self.assertIn("netconsole rejected disconnect", result["error"])

    def test_controller_cleanup_detaches_devices_before_menu_and_disconnect(self):
        events = []
        controller = Mock()
        controller.stop_policy_actions.side_effect = lambda: events.append("stop")
        controller.release_policy_actions.side_effect = lambda: events.append("release_policy")
        controller.clear_replay_inputs.side_effect = lambda: events.append("release_all")
        controller.close_virtual_input_devices.side_effect = lambda: events.append("detach")
        controller.send_command.side_effect = lambda command: events.append(command) or True
        controller.read_console.return_value = "Dropped player from server"
        controller.disconnect.side_effect = lambda: events.append("disconnect")

        result = cleanup_live_controller(controller)

        self.assertEqual(events, [
            "stop", "release_policy", "release_all", "detach", "disconnect",
            "disconnect",
        ])
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["main_menu"]["status"], "verified")

    def test_controller_cleanup_preserves_release_diagnostics_on_failure(self):
        diagnostics = {
            "commands": {"forward": False, "use": False},
            "virtual_keys": {},
            "virtual_buttons": {"272": True},
            "game_consumed": None,
            "engine_queue_drained": None,
        }
        controller = Mock()
        controller.stop_policy_actions.return_value = None
        controller.release_policy_actions.return_value = True
        controller.clear_replay_inputs.return_value = False
        controller.close_virtual_input_devices.return_value = {
            "mouse": "closed", "keyboard": "not_created",
        }
        controller.disconnect.return_value = None
        controller.last_replay_release = diagnostics
        controller.send_command.return_value = False

        result = cleanup_live_controller(controller)

        self.assertEqual(result["status"], "failed")
        self.assertEqual(
            result["steps"]["release_all_inputs"]["diagnostics"], diagnostics
        )
        self.assertEqual(
            result["failures"]["release_all_inputs"]["diagnostics"], diagnostics
        )
        self.assertEqual(
            result["failures"]["release_all_inputs"]["status"], "failed"
        )
        with tempfile.TemporaryDirectory() as directory:
            write_cleanup_record(directory, result)
            persisted = read_cleanup_record(directory)
        self.assertEqual(
            persisted["steps"]["release_all_inputs"]["diagnostics"],
            diagnostics,
        )

    def test_cleanup_record_is_atomic_json_and_roundtrips(self):
        with tempfile.TemporaryDirectory() as directory:
            record = {"schema": "shionn_gameplay_cleanup_v1", "status": "verified"}
            path = write_cleanup_record(directory, record)
            self.assertEqual(path.name, "cleanup.json")
            self.assertEqual(json.loads(path.read_text()), record)
            self.assertEqual(read_cleanup_record(directory), record)
            self.assertFalse(Path(directory, "cleanup.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
