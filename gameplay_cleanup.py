"""Shared best-effort shutdown helpers for live Portal 2 runners."""

from __future__ import annotations

import signal
import os
import json
import subprocess
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any


class GameplaySignalInterrupt(KeyboardInterrupt):
    """Raised after SIGINT/SIGTERM so normal runner ``finally`` blocks execute."""

    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"gameplay interrupted by {signal.Signals(signum).name}")


class GameplaySignalHandlers:
    """Install catchable stop signals and mask repeat signals during cleanup."""

    def __init__(self) -> None:
        self._previous: dict[int, Any] = {}
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        for signum in (signal.SIGINT, signal.SIGTERM):
            self._previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handle)
        self._installed = True

    @staticmethod
    def _handle(signum: int, _frame: Any) -> None:
        raise GameplaySignalInterrupt(signum)

    def begin_cleanup(self) -> None:
        if self._installed:
            for signum in self._previous:
                signal.signal(signum, signal.SIG_IGN)

    def restore(self) -> None:
        if not self._installed:
            return
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._installed = False


@contextmanager
def gameplay_signal_scope():
    """Install stop handlers for a batch, then suppress and restore on exit."""
    handlers = GameplaySignalHandlers()
    handlers.install()
    try:
        yield handlers
    finally:
        handlers.begin_cleanup()
        handlers.restore()


def run_gameplay_child(command: list[str], *, cwd: Any = None) -> int:
    """Run a gameplay child in its own process group and forward interruptions.

    SIGINT/SIGTERM handled by the batch parent are forwarded as SIGINT first so
    the child's normal cleanup can run. Escalation is bounded, and the parent
    can then perform its own menu-return fallback.
    """
    child = subprocess.Popen(command, cwd=cwd, start_new_session=True)
    try:
        return child.wait()
    except KeyboardInterrupt:
        if child.poll() is None:
            previous_handlers = {
                signum: signal.getsignal(signum)
                for signum in (signal.SIGINT, signal.SIGTERM)
            }
            try:
                for signum in previous_handlers:
                    signal.signal(signum, signal.SIG_IGN)
                for signum, timeout in (
                    (signal.SIGINT, 15),
                    (signal.SIGTERM, 15),
                    (signal.SIGKILL, 5),
                ):
                    if child.poll() is not None:
                        break
                    try:
                        os.killpg(child.pid, signum)
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=timeout)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                    except KeyboardInterrupt:
                        # Also tolerate an injected/reentrant repeat signal;
                        # advance to the next bounded escalation stage.
                        continue
            finally:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
        raise


def run_cleanup_steps(
    steps: Iterable[tuple[str, Callable[[], Any]]],
) -> dict[str, Any]:
    """Run every shutdown step, recording errors instead of skipping later work."""
    results: dict[str, Any] = {}
    for name, operation in steps:
        try:
            result = operation()
            status = (
                "failed"
                if isinstance(result, dict) and result.get("status") == "failed"
                else "ok"
            )
            results[name] = {"status": status, "result": result}
        except BaseException as error:  # cleanup must continue even on unusual failures
            results[name] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            }
    return results


def write_cleanup_record(directory: Any, record: dict[str, Any]) -> Path:
    """Atomically persist cleanup outcome separately from gameplay logs."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "cleanup.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return path


def read_cleanup_record(directory: Any) -> dict[str, Any] | None:
    """Read a post-attempt cleanup sidecar; return None for legacy attempts."""
    path = Path(directory) / "cleanup.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return record if isinstance(record, dict) else None


def request_main_menu(
    controller: Any,
    *,
    timeout: float = 2.0,
    poll_interval: float = 0.05,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Send the verified Source ``disconnect`` command and check its response.

    The expected Source response is ``Dropped <player> from server``. This is
    stronger than confirming that bytes were submitted, though it does not
    visually inspect the rendered menu.
    """
    sent = controller.send_command("disconnect")
    output = ""
    deadline = time.monotonic() + max(0.0, timeout)
    while sent and time.monotonic() < deadline:
        try:
            output = (output + controller.read_console(print_to_terminal=False))[-4096:]
        except Exception as error:
            return {
                "status": "failed",
                "command_sent": True,
                "error": f"console read failed: {type(error).__name__}: {error}",
                "output_tail": output[-500:],
            }
        lowered = output.casefold()
        if (
            ("dropped " in lowered and " from server" in lowered)
            or "not connected to a server" in lowered
            or "not connected" in lowered
        ):
            return {
                "status": "verified",
                "command_sent": True,
                "verification": "Source confirmed a local-server disconnect or existing menu state",
                "output_tail": output[-500:],
            }
        sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
    return {
        "status": "failed",
        "command_sent": bool(sent),
        "error": (
            "netconsole rejected disconnect"
            if not sent else "no Source disconnect acknowledgement before timeout"
        ),
        "output_tail": output[-500:],
    }


def return_game_to_main_menu(port: int = 8020, timeout: float = 2.0) -> dict[str, Any]:
    """Connect briefly and request menu return for a batch-level fallback."""
    from wrapper import Portal2Controller, is_game_running

    controller = None
    result: dict[str, Any] = {
        "status": "failed", "cleanup_status": "failed",
        "error": "menu cleanup did not start",
    }
    try:
        if not is_game_running():
            return {
                "status": "failed", "cleanup_status": "failed",
                "error": "Portal 2 process is not running",
            }
        controller = Portal2Controller(port, log_file=None)
        if not controller.connect():
            return {
                "status": "failed", "cleanup_status": "failed",
                "error": f"could not connect to Portal 2 port {port}",
            }

        # Keep the menu request independent from input release. A broken or
        # unavailable input channel must be reported, but must not prevent the
        # best-effort disconnect command from being sent.
        steps = run_cleanup_steps([
            ("release_all_inputs", controller.clear_replay_inputs),
            ("return_to_main_menu", lambda: request_main_menu(controller, timeout=timeout)),
        ])
        release = steps["release_all_inputs"]
        menu = steps["return_to_main_menu"].get("result", {})
        result = {
            "status": menu.get("status", "failed") if isinstance(menu, dict) else "failed",
            "cleanup_status": "verified",
            "key_release_submitted": (
                release.get("status") == "ok" and release.get("result") is True
            ),
            "steps": steps,
        }
        if not result["key_release_submitted"]:
            result["cleanup_status"] = "failed"
            result["release_error"] = release.get("error") or "one or more key/button releases were rejected"
        if not isinstance(menu, dict) or menu.get("status") != "verified":
            result["cleanup_status"] = "failed"
            result["error"] = menu.get("error", "main-menu return was not verified") if isinstance(menu, dict) else "main-menu return produced no result"
        if not is_game_running():
            result["status"] = "failed"
            result["cleanup_status"] = "failed"
            result["error"] = "Portal 2 exited during menu cleanup"
    except Exception as error:
        result = {
            "status": "failed",
            "cleanup_status": "failed",
            "error": f"menu cleanup raised {type(error).__name__}: {error}",
        }
    finally:
        if controller is not None:
            try:
                controller.disconnect()
            except Exception as error:
                result["status"] = "failed"
                result["cleanup_status"] = "failed"
                result["disconnect_error"] = f"{type(error).__name__}: {error}"
    return result


def cleanup_live_controller(controller: Any) -> dict[str, Any]:
    """Release a recording/recovery controller and return to the menu at exit."""
    steps = run_cleanup_steps([
        ("stop_policy_actions", controller.stop_policy_actions),
        ("release_policy_actions", controller.release_policy_actions),
        ("release_all_inputs", controller.clear_replay_inputs),
        ("detach_virtual_input_devices", controller.close_virtual_input_devices),
        ("return_to_main_menu", lambda: request_main_menu(controller)),
        ("disconnect_controller", controller.disconnect),
    ])
    release_diagnostics = getattr(controller, "last_replay_release", None)
    if isinstance(release_diagnostics, dict):
        # Preserve per-channel evidence alongside the aggregate boolean.
        steps["release_all_inputs"]["diagnostics"] = release_diagnostics
    menu = steps.get("return_to_main_menu", {}).get("result", {})
    release_ok = all(
        steps[name].get("status") == "ok" and steps[name].get("result") is not False
        for name in ("release_policy_actions", "release_all_inputs")
    )
    menu_ok = isinstance(menu, dict) and menu.get("status") == "verified"
    failures = {
        name: result for name, result in steps.items()
        if result.get("status") == "failed"
    }
    if not release_ok:
        release_failure = {
            "status": "failed",
            "error": "input release was rejected",
        }
        if isinstance(release_diagnostics, dict):
            release_failure["diagnostics"] = release_diagnostics
        failures["release_all_inputs"] = release_failure
    if not menu_ok:
        failures["return_to_main_menu"] = {"status": "failed", "result": menu}
    return {
        "status": "verified" if release_ok and menu_ok and not failures else "failed",
        "steps": steps,
        "main_menu": menu,
        "failures": failures,
    }
