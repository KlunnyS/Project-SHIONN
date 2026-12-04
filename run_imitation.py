"""Run a trained SHIONN imitation policy against a live Portal 2 window."""

from __future__ import annotations

# Python standard library: CLI, processes, threads, timing, and attempt logs.
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# Installed dependencies: input devices and numerical frame arrays.
import evdev
import numpy as np

# Project modules at the repository root: capture and Portal 2 control.
from recorder import FFmpegVideoWriter, WaylandCamera, get_default_output
from wrapper import Portal2Controller, is_game_running, launch_game
from episode_events import EpisodeEvent, EpisodeEventStream
from live_input_telemetry import CameraTelemetry, DesktopTelemetry, angle_delta
from focus_guard import FOCUS_GUARD_EXIT_CODE, FocusGuardViolation, HyprlandFocusGuard
from gameplay_cleanup import (
    GameplaySignalHandlers,
    request_main_menu,
    run_cleanup_steps,
    write_cleanup_record,
)


PORTAL_WINDOW_CLASS = "steam_app_620"
GAMESCOPE_WINDOW_CLASS = "gamescope"
DIAGNOSTIC_MIN_SECONDS = 1.0
WALL_STUCK_VISUAL_DELTA = 0.05
TURN_LOOP_MOUSE_MIN_ABS = 45
POLICY_FREEZE_STOP_SECONDS = 10.0
PLAYER_ANGLES_PATTERN = re.compile(
    r"setang\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)"
)
STARTUP_PITCH_TOLERANCE = 8.0


def classify_terminal_events(
    console_output: str, max_seconds: float
) -> tuple[bool, bool]:
    """Return (terminal event received, chamber timeout ignored)."""
    stream = EpisodeEventStream()
    events = collect_console_events(stream, console_output)
    return classify_episode_events(events, max_seconds)


def collect_console_events(
    stream: EpisodeEventStream, console_output: str
) -> list[EpisodeEvent]:
    """Feed arbitrary TCP chunks to the shared line parser and drain events."""
    stream.feed(console_output)
    events = []
    while True:
        event = stream.pop()
        if event is None:
            return events
        events.append(event)


def collect_handoff_console_events(
    controller: Portal2Controller, stream: EpisodeEventStream,
    initial_output: str, settle_seconds: float = 0.1,
) -> list[EpisodeEvent]:
    """Briefly finish a partial line before ending policy control for handoff."""
    events = collect_console_events(stream, initial_output)
    deadline = time.monotonic() + max(0.0, settle_seconds)
    while stream.has_partial_line and time.monotonic() < deadline:
        time.sleep(0.005)
        events.extend(collect_console_events(
            stream, controller.read_console(print_to_terminal=False)
        ))
    return events


def classify_episode_events(
    events: list[EpisodeEvent], max_seconds: float
) -> tuple[bool, bool]:
    """Classify complete events without depending on TCP receive boundaries."""
    if any(event.name == "goal_reached" for event in events):
        return True, False

    failure_reasons = [event.value for event in events if event.name == "episode_failed"]
    if not failure_reasons:
        return False, False

    only_timeout = bool(failure_reasons) and all(
        reason.strip() == "timeout" for reason in failure_reasons
    )
    if max_seconds > 0 and only_timeout:
        return False, True
    return True, False


class EscapeKeyMonitor:
    """Watch physical keyboards for emergency stop and session controls."""

    def __init__(self, handoff_key: int | None = None, restart_key: int | None = None,
                 session_stop_key: int | None = None, *, watch_after_handoff=False) -> None:
        self._stop_requested = threading.Event()
        self._handoff_requested = threading.Event()
        self._restart_requested = threading.Event()
        self._session_stop_requested = threading.Event()
        self._stopping = threading.Event()
        self.handoff_key = handoff_key
        self.watch_after_handoff = watch_after_handoff
        self.restart_key = restart_key
        self.session_stop_key = session_stop_key
        self._devices: list[evdev.InputDevice] = []
        self._threads: list[threading.Thread] = []

    @property
    def stop_requested(self) -> bool:
        return self._stop_requested.is_set()

    @property
    def handoff_requested(self) -> bool:
        return self._handoff_requested.is_set()

    @property
    def restart_requested(self) -> bool:
        return self._restart_requested.is_set()

    @property
    def session_stop_requested(self) -> bool:
        return self._session_stop_requested.is_set()

    def clear_handoff(self) -> None:
        self._handoff_requested.clear()

    def wait(self, timeout: float) -> bool:
        return self._stop_requested.wait(timeout)

    def _watch_device(self, device: evdev.InputDevice) -> None:
        try:
            for event in device.read_loop():
                if self._stopping.is_set():
                    return
                if event.type == evdev.ecodes.EV_KEY and event.value == 1:
                    if event.code == evdev.ecodes.KEY_ESC:
                        self._stop_requested.set()
                        return
                    if event.code == self.session_stop_key:
                        self._session_stop_requested.set()
                        return
                    if event.code == self.restart_key:
                        self._restart_requested.set()
                        return
                    if event.code == self.handoff_key:
                        self._handoff_requested.set()
                        if not self.watch_after_handoff:
                            return
        except OSError:
            if not self._stopping.is_set():
                print(f"Warning: Escape-key monitor lost {device.path} ({device.name})")

    def start(self) -> None:
        for path in evdev.list_devices():
            try:
                device = evdev.InputDevice(path)
                keys = device.capabilities().get(evdev.ecodes.EV_KEY, [])
            except OSError:
                continue
            name = device.name.casefold()
            if (
                evdev.ecodes.KEY_ESC not in keys
                or evdev.ecodes.KEY_W not in keys
                or evdev.ecodes.KEY_A not in keys
                or "virtual" in name
                or "uinput" in name
                or "portal2-wrapper" in name
            ):
                device.close()
                continue
            self._devices.append(device)

        if not self._devices:
            raise RuntimeError(
                "No readable physical keyboard with an Escape key was found; "
                "check /dev/input/event* permissions"
            )

        for device in self._devices:
            thread = threading.Thread(
                target=self._watch_device,
                args=(device,),
                name=f"escape-monitor-{Path(device.path).name}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)
        device_names = ", ".join(device.name for device in self._devices)
        print(f"Escape-key stop enabled: {device_names}")

    def stop(self) -> None:
        self._stopping.set()
        for device in self._devices:
            device.close()
        for thread in self._threads:
            thread.join(timeout=0.5)
        self._devices.clear()
        self._threads.clear()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a trained imitation checkpoint in Portal 2.",
        allow_abbrev=False,
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("models/imitation/checkpoints/best.pt"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--jump-threshold", type=float,
                        help="Override the binary jump decision threshold for live runs")
    parser.add_argument("--move-w-threshold", type=float,
                        help="Override the forward decision threshold for a live calibration test")
    parser.add_argument("--mouse-decode", choices=("argmax", "hierarchical", "expected"),
                        default="argmax", help="Opt-in decoder for binned mouse heads; argmax preserves current behavior")
    parser.add_argument("--mouse-move-threshold", type=float, default=0.5,
                        help="Hierarchical decoder emits zero when P(zero) is at least this threshold")
    parser.add_argument(
        "--mouse-max-abs", type=int,
        help="Clamp applied mouse dx/dy to +/- this value while preserving raw predictions in JSONL",
    )
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument('--expert-replay',type=Path,help='Diagnostic oracle episode; no neural policy is used')
    parser.add_argument('--replay-encoding',choices=('raw','binned'),default='raw')
    parser.add_argument('--replay-decoder-manifest',type=Path)
    parser.add_argument('--replay-decoder-id')
    parser.add_argument('--replay-terminal-hold-ticks',type=int,choices=(0,3),default=0,
                        help='Synthetic diagnostic only: hold final movement for3ticks, never repeat mouse')
    parser.add_argument('--replay-clear-inputs', action='store_true',
                        help='Opt-in unconditional command/button release before final replay reload')
    parser.add_argument('--replay-input-guard','--input-ownership-guard',dest='replay_input_guard',action='store_true')
    parser.add_argument('--verify-start-source',type=Path)
    parser.add_argument('--experimental-mouse-decoder-manifest',type=Path)
    parser.add_argument('--experimental-mouse-decoder-id')
    parser.add_argument("--model-fps", type=float, default=None,
                        help="Decision rate; defaults to --fps and must divide it evenly. Capture/input stay at --fps")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--output", help="Wayland output name from `wf-recorder -L`; defaults to the first output")
    parser.add_argument("--map", dest="map_name", help="Optional map to load after connecting, for example puzzlemaker/preview")
    parser.add_argument("--countdown", type=float, default=3.0)
    parser.add_argument("--post-preflight-settle", type=float,
                        help="Wait after the final preflight map reload; default max(0.25, countdown), 0.25 reproduces old timing")
    parser.add_argument("--max-seconds", type=float, default=60.0, help="Stop automatically; use 0 to run until Ctrl+C")
    parser.add_argument("--disable-chamber-timeout", action="store_true",
                        help="Require the installed SHIONN VScript to acknowledge timeout suppression")
    parser.add_argument("--dry-run", action="store_true", help="Print predictions without sending actions to Portal 2")
    parser.add_argument("--no-launch", action="store_true", help="Fail instead of launching Portal 2 when it is not running")
    parser.add_argument("--cube-approach", type=Path, help="Development-only cube extent detector")
    parser.add_argument("--cube-guarded-pulse", action="store_true",
                        help="Limit cube approach to one brief forward pulse without a pickup-range claim")
    parser.add_argument("--cube-sustained", action="store_true",
                        help="Run the bounded repeated-pulse cube approach pilot")
    parser.add_argument("--cube-pickup-aim", action="store_true",
                        help="Align the crosshair after the sustained approach stop cue")
    parser.add_argument("--cube-pickup-vertical-deadband", type=float, default=0.035,
                        help="Vertical normalized-error deadband for pickup aiming (default: 0.035)")
    parser.add_argument("--cube-autonomous-pickup", action="store_true",
                        help="Attempt one stationary use and log screenshot confirmation")
    parser.add_argument("--cube-minimum-pickup-area", type=int, default=900,
                        help="Screenshot pixel-area gate for pickup approach (default: 900)")
    parser.add_argument("--cube-pickup-local-aim", action="store_true",
                        help="Use a stable local blue cue for vertical pickup aim when the extent peak drifts")
    parser.add_argument("--cube-carry", action="store_true",
                        help="Continue visually confirmed pickup into a carry pilot")
    parser.add_argument("--cube-visual-memory", action="store_true",
                        help="Use experimental screenshot-memory cube/button reacquisition with --cube-carry")
    parser.add_argument("--cube-button-loss-probe", action="store_true",
                        help="Induce bounded screenshot-confirmed button loss for matched carry reacquisition tests")
    parser.add_argument("--cube-target-loss-probe", action="store_true",
                        help="Induce bounded screenshot-confirmed cube loss before pickup and score controller reacquisition")
    parser.add_argument("--cube-verify-exit", type=Path,
                        help="After placement, turn in place to verify the exit looks open")
    parser.add_argument("--cube-traverse-exit", action="store_true",
                        help="Walk toward the verified open aperture using screenshot feedback")
    parser.add_argument("--cube-place", action="store_true",
                        help="Release once at the visual placement candidate")
    parser.add_argument("--cube-early-floor-tracking", action="store_true",
                        help="Restrict cube peaks during the first 16 forward updates")
    parser.add_argument("--cube-spawn-floor-search", action="store_true",
                        help="Ignore upper-screen cube peaks before first forward motion from spawn")
    parser.add_argument("--cube-direct-placement", action="store_true",
                        help="Use direct visual placement alignment without the repositioning maneuver")
    parser.add_argument("--cube-reject-edge-contact", action="store_true",
                        help="Keep aligning when held contact is with a clearly off-center pad")
    parser.add_argument("--cube-coordinated-carry-start", action="store_true",
                        help="Try one held-cube turn paired with a right strafe just after pickup")
    parser.add_argument("--cube-early-carry-correction", action="store_true",
                        help="Try one exposed-pad turn and lateral correction before close placement")
    parser.add_argument("--cube-carry-centered", action="store_true",
                        help="Use the smaller approach offset for the cube placement trial")
    parser.add_argument("--cube-staged-contact", action="store_true",
                        help="After preflight, wait for P at a manually staged held contact")
    parser.add_argument("--cube-close-in", action="store_true",
                        help="Allow up to three short centered advance pulses before the pickup probe")
    parser.add_argument("--cube-door-start", action="store_true", help="Restore the registered approach evaluation pose")
    parser.add_argument("--virtual-policy-input", action="store_true",
                        help="Send policy keyboard and mouse events via uinput using standard bindings")
    parser.add_argument("--continue-after-event", action="store_true", help="Keep running after goal/failure events")
    parser.add_argument("--recovery-handoff", action="store_true",
                        help="Enable P to stop the policy at its current position for a recovery recording")
    parser.add_argument("--record-video", action="store_true", help="Save the frames seen by the policy as an MP4")
    parser.add_argument("--recording-dir", type=Path, default=Path("model_attempts"), help="Directory for --record-video output")
    parser.add_argument("--log-actions", action="store_true", help="Save structured per-tick diagnostics without requiring video recording")
    parser.add_argument("--log-file", type=Path, help="Custom JSONL diagnostics path; implies --log-actions")
    parser.add_argument("--verbose", action="store_true", help="Print a concise runtime status line once per second")
    parser.add_argument("--status-every", type=float, default=1.0, help="Seconds between --verbose status lines")
    parser.add_argument("--telemetry-hz", type=float, default=15.0,
                        help="Target desktop/camera sampling rate, independent of status printing (1–20 Hz)")
    parser.add_argument("--mouse-preflight", action="store_true",
                        help="Verify bidirectional mouse capture, then reload --map before inference; requires --keep-focused")
    parser.add_argument("--keep-focused", action="store_true", help="Focus Portal 2 and restore focus if it is lost")
    parser.add_argument("--hyprland-focus-guard", action="store_true",
                        help="Temporarily disable hover focus; stop on focus/window/workspace changes instead of refocusing")
    parser.add_argument("--hyprland-confine-pointer", action="store_true",
                        help="Add a temporary game-window confinement rule; implies focus guard and requires mouse preflight")
    parser.add_argument("--hyprland-instance", default="auto", help="Hyprland instance signature; auto discovers it for SSH sessions")
    args = parser.parse_args(argv)
    if args.hyprland_confine_pointer:
        args.hyprland_focus_guard = True
    if args.post_preflight_settle is not None:
        if not args.mouse_preflight:
            parser.error("--post-preflight-settle requires --mouse-preflight")
        if not np.isfinite(args.post_preflight_settle) or args.post_preflight_settle < 0:
            parser.error("--post-preflight-settle must be finite and nonnegative")
    return args


def validate_cube_minimum_pickup_area(area: int, autonomous_pickup: bool) -> None:
    """Keep experimental pickup thresholds bounded and explicitly opted in."""
    if not 1 <= area <= 20000:
        raise ValueError("--cube-minimum-pickup-area must be between 1 and 20000")
    if area != 900 and not autonomous_pickup:
        raise ValueError("A non-default pickup-area gate requires --cube-autonomous-pickup")


def validate_cube_pickup_local_aim(enabled: bool, autonomous_pickup: bool, pickup_aim: bool) -> None:
    """Require local pickup aim fallback to be an explicit pickup-aim experiment."""
    if enabled and (not autonomous_pickup or not pickup_aim):
        raise ValueError("--cube-pickup-local-aim requires --cube-autonomous-pickup and --cube-pickup-aim")


def validate_cube_pickup_vertical_deadband(value: float, pickup_aim: bool) -> None:
    """Bound vertical pickup-aim deadband and require its explicit mode."""
    if not 0.005 <= value <= 0.20:
        raise ValueError("--cube-pickup-vertical-deadband must be between 0.005 and 0.20")
    if value != 0.035 and not pickup_aim:
        raise ValueError("A non-default pickup vertical deadband requires --cube-pickup-aim")


def validate_cube_pickup_start_scope(args, registered_start_authorized=False) -> None:
    """Keep registered-start pickup behind the validated adapter and bounded mode."""
    if registered_start_authorized and not args.cube_door_start:
        raise ValueError("Registered-start pickup requires the registered-start adapter")
    if registered_start_authorized and not (
        args.cube_close_in and args.cube_sustained and args.cube_pickup_aim
        and args.cube_autonomous_pickup
    ):
        raise ValueError(
            "Registered-start pickup requires close-in, sustained approach, and pickup aim"
        )
    if registered_start_authorized and (
        args.cube_place or args.cube_staged_contact or args.cube_button_loss_probe
        or args.cube_target_loss_probe or args.cube_verify_exit is not None
        or args.cube_traverse_exit
    ):
        raise ValueError(
            "Registered-start pickup is limited to approach/pickup/carry verification"
        )
    if args.cube_autonomous_pickup and (
        not args.cube_close_in
        or (args.cube_door_start and not registered_start_authorized)
    ):
        raise ValueError(
            "--cube-autonomous-pickup requires close-in mode and the original spawn; "
            "registered starts require the explicit adapter opt-in"
        )


def wait_post_preflight(monitor, seconds, log):
    """Bounded, interruptible settle after the FINAL reload; no game input."""
    started = time.monotonic()
    log.write("startup_settle", phase="started", requested_seconds=seconds,
              started_monotonic=started, startup_timing_version=2)
    cancelled = monitor.wait(seconds)
    log.write("startup_settle", phase="cancelled" if cancelled else "complete",
              requested_seconds=seconds, elapsed_seconds=time.monotonic() - started,
              startup_timing_version=2)
    return not cancelled


def make_attempt_recording_path(
    recording_dir: Path, now: datetime | None = None
) -> Path:
    """Create the separate model-attempt directory and return a unique MP4 path."""
    recording_dir.mkdir(parents=True, exist_ok=True)
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")
    return recording_dir / f"attempt_{timestamp}.mp4"


class AttemptLog:
    """Line-buffered JSONL diagnostics that remain useful after interruption."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()

    def write(self, record_type: str, **values) -> None:
        record = {
            "type": record_type,
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_seconds": time.monotonic(),
            **values,
        }
        with self._lock:
            self._handle.write(json.dumps(record, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self._handle.close()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cube_policy_source_fingerprints(
    *, visual_memory: bool, button_loss_probe: bool = False,
    cube_target_loss_probe: bool = False,
) -> dict[str, str]:
    """Fingerprint the runner and local code used by cube approach/carry modes."""
    root = Path(__file__).resolve().parent
    paths = [
        root / "run_imitation.py",
        root / "models/imitation/cube_approach.py",
        root / "models/imitation/cube_pickup.py",
        root / "models/imitation/cube_carry.py",
        root / "models/imitation/cube_heatmap.py",
        root / "models/imitation/puzzle_landmarks.py",
    ]
    if visual_memory:
        paths.extend((
            root / "models/imitation/memory_aware_carry.py",
            root / "models/imitation/visual_memory.py",
        ))
    if button_loss_probe:
        paths.append(root / "models/imitation/button_loss_probe.py")
    if cube_target_loss_probe:
        paths.append(root / "models/imitation/cube_loss_probe.py")
    return {
        str(path.relative_to(root)): sha256_file(path)
        for path in paths
    }


def hyprland_instance_candidates(instance: str = "auto") -> list[str]:
    """Find usable Hyprland signatures even when SSH omitted the session env."""
    if instance and instance != "auto":
        return [instance]
    candidates = []
    environment_instance = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if environment_instance:
        candidates.append(environment_instance)
    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    socket_root = runtime_dir / "hypr"
    try:
        discovered = sorted(
            (path for path in socket_root.iterdir() if path.is_dir()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    except OSError:
        discovered = []
    candidates.extend(path.name for path in discovered if path.name not in candidates)
    return candidates


def is_portal_window(window: dict) -> bool:
    """Accept either Portal's XWayland surface or its Gamescope wrapper."""
    if window.get("class") == PORTAL_WINDOW_CLASS:
        return True
    return (
        window.get("class") == GAMESCOPE_WINDOW_CLASS
        and isinstance(window.get("title"), str)
        and bool(re.fullmatch(r"PORTAL 2(?: - .*)?", window["title"], re.IGNORECASE))
    )


def niri_is_active() -> bool:
    """Detect a Niri session from its IPC socket environment."""
    return bool(os.environ.get("NIRI_SOCKET")) and shutil.which("niri") is not None


def query_niri_active_window() -> dict | None:
    """Return a normalized focused-window record from Niri's documented IPC."""
    if not niri_is_active():
        return None
    try:
        result = subprocess.run(
            ["niri", "msg", "--json", "focused-window"], check=True,
            capture_output=True, text=True, timeout=2,
        )
        window = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    if not isinstance(window, dict):
        return None
    app_id = window.get("app_id") or ""
    title = window.get("title") or ""
    normalized = {
        "address": window.get("id"), "class": app_id, "title": title,
        "workspace": {"id": window.get("workspace_id")},
        # Niri's stable Window IPC type does not expose a fullscreen flag.
        "fullscreen": None,
        "niri_window_id": window.get("id"), "window_manager": "niri",
    }
    # Gamescope's title identifies the wrapped Portal window in current Steam
    # setups; direct XWayland Portal windows use Steam's app ID/class.
    normalized["portal_focused"] = (
        app_id == PORTAL_WINDOW_CLASS
        or (app_id == GAMESCOPE_WINDOW_CLASS and bool(
            re.fullmatch(r"PORTAL 2(?: - .*)?", title, re.IGNORECASE)
        ))
    )
    return normalized


def query_niri_workspace() -> dict | None:
    """Return focused Niri workspace metadata; cursor coordinates are not exposed."""
    if not niri_is_active():
        return None
    try:
        result = subprocess.run(
            ["niri", "msg", "--json", "workspaces"], check=True,
            capture_output=True, text=True, timeout=2,
        )
        workspaces = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None
    if not isinstance(workspaces, list):
        return None
    active = next((item for item in workspaces if item.get("is_focused")), None)
    if active is None:
        return None
    return {"id": active.get("id"), "name": active.get("name"),
            "monitor": active.get("output"), "window_manager": "niri"}


def query_hyprland_active_window(instance: str = "auto") -> dict | None:
    """Return a small active-window snapshot, or None outside Hyprland."""
    if niri_is_active():
        return query_niri_active_window()
    if shutil.which("hyprctl") is None:
        return None
    for candidate in hyprland_instance_candidates(instance):
        try:
            result = subprocess.run(
                ["hyprctl", "-i", candidate, "activewindow", "-j"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            window = json.loads(result.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            continue
        return {
            "address": window.get("address"),
            "class": window.get("class"),
            "title": window.get("title"),
            "monitor": window.get("monitor"),
            "workspace": window.get("workspace"),
            "fullscreen": window.get("fullscreen"),
            "at": window.get("at"),
            "size": window.get("size"),
            "xwayland": window.get("xwayland"),
            "window_manager": "hyprland",
            "portal_focused": is_portal_window(window),
            "hyprland_instance": candidate,
        }
    return None


def focus_portal_window(instance: str = "auto") -> dict | None:
    """Focus the exact visible Portal or Gamescope window, not another game."""
    if niri_is_active():
        try:
            result = subprocess.run(
                ["niri", "msg", "--json", "windows"], check=True,
                capture_output=True, text=True, timeout=2,
            )
            windows = json.loads(result.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            return None
        if not isinstance(windows, list):
            return None
        targets = [window for window in windows if isinstance(window, dict) and (
            window.get("app_id") == PORTAL_WINDOW_CLASS
            or (window.get("app_id") == GAMESCOPE_WINDOW_CLASS and re.fullmatch(
                r"PORTAL 2(?: - .*)?", str(window.get("title", "")), re.IGNORECASE
            ))
        )]
        if not targets:
            return None
        target = next((item for item in targets if item.get("app_id") == GAMESCOPE_WINDOW_CLASS), targets[0])
        try:
            subprocess.run(
                ["niri", "msg", "action", "focus-window", "--id", str(target["id"])],
                check=True, capture_output=True, text=True, timeout=2,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        time.sleep(0.1)
        status = query_niri_active_window()
        return status if status and status.get("niri_window_id") == target.get("id") else None
    if shutil.which("hyprctl") is None:
        return None
    for candidate in hyprland_instance_candidates(instance):
        try:
            clients_result = subprocess.run(
                ["hyprctl", "-i", candidate, "clients", "-j"],
                check=True, capture_output=True, text=True, timeout=2,
            )
            clients = json.loads(clients_result.stdout)
            targets = [
                window for window in clients
                if is_portal_window(window) and not window.get("hidden")
                and window.get("visible", True)
                and re.fullmatch(r"0x[0-9a-fA-F]+", str(window.get("address", "")))
            ]
            if not targets:
                continue
            # Gamescope owns the outer window when present; the nested game is
            # not a separate focus target in the host compositor.
            target = next(
                (window for window in targets if window.get("class") == GAMESCOPE_WINDOW_CLASS),
                targets[0],
            )
            subprocess.run(
                [
                    "hyprctl", "-i", candidate, "dispatch", "focuswindow",
                    f"address:{target['address']}",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
            time.sleep(0.1)
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            continue
        status = query_hyprland_active_window(candidate)
        if status is not None and status["portal_focused"] and status.get("address") == target["address"]:
            return status
    return None


def query_hyprland_cursor(instance: str) -> tuple[int, int] | None:
    """Return compositor cursor coordinates, if available."""
    try:
        result = subprocess.run(
            ["hyprctl", "-i", instance, "-j", "cursorpos"], check=True,
            capture_output=True, text=True, timeout=2,
        )
        position = json.loads(result.stdout)
        return int(position["x"]), int(position["y"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return None


def query_hyprland_active_workspace(instance: str) -> dict | None:
    """Return the currently active Hyprland workspace, if available."""
    if niri_is_active():
        return query_niri_workspace()
    try:
        result = subprocess.run(
            ["hyprctl", "-i", instance, "-j", "activeworkspace"], check=True,
            capture_output=True, text=True, timeout=2,
        )
        workspace = json.loads(result.stdout)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        return None
    return {
        "id": workspace.get("id"),
        "name": workspace.get("name"),
        "monitor": workspace.get("monitor"),
    }


def desktop_input_snapshot(window: dict | None, instance: str, game_window: dict | None = None) -> dict:
    """Describe game-window geometry, compositor cursor, and workspace state."""
    if instance == "auto":
        instance = (window or {}).get("hyprland_instance") or next(
            iter(hyprland_instance_candidates("auto")), "auto"
        )
    cursor = None if niri_is_active() else query_hyprland_cursor(instance)
    workspace = query_hyprland_active_workspace(instance)
    game_window = window if (window or {}).get("portal_focused") else game_window
    inside_window = None
    if game_window is not None and cursor is not None and (window or {}).get("portal_focused") is True:
        position = game_window.get("at")
        size = game_window.get("size")
        if (
            isinstance(position, list) and len(position) >= 2
            and isinstance(size, list) and len(size) >= 2
        ):
            left, top = position[:2]
            width, height = size[:2]
            inside_window = (
                left <= cursor[0] < left + width
                and top <= cursor[1] < top + height
            )
    return {
        "window": window,
        "portal_focused": (window or {}).get("portal_focused"),
        "game_window": game_window,
        "game_window_geometry_cached": not bool((window or {}).get("portal_focused")),
        "cursor": {"x": cursor[0], "y": cursor[1]} if cursor is not None else None,
        "cursor_inside_game_window": inside_window,
        "active_workspace": workspace,
        "game_window_workspace": (game_window or {}).get("workspace"),
        "game_window_monitor": (game_window or {}).get("monitor"),
    }


def fullscreen_portal_window(instance: str = "auto") -> dict | None:
    """Focus Portal and put it in compositor fullscreen before capture."""
    status = focus_portal_window(instance)
    if not (status or {}).get("portal_focused"):
        return status
    if (status or {}).get("window_manager") == "niri":
        # FullscreenWindow is a toggle and Niri's Window response has no
        # fullscreen state. Do not toggle blindly; Gamescope owns game mode.
        return query_niri_active_window()
    if status.get("fullscreen"):
        return status
    candidate = status.get("hyprland_instance")
    if not candidate:
        return None
    try:
        subprocess.run(
            ["hyprctl", "-i", candidate, "dispatch", "fullscreen", "0"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
        time.sleep(0.1)
    except (OSError, subprocess.SubprocessError):
        return None
    return query_hyprland_active_window(candidate)


def prepare_portal_visual_state(
    controller: Portal2Controller, instance: str = "auto"
) -> dict | None:
    """Match the clean fullscreen, equipped-viewmodel training input."""
    status = fullscreen_portal_window(instance)
    niri_focus_only = (status or {}).get("window_manager") == "niri"
    if not (status or {}).get("portal_focused") or (
        not niri_focus_only and not status.get("fullscreen")
    ):
        return None
    controller.send_command("r_drawviewmodel 1")
    controller.send_command("use weapon_portalgun")
    time.sleep(0.1)
    return status


def read_portal_binding(controller: Portal2Controller, key: str) -> str:
    """Read a simple Portal binding so session controls can restore it later."""
    if not re.fullmatch(r"[A-Za-z0-9]+", key):
        raise ValueError(f"Invalid Portal key name: {key!r}")
    controller.read_console(print_to_terminal=False)
    controller.send_command(f"bind {key}")
    output = ""
    deadline = time.monotonic() + 2.0
    binding = None
    while time.monotonic() < deadline:
        output += controller.read_console(print_to_terminal=False)
        match = re.search(rf'"{key}"\s*=\s*"([^"\r\n]*)"', output)
        if match:
            binding = match.group(1)
            break
        if f'"{key}" is not bound' in output:
            binding = ""
            break
        time.sleep(0.05)
    if binding is None:
        raise RuntimeError(f"Could not read Portal 2's {key} binding")
    if not re.fullmatch(r"[+\-A-Za-z0-9_ ]*", binding):
        raise RuntimeError(f"{key} has a complex binding; cannot safely restore it")
    return binding


def restore_portal_binding(controller: Portal2Controller, key: str, binding: str) -> None:
    """Restore a previously read binding, including an unbound key."""
    controller.send_command(f'bind {key} "{binding}"' if binding else f"unbind {key}")


def click_to_capture_portal_input(controller: Portal2Controller) -> bool:
    """Capture the XWayland pointer without creating another uinput mouse.

    A left-click is the game's normal pointer-capture path. Temporarily unbind
    its attack action, deliver a core X11 click, then restore that binding.
    """
    if shutil.which("xte") is None:
        raise RuntimeError("xte is required for Portal 2 mouse capture")
    binding = read_portal_binding(controller, "mouse1")

    controller.send_command("unbind mouse1")
    try:
        time.sleep(0.05)
        subprocess.run(
            ["xte", "mouseclick 1"], check=True, capture_output=True,
            text=True, timeout=2,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        restore_portal_binding(controller, "mouse1", binding)


def refresh_gamescope_pointer_grab(status: dict) -> dict | None:
    """Briefly leave and restore the game's workspace to renew its pointer grab.

    Hyprland can report Gamescope focused even when relative mouse capture has
    been lost. A workspace focus transition has restored capture in live tests.
    This runs only during the human-recovery handoff, before recording starts.
    """
    instance = status.get("hyprland_instance")
    workspace = status.get("workspace")
    workspace_id = workspace.get("id") if isinstance(workspace, dict) else None
    address = status.get("address")
    if not instance or not isinstance(workspace_id, int) or workspace_id <= 0 or not address:
        return None
    switched = False
    try:
        subprocess.run(
            ["hyprctl", "-i", instance, "dispatch", "workspace", "emptym"],
            check=True, capture_output=True, text=True, timeout=2,
        )
        switched = True
        time.sleep(0.5)
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        if switched:
            # Restore by ID, not "previous": another monitor may have its own
            # previous-workspace history.
            try:
                subprocess.run(
                    ["hyprctl", "-i", instance, "dispatch", "workspace", str(workspace_id)],
                    check=True, capture_output=True, text=True, timeout=2,
                )
                time.sleep(0.5)
            except (OSError, subprocess.SubprocessError) as error:
                raise RuntimeError(
                    f"Could not restore Portal 2 workspace {workspace_id} after pointer refresh"
                ) from error
    restored = query_hyprland_active_window(instance)
    if not restored or restored.get("address") != address or not restored.get("portal_focused"):
        restored = focus_portal_window(instance)
    restored_workspace = restored.get("workspace") if restored else None
    if (
        restored and restored.get("address") == address
        and restored.get("portal_focused")
        and isinstance(restored_workspace, dict)
        and restored_workspace.get("id") == workspace_id
    ):
        return restored
    return None


def activate_portal_input(
    controller: Portal2Controller, instance: str = "auto", *,
    force_recenter: bool = False,
) -> dict | None:
    """Focus Portal and acquire native XWayland or Gamescope-relative input."""
    status = query_hyprland_active_window(instance)
    already_focused = bool((status or {}).get("portal_focused"))
    if not already_focused:
        status = focus_portal_window(instance)
    if not (status or {}).get("portal_focused"):
        return None
    if status.get("window_manager") == "niri":
        if status.get("class") == GAMESCOPE_WINDOW_CLASS:
            if force_recenter:
                raise RuntimeError(
                    "Automated recovery mouse reacquisition is not supported on Niri yet; "
                    "Niri does not expose cursor coordinates and its Gamescope grab refresh "
                    "has not been validated."
                )
            # Niri can focus Gamescope, but focusing alone does not prove that
            # its nested game has captured relative mouse input.
            controller.send_command("unpause")
            time.sleep(0.1)
            return query_niri_active_window()
        if not click_to_capture_portal_input(controller):
            return None
        controller.send_command("unpause")
        time.sleep(0.1)
        return query_niri_active_window()
    candidate = status.get("hyprland_instance")
    if status.get("class") == GAMESCOPE_WINDOW_CLASS:
        # With --force-grab-cursor Gamescope owns the Wayland relative pointer.
        # An XTEST click targets the host XWayland server, not its nested game,
        # and warping the compositor cursor can disrupt that relative grab.
        if force_recenter:
            print("Refreshing Gamescope mouse capture via a brief workspace switch.")
            status = refresh_gamescope_pointer_grab(status)
            if status is None:
                return None
        controller.send_command("unpause")
        time.sleep(0.1)
        return query_hyprland_active_window(candidate)
    position = status.get("at")
    size = status.get("size")
    if not (
        isinstance(position, list) and len(position) == 2
        and isinstance(size, list) and len(size) == 2
        and candidate
    ):
        return None
    cursor = query_hyprland_cursor(candidate)
    cursor_outside = cursor is not None and not (
        position[0] <= cursor[0] < position[0] + size[0]
        and position[1] <= cursor[1] < position[1] + size[1]
    )
    # A confined but uncaptured pointer can still be pinned inside the window.
    # Recovery handoffs explicitly request a recenter before the capture click.
    if not already_focused or cursor_outside or force_recenter:
        center_x = int(position[0] + size[0] / 2)
        center_y = int(position[1] + size[1] / 2)
        try:
            subprocess.run(
                ["hyprctl", "-i", candidate, "dispatch", "movecursor", str(center_x), str(center_y)],
                check=True,
                capture_output=True,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.SubprocessError):
            return None
    if not click_to_capture_portal_input(controller):
        return None
    controller.send_command("unpause")
    time.sleep(0.1)
    return query_hyprland_active_window(candidate)


def frame_change(previous_sample: np.ndarray | None, frame: np.ndarray) -> tuple[float | None, np.ndarray]:
    """Cheap visual-motion metric over a sparse BGR sample."""
    sample = frame[::16, ::16].astype(np.int16)
    change = None if previous_sample is None else float(np.abs(sample - previous_sample).mean())
    return change, sample


def action_label(action: dict[str, int]) -> str:
    active = [name for name in (
        "move_w", "move_a", "move_s", "move_d", "jump", "use",
        "fire_left", "fire_right",
    ) if action.get(name)]
    return "+".join(active) if active else "idle"


def mouse_delta_label(action: dict[str, int]) -> str:
    """Format sparse action dictionaries without assuming both axes exist."""
    return f"mouse=({action.get('mouse_dx', 0)},{action.get('mouse_dy', 0)})"


def limit_mouse_action(
    action: dict[str, int], max_abs: int | None
) -> dict[str, int]:
    """Return an action whose applied mouse deltas respect an optional cap."""
    limited = dict(action)
    if max_abs is None:
        return limited
    for name in ("mouse_dx", "mouse_dy"):
        value = int(limited.get(name, 0))
        limited[name] = max(-max_abs, min(max_abs, value))
    return limited


def movement_commanded(action: dict[str, int]) -> bool:
    return any(action.get(name) for name in ("move_w", "move_a", "move_s", "move_d"))


def action_is_idle(action: dict[str, int]) -> bool:
    return not any(action.get(name) for name in (
        "move_w", "move_a", "move_s", "move_d", "jump", "use",
        "fire_left", "fire_right", "mouse_dx", "mouse_dy",
    ))


class RuntimeDiagnosticTracker:
    """Emit start/end records for sustained rollout failure signatures."""

    def __init__(
        self,
        *,
        minimum_seconds: float = DIAGNOSTIC_MIN_SECONDS,
        wall_visual_delta: float = WALL_STUCK_VISUAL_DELTA,
        turn_mouse_min_abs: int = TURN_LOOP_MOUSE_MIN_ABS,
    ) -> None:
        self.minimum_seconds = minimum_seconds
        self.wall_visual_delta = wall_visual_delta
        self.turn_mouse_min_abs = turn_mouse_min_abs
        self.counts = {
            "policy_freeze": 0,
            "wall_stuck": 0,
            "turn_loop": 0,
        }
        self._states = {
            name: {"started_at": None, "active": False, "details": {}}
            for name in self.counts
        }
        self._turn_direction = 0

    def reset(self) -> None:
        """Discard pending streaks after an episode, policy, or focus reset."""
        for state in self._states.values():
            state.update(started_at=None, active=False, details={})
        self._turn_direction = 0

    def idle_streak_seconds(self, elapsed_seconds: float) -> float | None:
        """Return the current continuous idle duration, if one is active."""
        started_at = self._states["policy_freeze"]["started_at"]
        if started_at is None:
            return None
        return max(0.0, elapsed_seconds - started_at)

    def _advance(
        self,
        name: str,
        condition: bool,
        elapsed_seconds: float,
        **details,
    ) -> list[dict]:
        state = self._states[name]
        events = []
        if condition:
            if state["started_at"] is None:
                state["started_at"] = elapsed_seconds
                state["details"] = details
            duration = elapsed_seconds - state["started_at"]
            if not state["active"] and duration >= self.minimum_seconds:
                state["active"] = True
                self.counts[name] += 1
                events.append({
                    "event": name,
                    "phase": "start",
                    "started_at_seconds": state["started_at"],
                    "duration_seconds": duration,
                    **state["details"],
                })
        else:
            if state["active"]:
                events.append({
                    "event": name,
                    "phase": "end",
                    "started_at_seconds": state["started_at"],
                    "duration_seconds": elapsed_seconds - state["started_at"],
                    **state["details"],
                })
            state.update(started_at=None, active=False, details={})
        return events

    def update(
        self,
        elapsed_seconds: float,
        action: dict[str, int],
        visual_delta: float | None,
    ) -> list[dict]:
        """Update all signatures from the applied action and current frame delta."""
        events = self._advance(
            "policy_freeze", action_is_idle(action), elapsed_seconds
        )
        moving = movement_commanded(action)
        events.extend(self._advance(
            "wall_stuck",
            moving
            and visual_delta is not None
            and visual_delta <= self.wall_visual_delta,
            elapsed_seconds,
            visual_delta_max=self.wall_visual_delta,
        ))

        mouse_dx = int(action.get("mouse_dx", 0))
        turn_direction = (
            1 if moving and mouse_dx >= self.turn_mouse_min_abs
            else -1 if moving and mouse_dx <= -self.turn_mouse_min_abs
            else 0
        )
        if turn_direction != self._turn_direction:
            events.extend(self._advance(
                "turn_loop", False, elapsed_seconds
            ))
            self._turn_direction = turn_direction
        events.extend(self._advance(
            "turn_loop",
            turn_direction != 0,
            elapsed_seconds,
            direction="right" if turn_direction > 0 else "left",
            mouse_min_abs=self.turn_mouse_min_abs,
        ))
        return events


def apply_predicted_action(
    controller: Portal2Controller,
    action: dict[str, int],
    *,
    dry_run: bool,
    verbose: bool,
) -> bool:
    """Apply an action unless dry-run is active; return whether it was sent."""
    if dry_run:
        if not verbose:
            print(action)
        return False
    return controller.apply_action(action) is True


def connect_controller(port: int, attempts: int = 10, delay: float = 2.0) -> Portal2Controller:
    controller = Portal2Controller(port)
    for attempt in range(1, attempts + 1):
        if controller.connect():
            time.sleep(0.5)
            controller.read_console(print_to_terminal=False)
            return controller
        if attempt < attempts:
            print(f"Retrying console connection ({attempt}/{attempts})...")
            time.sleep(delay)
    raise RuntimeError(f"Could not connect to Portal 2 on netcon port {port}")


def disable_chamber_timeout(
    controller: Portal2Controller, wait_seconds: float = 3.0,
    require_active: bool = False,
) -> None:
    """Fail closed unless the loaded chamber acknowledges timeout suppression."""
    function = "DisableTimeoutForRecovery()" if require_active else "DisableTimeout()"
    # ent_fire is cheat-gated in Portal 2. The server-side script command is
    # available with sv_cheats 0 and can call the logic_script's own scope.
    controller.send_command(
        'script Entities.FindByName(null,"shionn_event_script").GetScriptScope().'
        + function
    )
    deadline = time.monotonic() + wait_seconds
    output = ""
    while time.monotonic() < deadline:
        output = (output + controller.read_console(print_to_terminal=False))[-4096:]
        if "EVT|timeout_disabled|1" in output:
            return
        if "EVT|timeout_disable_failed|1" in output:
            raise RuntimeError("Chamber is already finished or not active for recovery")
        time.sleep(0.05)
    raise RuntimeError(
        "Chamber timeout suppression was not acknowledged; check the installed "
        "shionn_events.nut and Portal 2 console output: " + repr(output[-500:])
    )


def load_recovery_map(controller: Portal2Controller, map_name: str, timeout: float = 30.0) -> None:
    """Wait for this chamber's ready event, not a getpos reply from the old map."""
    controller.read_console(print_to_terminal=False)
    controller.event_buffer.clear()
    controller.send_command(f"map {map_name}")
    output = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        output = (output + controller.read_console(print_to_terminal=False))[-4096:]
        if "EVT|chamber_ready|" in output:
            print(f"Chamber '{map_name}' is ready.")
            return
        time.sleep(0.05)
    raise RuntimeError(f"Chamber '{map_name}' did not become ready within {timeout:g}s")


def read_player_angles(controller: Portal2Controller, timeout: float = 2.0) -> tuple[float, float, float]:
    """Read the current view angle from the game's non-cheat getpos command."""
    controller.read_console(print_to_terminal=False)
    controller.send_command("getpos")
    output = ""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        output += controller.read_console(print_to_terminal=False)
        match = PLAYER_ANGLES_PATTERN.search(output)
        if match:
            return tuple(float(value) for value in match.groups())
        time.sleep(0.05)
    raise RuntimeError("Could not read Portal 2 camera angle with getpos")


def wait_for_stable_player_angles(
    controller: Portal2Controller,
    *,
    timeout: float = 2.0,
    interval: float = 0.1,
    tolerance: float = 0.1,
    stable_samples: int = 2,
) -> tuple[float, float, float]:
    """Require stable Source angles before attributing a response to mouse input."""
    previous = read_player_angles(controller)
    consecutive = 0
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        time.sleep(interval)
        current = read_player_angles(controller)
        delta = tuple(angle_delta(current[index], previous[index]) for index in range(3))
        if max(abs(value) for value in delta) <= tolerance:
            consecutive += 1
            if consecutive >= stable_samples:
                return current
        else:
            consecutive = 0
        previous = current
    raise MouseCaptureError("Portal 2 camera angles did not settle before mouse preflight")


def prepare_recovery_model_start(
    controller: Portal2Controller, map_name: str, instance: str,
    disable_timeout: bool,
) -> dict:
    """Reject a mouse-capture pitch snap before any policy frame is recorded."""
    for attempt in range(2):
        load_recovery_map(controller, map_name)
        if disable_timeout:
            disable_chamber_timeout(controller)
        expected_pitch = read_player_angles(controller)[0]
        status = prepare_portal_visual_state(controller, instance)
        if status is None:
            raise RuntimeError("Could not prepare Portal 2's fullscreen visual state")
        status = activate_portal_input(controller, instance)
        if not (status or {}).get("portal_focused"):
            raise RuntimeError("Could not reacquire Portal 2 input before recovery model attempt")
        actual_pitch = read_player_angles(controller)[0]
        pitch_change = (actual_pitch - expected_pitch + 180.0) % 360.0 - 180.0
        if abs(pitch_change) <= STARTUP_PITCH_TOLERANCE:
            print(f"Camera startup check passed (pitch change {pitch_change:+.1f} degrees).")
            return status
        print(
            f"Camera jumped {pitch_change:+.1f} degrees during focus/input capture; "
            + ("reloading chamber once." if attempt == 0 else "stopping before model input.")
        )
    raise RuntimeError("Portal 2 camera snapped during startup twice; no model actions were sent")


class MouseCaptureError(RuntimeError):
    """A benchmark must not proceed after an unverified mouse check."""


class WeakMouseResponse(MouseCaptureError):
    """Input was submitted while focused but produced insufficient yaw."""


def mouse_capture_preflight(controller, instance, stop_monitor, log):
    """Check two small opposing yaw responses; caller must reload before policy use."""
    controller.release_policy_actions()
    if controller.ui is None:
        if not controller.init_virtual_mouse():
            raise MouseCaptureError("Could not initialize virtual mouse")
        if stop_monitor.wait(0.5):
            raise InterruptedError("Emergency stop during mouse preflight")
    settled_angles = wait_for_stable_player_angles(controller)
    log.write("mouse_preflight", phase="stable_baseline", angles=settled_angles)
    responses = []
    for direction, dx in (("left", -40), ("right", 40)):
        before = read_player_angles(controller)
        for _ in range(3):
            if stop_monitor.stop_requested:
                raise InterruptedError("Emergency stop during mouse preflight")
            focus = query_hyprland_active_window(instance)
            if (focus or {}).get("portal_focused") is not True:
                raise MouseCaptureError("Game focus is lost or unknown during mouse preflight")
            injected_at = time.monotonic()
            sent = controller.move_mouse(dx, 0, steps=1, delay=0)
            log.write("mouse_preflight", phase="pulse", direction=direction,
                      mouse_dx=dx, sent=sent, injected_monotonic=injected_at, window=focus)
            if sent is not True:
                raise MouseCaptureError("Mouse preflight injection failed")
            if stop_monitor.wait(0.05):
                raise InterruptedError("Emergency stop during mouse preflight")
        if stop_monitor.wait(0.15):
            raise InterruptedError("Emergency stop during mouse preflight")
        after = read_player_angles(controller)
        focus = query_hyprland_active_window(instance)
        yaw = angle_delta(after[1], before[1])
        pitch = angle_delta(after[0], before[0])
        passed = ((focus or {}).get("portal_focused") is True
                  and 0.25 <= abs(yaw) <= 20 and abs(pitch) <= 2)
        log.write("mouse_preflight", phase="response", direction=direction,
                  before_angles=before, after_angles=after, yaw_delta=yaw,
                  pitch_delta=pitch, passed=passed, window=focus)
        if not passed:
            if (focus or {}).get("portal_focused") is True and abs(yaw) < 0.25 and abs(pitch) <= 2:
                raise WeakMouseResponse(f"Weak {direction} camera response ({yaw:+.2f}°)")
            raise MouseCaptureError(f"Weak, excessive, or unfocused {direction} camera response ({yaw:+.2f}°)")
        responses.append(yaw)
    if responses[0] * responses[1] >= 0:
        raise MouseCaptureError("Camera did not turn in opposing directions")
    log.write("mouse_preflight", phase="verified", yaw_deltas=responses)


def main(
    argv: list[str] | None = None,
    *,
    virtual_mouse=None,
    registered_start_pickup_authorized=False,
) -> None:
    args = parse_args(argv)
    print("Preparing inference libraries...", flush=True)
    startup_started = time.monotonic()
    # Project inference module is loaded here, after CLI parsing, for runner startup.
    if args.expert_replay is None:
        from models.imitation.inference import PolicyInference

    from policy_decision_rate import DecisionRatePolicy, decision_interval
    model_interval = decision_interval(args.fps, args.model_fps)
    if (args.replay_decoder_manifest is None)!=(args.replay_decoder_id is None):raise ValueError('Replay decoder manifest/id must be supplied together')
    if args.expert_replay is None and (args.replay_decoder_manifest is not None or (args.replay_input_guard and args.verify_start_source is None)):raise ValueError('Replay options require --expert-replay')
    if (args.experimental_mouse_decoder_manifest is None)!=(args.experimental_mouse_decoder_id is None):raise ValueError('Experimental policy decoder manifest/id required together')
    if args.experimental_mouse_decoder_manifest is not None and (args.expert_replay is not None or args.mouse_decode!='argmax' or args.fps!=24 or model_interval!=1 or args.mouse_max_abs is not None):raise ValueError('Experimental policy decoder requires unchanged 24Hz argmax stream without mouse cap')
    if args.expert_replay is None and args.replay_encoding!='raw':raise ValueError('--replay-encoding requires --expert-replay')
    if args.replay_clear_inputs and args.expert_replay is None:
        raise ValueError('--replay-clear-inputs requires --expert-replay')
    if args.replay_terminal_hold_ticks and (args.expert_replay is None or not args.replay_input_guard):
        raise ValueError('Terminal-hold diagnostic requires guarded expert replay')
    if args.fps <= 0:
        raise ValueError("--fps must be greater than zero")
    if args.max_seconds < 0:
        raise ValueError("--max-seconds must be zero or greater")
    if args.disable_chamber_timeout and not args.map_name:
        raise ValueError("--disable-chamber-timeout requires --map")
    if args.recovery_handoff and (not args.map_name or not args.keep_focused):
        raise ValueError("--recovery-handoff requires --map and --keep-focused")
    if args.recovery_handoff and niri_is_active():
        raise RuntimeError(
            "Automated recovery handoff is currently Hyprland-only. Niri focus works, "
            "but cursor containment and Gamescope mouse-grab reacquisition need laptop validation."
        )
    if args.status_every <= 0:
        raise ValueError("--status-every must be greater than zero")
    if not 1 <= args.telemetry_hz <= 20:
        raise ValueError("--telemetry-hz must be between 1 and 20")
    if args.hyprland_focus_guard and (not args.keep_focused or niri_is_active() or args.recovery_handoff):
        raise ValueError("--hyprland-focus-guard requires --keep-focused on Hyprland without recovery handoff")
    if args.hyprland_confine_pointer and not args.mouse_preflight:
        raise ValueError("--hyprland-confine-pointer requires --mouse-preflight to verify yaw and reload the map")
    if args.mouse_preflight and (
        not args.map_name or not args.keep_focused or args.dry_run or args.recovery_handoff
    ):
        raise ValueError("--mouse-preflight requires --map and --keep-focused, without --dry-run or --recovery-handoff")
    if args.mouse_max_abs is not None and args.mouse_max_abs <= 0:
        raise ValueError("--mouse-max-abs must be greater than zero")
    if not 0 < args.mouse_move_threshold < 1:
        raise ValueError("--mouse-move-threshold must be between 0 and 1")
    if args.mouse_decode != "hierarchical" and args.mouse_move_threshold != 0.5:
        raise ValueError("--mouse-move-threshold only applies with --mouse-decode hierarchical")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    start_reference=None
    if args.verify_start_source is not None:
        from expert_action_replay import load_source
        if (args.expert_replay is not None or args.fps!=24 or model_interval!=1 or not args.no_launch
            or not args.keep_focused or not args.mouse_preflight or not args.hyprland_focus_guard
            or not args.hyprland_confine_pointer or not args.replay_input_guard or args.post_preflight_settle!=3.):
            raise ValueError('Neural start reference requires the fixed guarded 24Hz comparison profile')
        start_reference=load_source(args.verify_start_source)
        reference=start_reference['metadata'];capture=reference['oracle']['capture']
        if (args.checkpoint.resolve()!=Path(reference['oracle']['checkpoint']).resolve() or args.map_name!=reference['map']
            or args.port!=reference['oracle']['port'] or args.width!=capture['width'] or args.height!=capture['height'] or args.output!=capture['output']):
            raise ValueError('Neural start reference checkpoint/map/capture mismatch')

    if args.cube_early_floor_tracking and not args.cube_spawn_floor_search:
        raise ValueError("Early floor tracking requires floor-limited spawn search")
    if args.cube_spawn_floor_search and (
        not args.cube_sustained or args.cube_staged_contact or args.cube_door_start
    ):
        raise ValueError("Floor-limited search requires sustained approach from spawn")
    if args.cube_direct_placement and (not args.cube_place or args.cube_staged_contact):
        raise ValueError("Direct placement requires unstaged cube placement")
    if args.cube_reject_edge_contact and (not args.cube_place or args.cube_staged_contact):
        raise ValueError("Edge-contact rejection requires unstaged cube placement")
    if args.cube_coordinated_carry_start and (
        not args.cube_place or args.cube_carry_centered or args.cube_staged_contact
    ):
        raise ValueError("Coordinated carry requires unstaged placement with the baseline offset")
    if args.cube_early_carry_correction and (
        not args.cube_place or args.cube_staged_contact or args.cube_carry_centered
    ):
        raise ValueError("Early carry correction requires unstaged placement with the baseline offset")
    if args.cube_carry_centered and (not args.cube_place or args.cube_staged_contact):
        raise ValueError("Centered carry requires unstaged cube placement")
    if args.cube_staged_contact and (
        args.cube_approach is None or not args.cube_place or args.cube_verify_exit is not None
        or args.recovery_handoff or args.cube_door_start or not 0 < args.max_seconds <= 8
    ):
        raise ValueError("Staged contact requires cube placement, no exit phase and at most eight seconds")
    if args.cube_traverse_exit and args.cube_verify_exit is None:
        raise ValueError("--cube-traverse-exit requires --cube-verify-exit")
    if args.cube_verify_exit is not None and not args.cube_place:
        raise ValueError("--cube-verify-exit requires --cube-place")
    if args.cube_place and not args.cube_carry:
        raise ValueError("--cube-place requires --cube-carry")
    if args.cube_carry and not args.cube_autonomous_pickup:
        raise ValueError("--cube-carry requires --cube-autonomous-pickup")
    if args.cube_visual_memory and not args.cube_carry:
        raise ValueError("--cube-visual-memory requires --cube-carry")
    if args.cube_button_loss_probe and (
        not args.cube_carry or not args.cube_autonomous_pickup
        or args.cube_place or args.cube_staged_contact
    ):
        raise ValueError(
            "--cube-button-loss-probe requires autonomous pickup and carry, "
            "with placement and staged contact disabled"
        )
    if args.cube_target_loss_probe and (
        not args.cube_carry or not args.cube_autonomous_pickup
        or args.cube_place or args.cube_staged_contact
        or args.cube_button_loss_probe
    ):
        raise ValueError(
            "--cube-target-loss-probe requires autonomous carry with placement "
            "disabled and cannot be combined with the button-loss probe"
        )
    validate_cube_pickup_start_scope(args, registered_start_pickup_authorized)
    validate_cube_minimum_pickup_area(
        args.cube_minimum_pickup_area, args.cube_autonomous_pickup
    )
    validate_cube_pickup_local_aim(
        args.cube_pickup_local_aim, args.cube_autonomous_pickup, args.cube_pickup_aim
    )
    validate_cube_pickup_vertical_deadband(
        args.cube_pickup_vertical_deadband, args.cube_pickup_aim
    )
    if args.cube_close_in and not args.cube_pickup_aim:
        raise ValueError("--cube-close-in requires --cube-pickup-aim")
    if args.cube_pickup_aim and not args.cube_sustained:
        raise ValueError("--cube-pickup-aim requires --cube-sustained")
    if (args.cube_door_start or args.cube_guarded_pulse or args.cube_sustained) and args.cube_approach is None:
        raise ValueError("Cube start and guarded pulse flags require --cube-approach")
    if args.cube_guarded_pulse and args.cube_sustained:
        raise ValueError("Select one cube approach mode")
    button_loss_probe = None
    cube_target_loss_probe = None
    if args.cube_approach is not None:
        cube_time_limit = 45 if args.cube_carry else (25 if args.cube_sustained else 15)
        if (args.map_name != "shionn_cube_button_v1" or not args.no_launch
                or not args.virtual_policy_input or not args.mouse_preflight or not args.keep_focused
                or not args.hyprland_focus_guard or args.log_file is None
                or not args.record_video or not 0 < args.max_seconds <= cube_time_limit
                or args.expert_replay is not None or args.experimental_mouse_decoder_manifest is not None
                or args.fps != 24 or model_interval != 1 or args.continue_after_event):
            raise ValueError("Cube approach requires the pilot chamber, uinput, preflight, focus guard, logs, video and a bounded duration")
        from models.imitation.cube_approach import CubeApproach, SustainedCubeApproach
        approach_class = SustainedCubeApproach if args.cube_sustained else CubeApproach
        if args.cube_autonomous_pickup:
            from models.imitation.cube_pickup import CubePickup
            approach_class = CubePickup
        if args.cube_carry:
            if args.cube_visual_memory:
                from models.imitation.memory_aware_carry import MemoryAwareCubeCarry
                approach_class = MemoryAwareCubeCarry
            else:
                from models.imitation.cube_carry import CubeCarry
                approach_class = CubeCarry
        policy = approach_class(args.cube_approach, guarded_pulse=args.cube_guarded_pulse)
        if args.cube_button_loss_probe:
            from models.imitation.button_loss_probe import ButtonTargetLossProbe

            button_loss_probe = ButtonTargetLossProbe()
            # Match the visual cue threshold across baseline and memory runs;
            # otherwise the probe would compare both memory and perception gates.
            policy.minimum_button_confidence = button_loss_probe.minimum_confidence
        if args.cube_target_loss_probe:
            from models.imitation.cube_loss_probe import CubeTargetLossProbe

            cube_target_loss_probe = CubeTargetLossProbe()
        if args.cube_autonomous_pickup:
            policy.minimum_pickup_area = args.cube_minimum_pickup_area
            policy.pickup_local_aim_enabled = args.cube_pickup_local_aim
        if args.cube_pickup_aim:
            policy.pickup_aim_vertical_deadband = args.cube_pickup_vertical_deadband
        if args.cube_carry:
            policy.place_cube = args.cube_place
            policy.direct_placement = args.cube_direct_placement
            policy.reject_edge_contact = args.cube_reject_edge_contact or (
                args.cube_place and not args.cube_staged_contact
            )
            policy.coordinated_carry_start = args.cube_coordinated_carry_start
            policy.early_carry_correction = args.cube_early_carry_correction
            if args.cube_carry_centered:
                policy.carry_side_offset = 0.08
        if args.cube_verify_exit is not None:
            from models.imitation.puzzle_landmarks import ExitAperture

            with np.load(args.cube_verify_exit, allow_pickle=False) as crops:
                policy.exit_detector = ExitAperture(
                    [crops[name] for name in crops.files if name.startswith("open_")],
                    [crops[name] for name in crops.files if name.startswith("closed_")],
                )
            policy.traverse_exit = args.cube_traverse_exit
        if args.cube_sustained:
            policy.spawn_floor_search = args.cube_spawn_floor_search
            policy.early_floor_tracking = args.cube_early_floor_tracking
            policy.pickup_aim = args.cube_pickup_aim
            policy.close_in = args.cube_close_in
    elif args.expert_replay is not None:
        from expert_action_replay import ExpertReplay
        if (args.fps!=24 or model_interval!=1 or not args.no_launch or not args.keep_focused
                or not args.mouse_preflight or not args.hyprland_focus_guard or not args.hyprland_confine_pointer
                or args.mouse_max_abs is not None or args.jump_threshold is not None or args.move_w_threshold is not None
                or args.mouse_decode != "argmax" or args.mouse_move_threshold != 0.5
                or args.continue_after_event or args.recovery_handoff or args.dry_run or args.post_preflight_settle!=3.
                or not args.disable_chamber_timeout or not 0<args.max_seconds<=65 or not 0<=args.countdown<=5):
            raise ValueError('Oracle replay requires24Hz,3s settle, all focus/preflight safeguards, no launch or action overrides')
        policy=ExpertReplay(args.expert_replay,args.replay_encoding, args.replay_decoder_manifest,args.replay_decoder_id,
                           terminal_hold_ticks=args.replay_terminal_hold_ticks)
        source=policy.source['metadata'];capture=source['oracle']['capture']
        if args.port!=source['oracle']['port'] or args.map_name!=source['map'] or args.checkpoint.resolve()!=Path(source['oracle']['checkpoint']).resolve():raise ValueError('Oracle map/bin reference mismatch')
        if args.width!=capture['width'] or args.height!=capture['height'] or args.output!=capture['output']:raise ValueError('Oracle capture geometry/output mismatch')
        print('Recorded expert replay loaded; neural policy is bypassed.',flush=True)
    else:
        print("Loading policy checkpoint and initializing inference; console connection follows...", flush=True)
        policy = PolicyInference(
            args.checkpoint, device=args.device, jump_threshold=args.jump_threshold,
            move_w_threshold=args.move_w_threshold, mouse_decode=args.mouse_decode,
            mouse_move_threshold=args.mouse_move_threshold,
        )

    if args.experimental_mouse_decoder_manifest is not None:
        from experimental_mouse_decoder import ExperimentalPolicyDecoder
        policy=ExperimentalPolicyDecoder(policy,args.checkpoint,args.experimental_mouse_decoder_manifest,args.experimental_mouse_decoder_id)

    if model_interval > 1:
        policy = DecisionRatePolicy(policy, model_interval)

    print(f"Policy ready after {time.monotonic() - startup_started:.1f}s; checking game and connecting to console...", flush=True)
    if not is_game_running():
        if args.no_launch:
            raise RuntimeError("Portal 2 is not running")
        if not launch_game(args.port):
            raise RuntimeError("Portal 2 did not start")

    controller = connect_controller(args.port)
    if virtual_mouse is not None:
        # The sequence owns this device. Keep it registered across attempts.
        controller.ui = virtual_mouse
    # Per-frame mouse prints obscure the runner's status output. Every predicted
    # movement is still available in the optional JSONL diagnostics.
    controller.trace_mouse_moves = False
    camera = WaylandCamera(
        width=args.width,
        height=args.height,
        fps=max(1, round(args.fps)),
        output_name=args.output or get_default_output(),
    )
    console_event_stream = EpisodeEventStream()
    escape_monitor = EscapeKeyMonitor(
        evdev.ecodes.KEY_P if args.recovery_handoff or args.cube_staged_contact else None,
        evdev.ecodes.KEY_R if args.recovery_handoff else None,
        evdev.ecodes.KEY_K if args.recovery_handoff else None,
        watch_after_handoff=args.cube_staged_contact,
    )
    video_writer = None
    video_path = None
    attempt_log = None
    desktop_telemetry = None
    camera_telemetry = None
    replay_ownership = None
    replay_ready_monotonic = None
    preflight_status = "not_requested"
    injection_failures = 0
    log_path = None
    tick_count = 0
    focus_loss_count = 0
    visual_change_total = 0.0
    visual_change_samples = 0
    previous_frame_sample = None
    previous_capture_id = None
    input_ready = None
    visual_state = None
    saved_restart_binding = None
    stop_reason = "time_limit"
    diagnostic_tracker = RuntimeDiagnosticTracker()
    focus_guard = HyprlandFocusGuard(confine_pointer=args.hyprland_confine_pointer) if args.hyprland_focus_guard else None
    signal_handlers = GameplaySignalHandlers()
    interruption_signal = None
    gameplay_started = not args.map_name and not args.dry_run
    cleanup_results: dict[str, object] = {}

    try:
        signal_handlers.install()
        if args.virtual_policy_input:
            if args.expert_replay is not None:
                raise ValueError("--virtual-policy-input is for neural policy attempts")
            controller.init_virtual_policy_input()
        if args.recovery_handoff:
            saved_restart_binding = read_portal_binding(controller, "r")
            controller.send_command("unbind r")
        escape_monitor.start()
        if args.replay_input_guard:
            from replay_input_guard import ReplayInputGuard
            replay_ownership=ReplayInputGuard()
            replay_ownership.start()
        if args.recovery_handoff:
            gameplay_started = True
            visual_state = prepare_recovery_model_start(
                controller, args.map_name, args.hyprland_instance,
                args.disable_chamber_timeout,
            )
            input_ready = True
        elif args.map_name:
            gameplay_started = True
            controller.load_map(args.map_name, wait_for_load=True)
            if args.disable_chamber_timeout:
                disable_chamber_timeout(controller)
        if args.keep_focused and not args.recovery_handoff:
            visual_state = prepare_portal_visual_state(
                controller, args.hyprland_instance
            )
            if visual_state is None:
                raise RuntimeError(
                    "Could not prepare Portal 2's fullscreen visual state"
                )
        if focus_guard is not None:
            try:
                focus_guard.activate(visual_state)
            except Exception as error:
                raise FocusGuardViolation(f"Could not enable focus/confinement guard: {error}") from error
        camera.start()
        print(f"Policy device: {policy.device}")
        print(f"Capture output: {camera.output_name or 'wf-recorder default'}")
        controls = (
            "P hands off, R restarts this chamber, K stops the session; Esc/Ctrl+C is emergency stop."
            if args.recovery_handoff else "Esc/Ctrl+C stops the policy."
        )
        if args.mouse_preflight:
            print(f"Preparing mouse capture in {args.countdown:g} seconds; policy starts after preflight and settling. {controls}")
        else:
            print(f"Starting in {args.countdown:g} seconds. {controls}")
        if escape_monitor.wait(max(0.0, args.countdown)):
            print("\nEscape pressed. Cancelling policy run.")
            return

        frame_wait_deadline = time.monotonic() + 10.0
        while camera.get_latest_frame() is None:
            if escape_monitor.stop_requested:
                print("\nEscape pressed. Cancelling policy run.")
                return
            if time.monotonic() >= frame_wait_deadline:
                detail = camera.error_summary()
                message = "No frames received from wf-recorder; check the output name and Wayland permissions"
                if detail:
                    message += f"\nwf-recorder output:\n{detail}"
                raise RuntimeError(message)
            time.sleep(0.05)

        attempt_time = datetime.now()
        if args.record_video:
            video_path = make_attempt_recording_path(args.recording_dir, attempt_time)

        if args.log_file:
            log_path = args.log_file
        elif args.record_video:
            log_path = video_path.with_suffix(".jsonl")
        elif args.log_actions or args.mouse_preflight or args.hyprland_focus_guard:
            log_path = make_attempt_recording_path(
                args.recording_dir, attempt_time
            ).with_suffix(".jsonl")
        if log_path is not None:
            attempt_log = AttemptLog(log_path)
            checkpoint_path = (
                args.cube_approach if args.cube_approach is not None
                else None if args.expert_replay is not None else args.checkpoint
            )
            checkpoint_sha256 = (
                sha256_file(Path(checkpoint_path))
                if checkpoint_path is not None and Path(checkpoint_path).is_file()
                else None
            )
            attempt_log.write(
                "metadata",
                checkpoint=str(checkpoint_path) if checkpoint_path is not None else None,
                checkpoint_sha256=checkpoint_sha256,
                **({"policy_kind": "cube_approach", "guarded_pulse": args.cube_guarded_pulse,
                    "sustained": args.cube_sustained, "pickup_aim": args.cube_pickup_aim,
                    "close_in": args.cube_close_in, "autonomous_pickup": args.cube_autonomous_pickup,
                    "registered_start_pickup": registered_start_pickup_authorized,
                    "minimum_pickup_area": policy.minimum_pickup_area if args.cube_autonomous_pickup else None,
                    "pickup_local_aim": args.cube_pickup_local_aim,
                    "pickup_aim_vertical_deadband": policy.pickup_aim_vertical_deadband if args.cube_pickup_aim else None,
                    "carry": args.cube_carry,
                    "cube_visual_memory": args.cube_visual_memory,
                    "cube_button_loss_probe": args.cube_button_loss_probe,
                    "cube_target_loss_probe": args.cube_target_loss_probe,
                    "controller_class": type(policy).__name__,
                    "policy_source_sha256": cube_policy_source_fingerprints(
                        visual_memory=args.cube_visual_memory,
                        button_loss_probe=args.cube_button_loss_probe,
                        cube_target_loss_probe=args.cube_target_loss_probe,
                    ),
                    "button_loss_probe_config": (
                        button_loss_probe.configuration()
                        if button_loss_probe is not None else None
                    ),
                    "cube_target_loss_probe_config": (
                        cube_target_loss_probe.configuration()
                        if cube_target_loss_probe is not None else None
                    ),
                    "button_confidence_floor": (
                        policy.minimum_button_confidence
                        if args.cube_button_loss_probe else None
                    ),
                    "place": args.cube_place,
                    "staged_contact": args.cube_staged_contact,
                    "coordinated_carry_start": args.cube_coordinated_carry_start,
                    "early_carry_correction": policy.early_carry_correction,
                    "reject_edge_contact": policy.reject_edge_contact,
                    "direct_placement": args.cube_direct_placement,
                    "spawn_floor_search": args.cube_spawn_floor_search,
                    "early_floor_tracking": args.cube_early_floor_tracking,
                    "carry_side_offset": policy.carry_side_offset if args.cube_carry else None,
                    "exit_crops": str(args.cube_verify_exit) if args.cube_verify_exit else None,
                    "traverse_exit": args.cube_traverse_exit}
                   if args.cube_approach is not None else {}),
                **({'experimental_mouse_decoder':policy.identity} if args.experimental_mouse_decoder_manifest is not None else {}),
                **({'start_reference_manifest_sha256':start_reference['manifest_sha256'],'physical_input_guard_requested':args.replay_input_guard} if start_reference is not None else {}),
                **({'policy_kind':'expert_replay','expert_replay':policy.describe(),'expert_targets':False,'replay_input_guard_requested':args.replay_input_guard} if args.expert_replay is not None else {}),
                runner_pid=os.getpid(),
                shared_virtual_mouse=virtual_mouse is not None,
                policy_input_transport="uinput" if args.virtual_policy_input else "netconsole_keys",
                device=str(policy.device),
                map=args.map_name,
                capture={
                    "output": camera.output_name,
                    "width": args.width,
                    "height": args.height,
                    "fps": args.fps,
                    "model_fps": args.model_fps if args.model_fps is not None else args.fps,
                    "decision_interval_ticks": model_interval,
                    "mouse_repeat_semantics": "per_control_tick_delta",
                    "frame_timestamp": "complete_raw_frame_received_in_python",
                    "frame_timing_version": 1,
                },
                video=str(video_path) if video_path else None,
                dry_run=args.dry_run,
                keep_focused=args.keep_focused,
                visual_state=visual_state,
                jump_threshold=args.jump_threshold,
                move_w_threshold=args.move_w_threshold,
                mouse_decode=args.mouse_decode,
                mouse_move_threshold=(
                    args.mouse_move_threshold if args.mouse_decode == "hierarchical" else None
                ),
                mouse_max_abs=args.mouse_max_abs,
                telemetry_hz=args.telemetry_hz,
                mouse_preflight=args.mouse_preflight,
                startup_timing={"version": 2, "initial_countdown_seconds": args.countdown,
                    "post_preflight_settle_seconds": (args.post_preflight_settle
                        if args.post_preflight_settle is not None else max(0.25, args.countdown))
                        if args.mouse_preflight else None},
                focus_guard=focus_guard.describe() if focus_guard else None,
                chamber_timeout_disabled=args.disable_chamber_timeout,
                mouse_bins=policy.mouse_bins.config if policy.mouse_bins is not None else None,
                runtime_diagnostics={
                    "minimum_seconds": diagnostic_tracker.minimum_seconds,
                    "wall_stuck_visual_delta_max": diagnostic_tracker.wall_visual_delta,
                    "turn_loop_mouse_min_abs": diagnostic_tracker.turn_mouse_min_abs,
                },
            )
            print(f"\n=== ATTEMPT LOG ===\n{log_path}\n", flush=True)

        focus_status = query_hyprland_active_window(args.hyprland_instance)
        if args.recovery_handoff:
            # A previous human takeover or workspace refresh may have left
            # another window active. Re-focus the game before rejecting the
            # next model attempt; this does not inject any mouse input.
            if not (focus_status or {}).get("portal_focused"):
                focus_status = focus_portal_window(args.hyprland_instance)
        elif args.keep_focused and not args.dry_run:
            focus_status = activate_portal_input(controller, args.hyprland_instance)
            input_ready = bool((focus_status or {}).get("portal_focused"))
        elif args.keep_focused and not (focus_status or {}).get("portal_focused"):
            focus_status = focus_portal_window(args.hyprland_instance)
        if args.keep_focused and not (focus_status or {}).get("portal_focused"):
            raise RuntimeError(
                "Could not focus Portal 2 through the active compositor; refusing to inject input"
            )
        if args.mouse_preflight:
            preflight_status = "failed"
            if args.cube_staged_contact:
                print("Mouse preflight: leave controls untouched until STAGING READY.", flush=True)
            else:
                print("Mouse preflight: leave keyboard and mouse untouched until 'Policy control started'.", flush=True)
            try:
                # Hyprland may report a focused Gamescope window after the
                # nested game's relative-pointer grab has been lost. Refresh
                # that grab before measuring mouse response; the preflight
                # still has to observe a bounded, opposing yaw response.
                if (
                    focus_status.get("class") == GAMESCOPE_WINDOW_CLASS
                    and focus_status.get("window_manager") == "hyprland"
                ):
                    refreshed_focus = activate_portal_input(
                        controller, args.hyprland_instance, force_recenter=True,
                    )
                    if not (refreshed_focus or {}).get("portal_focused"):
                        raise MouseCaptureError(
                            "Could not refresh Gamescope relative mouse capture before preflight"
                        )
                    focus_status = refreshed_focus
                    input_ready = True
                mouse_capture_preflight(controller, args.hyprland_instance, escape_monitor, attempt_log)
            except WeakMouseResponse:
                if (
                    args.cube_approach is None
                    or focus_status.get("class") != GAMESCOPE_WINDOW_CLASS
                    or focus_status.get("window_manager") != "hyprland"
                ):
                    raise
                attempt_log.write("mouse_preflight", phase="retry", reason="weak_yaw_response")
                focus_status = activate_portal_input(
                    controller, args.hyprland_instance, force_recenter=True,
                )
                if not (focus_status or {}).get("portal_focused"):
                    raise MouseCaptureError("Could not refresh Gamescope capture")
                mouse_capture_preflight(controller, args.hyprland_instance, escape_monitor, attempt_log)
            # The check changes view angles: reload the chamber, never save the
            # pulses as model frames or use their state as a benchmark start.
            if args.expert_replay is not None and args.replay_clear_inputs:
                release_started = time.monotonic()
                released = controller.clear_replay_inputs()
                attempt_log.write('replay_reset', phase='input_release',
                                  started_monotonic=release_started,
                                  finished_monotonic=time.monotonic(), submitted=released,
                                  details=controller.last_replay_release)
                if not released:
                    from expert_action_replay import ReplayResetError
                    raise ReplayResetError('Replay input release submission failed')
            if args.expert_replay is not None:
                attempt_log.write('replay_reset', phase='map_command', map=args.map_name)
            load_recovery_map(controller, args.map_name)
            if args.expert_replay is not None:
                replay_ready_monotonic = time.monotonic()
                attempt_log.write('replay_reset', phase='chamber_ready', map=args.map_name)
            if args.disable_chamber_timeout:
                disable_chamber_timeout(controller)
            visual_state = prepare_portal_visual_state(controller, args.hyprland_instance)
            if visual_state is None:
                raise MouseCaptureError("Could not restore visual state after preflight")
            focus_status = activate_portal_input(controller, args.hyprland_instance)
            if (focus_status or {}).get("portal_focused") is not True:
                raise MouseCaptureError("Could not restore focus after preflight")
            settle = args.post_preflight_settle if args.post_preflight_settle is not None else max(0.25, args.countdown)
            print(f"Chamber reloaded; settling for {settle:g} seconds before policy control.", flush=True)
            if not wait_post_preflight(escape_monitor, settle, attempt_log):
                stop_reason = "escape_key"
                preflight_status = "cancelled"
                attempt_log.write("stop", reason=stop_reason, phase="post_preflight_settle")
                return
            focus_status = query_hyprland_active_window(args.hyprland_instance)
            if (focus_status or {}).get("portal_focused") is not True:
                raise MouseCaptureError("Focus lost during post-preflight settling")
            policy.reset()
            preflight_status = "passed"
            attempt_log.write("mouse_preflight", phase="complete", status="passed", map_reloaded=True)
            print("Mouse preflight passed; chamber reloaded.", flush=True)
        if focus_guard is not None:
            guard_snapshot = desktop_input_snapshot(focus_status, args.hyprland_instance) if args.hyprland_confine_pointer else {
                "window": focus_status, "portal_focused": (focus_status or {}).get("portal_focused"),
            }
            focus_guard.check(guard_snapshot)
            attempt_log.write("focus_guard", event="enabled", **focus_guard.describe())
        if args.cube_staged_contact:
            escape_monitor.clear_handoff()
            print("\n=== STAGING READY ===\nHold the cube against the button until it is steadily yellow. "
                  "Release movement keys, keep the cube held, then press P. Esc cancels.", flush=True)
            deadline = time.monotonic() + 60
            while not escape_monitor.handoff_requested:
                if escape_monitor.wait(0.05) or time.monotonic() >= deadline:
                    stop_reason = "staged_setup_cancelled"
                    return
            focus_status = query_hyprland_active_window(args.hyprland_instance)
            guard_snapshot = desktop_input_snapshot(focus_status, args.hyprland_instance)
            focus_guard.check(guard_snapshot)
            attempt_log.write("staged_contact_handoff", setup="human", diagnostic_only=True)
        if args.cube_door_start:
            from registered_starts import load_start, restore_start
            registered = load_start(
                Path("configs/cube_approach_starts_v1.json"), "cube_closed_door_v2", args.map_name
            )
            attempt_log.write("approach_start", **restore_start(controller, registered))
        if video_path is not None:
            video_writer = FFmpegVideoWriter(
                str(video_path), args.width, args.height, max(1, round(args.fps))
            )
            print(f"Recording model attempt to: {video_path}")
        if attempt_log is not None:
            attempt_log.write(
                "focus", event="initial", window=focus_status,
                input_activated=input_ready,
            )
            attempt_log.write(
                "desktop_state", phase="initial",
                **desktop_input_snapshot(focus_status, args.hyprland_instance),
            )

        # Sampling runs outside inference so GPU stalls do not hide focus loss.
        # Keep the last identified game geometry; never test containment against
        # an unrelated newly focused terminal or desktop window.
        game_window = focus_status if (focus_status or {}).get("portal_focused") else None

        def sample_desktop():
            nonlocal game_window
            active = query_hyprland_active_window(args.hyprland_instance)
            if (active or {}).get("portal_focused"):
                game_window = active
            return desktop_input_snapshot(active, args.hyprland_instance, game_window)

        if args.cube_approach is not None:
            # Warm CPU inference and the encoder before freshness gates begin.
            warm = camera.get_next_frame_sample(None, timeout=0.1)
            if warm.frame is None:
                raise RuntimeError("No captured frame available to warm up cube approach")
            warm_started = time.monotonic()
            policy.predict_with_diagnostics(warm.frame)
            policy.reset()
            if args.cube_staged_contact:
                policy.carrying = policy.near_button = policy.contact_only = True
            video_writer.write(warm.frame)
            attempt_log.write("approach_warmup", elapsed_seconds=time.monotonic() - warm_started,
                              video_preroll_frames=1, frame_id=warm.frame_id)
        if attempt_log is not None:
            desktop_telemetry = DesktopTelemetry(sample_desktop, attempt_log, args.telemetry_hz)
            desktop_telemetry.collect()
            desktop_telemetry.start()
            camera_telemetry = CameraTelemetry(controller, attempt_log, args.telemetry_hz)

        if args.expert_replay is not None:
            pose_check=policy.begin(controller)
            if attempt_log is not None:attempt_log.write('expert_replay_start_verified',**pose_check)
        elif start_reference is not None:
            from expert_action_replay import verify_reference_start
            pose_check=verify_reference_start(controller,start_reference)
            attempt_log.write('neural_start_reference_verified',**pose_check)
        if replay_ownership is not None:
            replay_ownership.arm()
            attempt_log.write('replay_input_ownership',status='armed_physical_controls_released',devices=replay_ownership.describe())
        started = time.monotonic()
        if args.expert_replay is not None:
            attempt_log.write('replay_scheduler', phase='initialized',
                              started_monotonic=started, source_index=policy.index,
                              first_tick=policy.first_tick, last_tick=policy.last_tick)
        next_tick = started
        next_status = started
        next_focus_check = started
        tick_duration = 1.0 / args.fps
        print("Policy control started. " + controls, flush=True)
        while not args.max_seconds or time.monotonic() - started < args.max_seconds:
            if args.expert_replay is not None and policy.exhausted:
                stop_reason='expert_replay_exhausted'
                if attempt_log is not None:attempt_log.write('stop',reason=stop_reason)
                break
            if escape_monitor.session_stop_requested:
                print("\nK pressed. Stopping recovery session.")
                stop_reason = "session_stop"
                if attempt_log is not None:
                    attempt_log.write("stop", reason=stop_reason)
                break
            if escape_monitor.restart_requested:
                print("\nR pressed. Restarting this chamber from the beginning.")
                stop_reason = "restart_requested"
                if attempt_log is not None:
                    attempt_log.write("stop", reason=stop_reason)
                break
            if escape_monitor.stop_requested:
                print("\nEscape pressed. Stopping policy run.")
                stop_reason = "escape_key"
                if attempt_log is not None:
                    attempt_log.write("stop", reason="escape_key")
                break
            if args.recovery_handoff and escape_monitor.handoff_requested:
                pending_output = controller.read_console(print_to_terminal=False)
                pending_events = collect_handoff_console_events(
                    controller, console_event_stream, pending_output
                )
                terminal_received, _ = classify_episode_events(pending_events, args.max_seconds)
                if terminal_received:
                    stop_reason = (
                        "goal_reached" if any(event.name == "goal_reached" for event in pending_events)
                        else "episode_failed"
                    )
                    print(f"\nChamber ended before takeover ({stop_reason}); skipping recovery.")
                else:
                    stop_reason = "recovery_handoff"
                    print("\nP pressed. Releasing policy controls for human recovery. Keep the mouse still until the focus prompt.")
                if attempt_log is not None:
                    attempt_log.write("stop", reason=stop_reason)
                break
            now = time.monotonic()
            if desktop_telemetry is not None:
                desktop_state = desktop_telemetry.latest()
                focus_status = desktop_state.get("window")
                focused = desktop_state["portal_focused"]
            else:
                if now >= next_focus_check:
                    focus_status = query_hyprland_active_window(args.hyprland_instance)
                    next_focus_check = now + 1.0 / args.telemetry_hz
                focused = (focus_status or {}).get("portal_focused")
                desktop_state = {"window": focus_status}
            if focus_guard is not None:
                focus_guard.check(desktop_state, desktop_telemetry.focus_losses if desktop_telemetry else 0,
                                  desktop_telemetry.cursor_exits if desktop_telemetry else 0)
            if args.keep_focused and focused is not True:
                controller.release_policy_actions()
                policy.reset_memory()
                diagnostic_tracker.reset()
                if button_loss_probe is not None:
                    button_loss_probe.reset()
                if cube_target_loss_probe is not None:
                    cube_target_loss_probe.reset()
                input_ready = False
                # Unknown/stale IPC is not counted as measured focus loss and
                # cannot authorize input. Retry observations without injecting.
                if focused is False:
                    focus_loss_count += 1
                    restored = (
                        focus_portal_window(args.hyprland_instance) if args.dry_run
                        else activate_portal_input(controller, args.hyprland_instance)
                    )
                    if (restored or {}).get("portal_focused") is not True:
                        raise RuntimeError("Portal 2 lost focus and could not be refocused")
                if attempt_log is not None:
                    attempt_log.write("input_gate", reason="focus_unknown" if focused is None else "focus_lost",
                                      telemetry=desktop_state, tick=tick_count)
            elif focused is True:
                input_ready = not args.dry_run
            if replay_ownership is not None:
                replay_ownership.check()
            capture_sample = camera.get_latest_frame_sample()
            if (args.cube_approach is not None and previous_capture_id is not None
                    and capture_sample.frame_id == previous_capture_id):
                controller.release_policy_actions()
                capture_sample = camera.get_next_frame_sample(previous_capture_id, timeout=0.08)
            frame_sampled = time.monotonic()
            frame = capture_sample.frame
            frame_timing = {
                "frame_id": capture_sample.frame_id,
                "received_monotonic": capture_sample.received_monotonic,
                "sampled_monotonic": frame_sampled,
                "age_at_sample_seconds": frame_sampled - capture_sample.received_monotonic
                if capture_sample.received_monotonic is not None else None,
                "reused": capture_sample.frame_id == previous_capture_id
                if capture_sample.frame_id is not None and previous_capture_id is not None else None,
                "skipped_frames": max(0, capture_sample.frame_id - previous_capture_id - 1)
                if capture_sample.frame_id is not None and previous_capture_id is not None else None,
            }
            action = None
            raw_action = None
            action_applied = False
            diagnostics = None
            change = None
            if args.cube_approach is not None and (
                frame is None or capture_sample.received_monotonic is None
                or time.monotonic() - capture_sample.received_monotonic > 0.10
                or capture_sample.frame_id == previous_capture_id
            ):
                controller.release_policy_actions()
                stop_reason = "approach_stale_capture"
                attempt_log.write("stop", reason=stop_reason)
                break
            if frame is not None:
                change, previous_frame_sample = frame_change(previous_frame_sample, frame)
                if change is not None:
                    visual_change_total += change
                    visual_change_samples += 1
                if video_writer is not None and args.cube_approach is None:
                    video_writer.write(frame)
                frame_timing["inference_started_monotonic"] = time.monotonic()
                frame_timing["age_at_inference_seconds"] = frame_timing["inference_started_monotonic"] - capture_sample.received_monotonic \
                    if capture_sample.received_monotonic is not None else None
                raw_action, diagnostics = policy.predict_with_diagnostics(frame)
                frame_timing["inference_finished_monotonic"] = time.monotonic()
                if args.expert_replay is not None:
                    frame_timing['action_lookup_started_monotonic']=frame_timing['inference_started_monotonic']
                    frame_timing['action_lookup_finished_monotonic']=frame_timing['inference_finished_monotonic']
                    frame_timing['inference_started_monotonic']=None
                    frame_timing['inference_finished_monotonic']=None
                    frame_timing['age_at_inference_seconds']=None
                rate_info = diagnostics.get("decision_rate")
                if rate_info is not None:
                    if rate_info["refreshed"]:
                        decision_source = {
                            "frame_id": capture_sample.frame_id,
                            "received_monotonic": capture_sample.received_monotonic,
                        }
                    rate_info["source_observation"] = dict(decision_source)
                    frame_timing["model_decision_refreshed"] = rate_info["refreshed"]
                    if not rate_info["refreshed"]:
                        frame_timing["inference_started_monotonic"] = None
                        frame_timing["inference_finished_monotonic"] = None
                        frame_timing["age_at_inference_seconds"] = None
                previous_capture_id = capture_sample.frame_id
                action = limit_mouse_action(raw_action, args.mouse_max_abs)
                if button_loss_probe is not None and diagnostics is not None:
                    carry_diagnostics = diagnostics.get("carry", {})
                    candidate = carry_diagnostics.get("button")
                    if (
                        getattr(policy, "stop", None) == "placement_pose_candidate"
                        and getattr(policy, "carrying", False)
                        and getattr(policy, "release_age", None) is None
                    ):
                        # Keep the carry-only policy alive long enough to run
                        # the controlled loss and score reacquisition.
                        policy.stop = None
                        if diagnostics.get("approach_stop") == "placement_pose_candidate":
                            diagnostics["approach_stop"] = None
                    probe_step = button_loss_probe.step(
                        candidate,
                        carrying=bool(getattr(policy, "carrying", False)),
                        release_pending=getattr(policy, "release_age", None) is not None,
                        controller_stopped=bool(getattr(policy, "stop", None)),
                    )
                    probe_info = probe_step.diagnostics
                    probe_info["policy_action"] = dict(action)
                    if probe_step.action is not None:
                        action = limit_mouse_action(
                            probe_step.action, args.mouse_max_abs,
                        )
                        if hasattr(policy, "last_policy_action"):
                            policy.last_policy_action = dict(action)
                    diagnostics["button_loss_probe"] = probe_info
                if cube_target_loss_probe is not None and diagnostics is not None:
                    candidate = diagnostics.get("cube")
                    visual_memory = diagnostics.get("visual_memory", {})
                    recovery_count = diagnostics.get("recovery_count", 0)
                    probe_step = cube_target_loss_probe.step(
                        candidate,
                        acquired=bool(getattr(policy, "acquired", False)),
                        carrying=bool(getattr(policy, "carrying", False)),
                        pickup_window_active=(
                            not bool(getattr(policy, "carrying", False))
                            and (
                                getattr(policy, "near_frames", 0) > 0
                                or getattr(policy, "pickup_wait", None) is not None
                            )
                        ),
                        controller_stopped=bool(getattr(policy, "stop", None)),
                        controller_searching=(
                            bool(visual_memory.get("cube_reacquisition_active"))
                            or (bool(recovery_count) and not bool(getattr(policy, "acquired", False)))
                        ),
                    )
                    probe_info = probe_step.diagnostics
                    probe_info["policy_action"] = dict(action or {})
                    if probe_step.action is not None:
                        action = limit_mouse_action(
                            probe_step.action, args.mouse_max_abs,
                        )
                        if hasattr(policy, "last_policy_action"):
                            policy.last_policy_action = dict(action)
                    if probe_info["phase"] in ("reacquired", "complete", "not_triggered"):
                        # End on the probe outcome without allowing further
                        # approach or pickup actions after the observation.
                        action = {}
                        diagnostics["approach_stop"] = (
                            "cube_target_reacquired_after_loss"
                            if probe_info["reacquired_after_loss"]
                            else "cube_target_loss_probe_" + str(probe_info["stop_reason"])
                        )
                    diagnostics["cube_target_loss_probe"] = probe_info
                # Inference may take longer than a telemetry interval. Recheck
                # immediately before submission rather than trust pre-GPU focus.
                if desktop_telemetry is not None:
                    desktop_state = desktop_telemetry.latest()
                    focus_status = desktop_state.get("window")
                    focused = desktop_state["portal_focused"]
                if focus_guard is not None:
                    focus_guard.check(desktop_state, desktop_telemetry.focus_losses if desktop_telemetry else 0,
                                      desktop_telemetry.cursor_exits if desktop_telemetry else 0)
                if args.keep_focused and focused is not True:
                    controller.release_policy_actions()
                    policy.reset_memory()
                    diagnostic_tracker.reset()
                    if button_loss_probe is not None:
                        button_loss_probe.reset()
                    if cube_target_loss_probe is not None:
                        cube_target_loss_probe.reset()
                    input_ready = False
                action_started = time.monotonic()
                frame_timing["age_at_action_seconds"] = action_started - capture_sample.received_monotonic \
                    if capture_sample.received_monotonic is not None else None
                if args.expert_replay is not None and tick_count == 0:
                    received = capture_sample.received_monotonic
                    if (received is None or replay_ready_monotonic is None
                            or received < replay_ready_monotonic
                            or not 0 <= action_started - received <= 0.25):
                        from expert_action_replay import ReplayResetError
                        raise ReplayResetError('Replay first observation is stale or predates final chamber ready')
                    attempt_log.write('replay_start_frame', frame_id=capture_sample.frame_id,
                                      received_monotonic=received,
                                      ready_monotonic=replay_ready_monotonic,
                                      age_seconds=action_started-received)
                if (args.cube_approach is not None
                        and frame_timing["age_at_action_seconds"] > 0.10):
                    controller.release_policy_actions()
                    stop_reason = "approach_stale_action"
                    attempt_log.write("stop", reason=stop_reason, frame_timing=frame_timing)
                    if video_writer is not None:
                        video_writer.write(frame)
                    break
                if not args.keep_focused or focused is True:
                    action_applied = apply_predicted_action(
                        controller, action, dry_run=args.dry_run, verbose=args.verbose,
                    )
                    if not args.dry_run and not action_applied:
                        injection_failures += 1
                        if attempt_log is not None:
                            attempt_log.write("injection_failure", action=action,
                                              result=getattr(controller, "last_action_result", None))
                        raise RuntimeError("Policy action submission failed; stopping benchmark")
                action_finished = time.monotonic()
                tick_count += 1
                # Keep synchronous encoder writes out of the observation-to-action
                # path for the freshness-guarded cube pilots.
                if video_writer is not None and args.cube_approach is not None:
                    video_writer.write(frame)

            console_output = controller.read_console(print_to_terminal=False)
            parsed_events = collect_console_events(console_event_stream, console_output)
            if attempt_log is not None:
                for event in parsed_events:
                    if event.name == "puzzle_progress":
                        attempt_log.write(
                            "puzzle_progress", tick=tick_count,
                            elapsed_seconds=time.monotonic() - started,
                            milestone=event.value,
                        )
            if camera_telemetry is not None:
                camera_telemetry.consume(console_output, tick_count)
            console_events = [
                f"EVT|{event.name}" for event in parsed_events
                if event.name in ("chamber_ready", "goal_reached", "episode_failed")
            ]
            terminal_received, ignored_chamber_timeout = classify_episode_events(
                parsed_events, args.max_seconds
            )
            if attempt_log is not None and action is not None:
                attempt_log.write(
                    "tick", tick=tick_count,
                    elapsed_seconds=time.monotonic() - started,
                    action=action, raw_action=raw_action,
                    mouse_limited=raw_action != action, policy=diagnostics,
                    action_applied=action_applied,
                    action_started_monotonic=action_started,
                    action_finished_monotonic=action_finished,
                    frame_timing=frame_timing,
                    injection_result=getattr(controller, "last_action_result", None) if action_applied else None,
                    visual_delta=change, focus=focus_status,
                    desktop_sample=desktop_state, input_ready=input_ready,
                    console_events=console_events,
                )
            if args.cube_approach is not None and diagnostics and diagnostics.get("approach_stop"):
                stop_reason = diagnostics["approach_stop"]
                break
            if args.expert_replay is not None and terminal_received:
                policy.finish()
            if any(event.name == "chamber_ready" for event in parsed_events):
                policy.reset()
                diagnostic_tracker.reset()
                if button_loss_probe is not None:
                    button_loss_probe.reset()
                if cube_target_loss_probe is not None:
                    cube_target_loss_probe.reset()
                controller.release_policy_actions()
            if ignored_chamber_timeout:
                print(
                    "Chamber timeout event ignored; "
                    f"the runner will stop at {args.max_seconds:g} seconds."
                )
            if terminal_received:
                policy.reset()
                diagnostic_tracker.reset()
                controller.release_policy_actions()
                if any(event.name == "goal_reached" for event in parsed_events):
                    terminal_outcome = "goal_reached"
                    failure_reason = None
                else:
                    terminal_outcome = "episode_failed"
                    failure = next(
                        (event for event in parsed_events if event.name == "episode_failed"),
                        None,
                    )
                    failure_reason = failure.value.strip() if failure else None
                if attempt_log is not None:
                    attempt_log.write(
                        "terminal", outcome=terminal_outcome,
                        reason=failure_reason,
                    )
                print("Episode terminal event received.")
                if not args.continue_after_event:
                    stop_reason = terminal_outcome
                    break

            now = time.monotonic()
            if now >= next_status:
                if args.verbose and action is not None:
                    focus_text = (
                        "unknown" if focused is None
                        else "portal" if focused else str((focus_status or {}).get("class"))
                    )
                    print(
                        f"status t={now - started:6.1f}s ticks={tick_count} "
                        f"focus={focus_text} input={'ready' if input_ready else 'n/a'} "
                        f"visual_delta={change or 0.0:.3f} "
                        f"action={action_label(action)} "
                        f"{mouse_delta_label(action)}"
                        f" cursor={desktop_state.get('cursor')}"
                        f" cursor_in_window={desktop_state.get('cursor_inside_game_window')}"
                        f" workspace={desktop_state.get('active_workspace')}"
                    )
                next_status = now + args.status_every

            if action is not None and action_applied:
                for event in diagnostic_tracker.update(
                    now - started, action, change
                ):
                    if attempt_log is not None:
                        attempt_log.write(
                            "diagnostic", tick=tick_count,
                            elapsed_seconds=now - started, **event,
                        )
                    if args.verbose and event["phase"] == "start":
                        print(
                            f"diagnostic t={now - started:6.1f}s "
                            f"event={event['event']}"
                        )
                idle_seconds = diagnostic_tracker.idle_streak_seconds(now - started)
                if idle_seconds is not None and idle_seconds >= POLICY_FREEZE_STOP_SECONDS:
                    stop_reason = "policy_freeze"
                    if attempt_log is not None:
                        attempt_log.write(
                            "stop", tick=tick_count, reason=stop_reason,
                            idle_seconds=idle_seconds,
                            threshold_seconds=POLICY_FREEZE_STOP_SECONDS,
                        )
                    print(
                        "Policy remained idle for "
                        f"{idle_seconds:.1f}s; stopping and releasing inputs.",
                        flush=True,
                    )
                    break

            if camera_telemetry is not None:
                camera_telemetry.request(tick_count)

            next_tick += tick_duration
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_tick = time.monotonic()
        if replay_ownership is not None and replay_ownership.armed:
            replay_ownership.check()
            if attempt_log is not None:
                attempt_log.write('replay_input_ownership',status='verified_until_control_end')
    except FocusGuardViolation as error:
        stop_reason = "focus_guard_violation"
        if attempt_log is not None:
            attempt_log.write("focus_guard", event="stopped", reason=str(error),
                              telemetry=desktop_state if desktop_telemetry else None)
        print(f"Focus guard stopped the attempt: {error}")
        raise
    except KeyboardInterrupt as interrupt:
        print("\nEmergency stop requested.")
        stop_reason = "keyboard_interrupt"
        interruption_signal = getattr(interrupt, "signum", None)
        if attempt_log is not None:
            attempt_log.write("stop", reason=stop_reason)
    except InterruptedError:
        stop_reason = "escape_key"
        if attempt_log is not None:
            attempt_log.write("stop", reason=stop_reason)
    except MouseCaptureError as error:
        stop_reason = "mouse_capture_failed"
        if attempt_log is not None:
            attempt_log.write("mouse_preflight", phase="failed", error=str(error))
        raise
    except Exception as error:
        stop_reason = "mouse_capture_failed" if preflight_status == "failed" else "error"
        if args.expert_replay is not None:
            stop_reason={'ReplayPoseError':'expert_replay_pose_mismatch','ReplayTimingError':'expert_replay_timing_invalid','ReplayResetError':'expert_replay_reset_invalid','ReplayInputOwnershipError':'expert_replay_input_interference'}.get(type(error).__name__,'expert_replay_error')
        if attempt_log is not None:
            attempt_log.write("error", error_type=type(error).__name__, message=str(error))
        raise
    finally:
        signal_handlers.begin_cleanup()

        def restore_focus_guard():
            if focus_guard is None:
                return None
            restoration = focus_guard.restore()
            if attempt_log is not None:
                attempt_log.write("focus_guard", event="cleanup", **restoration)
            if restoration["status"] == "failed":
                raise FocusGuardViolation(
                    "Could not restore Hyprland guard settings; see the cleanup commands"
                )
            return restoration

        def finalize_video():
            if video_writer is None:
                return None
            video_writer.release()
            print(f"Model attempt saved to: {video_path}")
            return str(video_path)

        def release_inputs():
            policy_release = controller.release_policy_actions()
            explicit_release = controller.clear_replay_inputs()
            result = {
                "policy_release_submitted": policy_release,
                "explicit_release_submitted": explicit_release,
            }
            if not policy_release or not explicit_release:
                raise RuntimeError(f"one or more key/button releases were rejected: {result}")
            return result

        def return_to_menu():
            if args.recovery_handoff and stop_reason == "recovery_handoff":
                return {
                    "status": "deferred",
                    "reason": "the parent recovery session continues human control in this chamber",
                }
            if not gameplay_started:
                return {"status": "skipped", "reason": "no live gameplay was started"}
            return request_main_menu(controller)

        def detach_virtual_inputs():
            return controller.close_virtual_input_devices(
                preserve_mouse=virtual_mouse is not None,
            )

        # Finish gameplay media/logs and detach attempt-owned input before the
        # menu transition. The verified menu result is written to a sidecar.
        cleanup_steps = [
            ("stop_policy", controller.stop_policy_actions),
            ("stop_desktop_telemetry", desktop_telemetry.stop if desktop_telemetry else lambda: None),
            ("close_camera_telemetry", (lambda: camera_telemetry.close(tick_count)) if camera_telemetry else lambda: None),
            ("restore_focus_guard", restore_focus_guard),
            ("stop_replay_ownership", replay_ownership.stop if replay_ownership else lambda: None),
            ("stop_escape_monitor", escape_monitor.stop),
            ("restore_restart_binding", (lambda: restore_portal_binding(controller, "r", saved_restart_binding)) if saved_restart_binding is not None else lambda: None),
            ("stop_camera", camera.stop),
            ("release_inputs", release_inputs),
            ("detach_virtual_input_devices", detach_virtual_inputs),
            ("finalize_video", finalize_video),
        ]
        cleanup_results = run_cleanup_steps(cleanup_steps)
        for name, result in cleanup_results.items():
            if result["status"] == "failed":
                print(f"Gameplay cleanup failed at {name}: {result.get('error')}", flush=True)
        recovery_handoff_continues = (
            args.recovery_handoff and stop_reason == "recovery_handoff"
        )
        cleanup_failures = {
            name: result for name, result in cleanup_results.items()
            if result["status"] == "failed"
        }
        if attempt_log is not None:
            log_result = run_cleanup_steps([
                ("write_summary", lambda: attempt_log.write(
                    "summary",
                    ticks=tick_count,
                    focus_losses=desktop_telemetry.focus_losses if desktop_telemetry else focus_loss_count,
                    telemetry=desktop_telemetry.summary() if desktop_telemetry else None,
                    camera_telemetry=camera_telemetry.summary() if camera_telemetry else None,
                    mouse_preflight=preflight_status,
                    focus_guard_cleanup=focus_guard.restore_result if focus_guard else None,
                    injection_failures=injection_failures,
                    input_ready=input_ready,
                    mean_visual_delta=(
                        visual_change_total / visual_change_samples
                        if visual_change_samples else None
                    ),
                    stop_reason=stop_reason,
                    interruption_signal=interruption_signal,
                    diagnostic_counts=diagnostic_tracker.counts,
                    cleanup=cleanup_results,
                    main_menu_cleanup={
                        "status": "deferred" if recovery_handoff_continues else "pending",
                        "reason": "cleanup outcome is recorded separately after menu handling",
                    },
                    cleanup_record="cleanup.json",
                    cleanup_status=(
                        "deferred_handoff" if recovery_handoff_continues
                        else "pending_menu_return"
                    ),
                    cleanup_failures=cleanup_failures,
                )),
                ("close_attempt_log", attempt_log.close),
            ])
            cleanup_results.update(log_result)
            print(f"\n=== ATTEMPT LOG SAVED ===\n{log_path}\n", flush=True)

        menu_steps = run_cleanup_steps([("return_to_main_menu", return_to_menu)])
        cleanup_results.update(menu_steps)
        menu_result = menu_steps["return_to_main_menu"].get("result", {})
        menu_cleanup_verified = not gameplay_started or (
            isinstance(menu_result, dict) and menu_result.get("status") == "verified"
        ) or recovery_handoff_continues
        if gameplay_started and not menu_cleanup_verified:
            menu_steps["return_to_main_menu"] = {
                "status": "failed",
                "error": menu_result.get("error", "menu return was not verified"),
                "result": menu_result,
            }
            cleanup_results["return_to_main_menu"] = menu_steps["return_to_main_menu"]

        disconnect_results = run_cleanup_steps([("disconnect_controller", controller.disconnect)])
        cleanup_results.update(disconnect_results)
        cleanup_results.update(run_cleanup_steps([
            ("restore_signal_handlers", signal_handlers.restore),
        ]))
        cleanup_failures = {
            name: result for name, result in cleanup_results.items()
            if result["status"] == "failed"
        }
        cleanup_status = (
            "deferred_handoff" if recovery_handoff_continues
            else "verified" if menu_cleanup_verified and not cleanup_failures
            else "failed"
        )
        artifact_directory = (
            Path(args.recording_dir) if args.recording_dir is not None
            else Path(video_path).parent if video_path is not None
            else Path(log_path).parent if log_path is not None
            else None
        )
        if artifact_directory is not None:
            cleanup_record = {
                "schema": "shionn_gameplay_cleanup_v1",
                "status": cleanup_status,
                "stop_reason": stop_reason,
                "pre_menu_cleanup": {
                    name: result for name, result in cleanup_results.items()
                    if name not in ("return_to_main_menu", "disconnect_controller", "restore_signal_handlers")
                },
                "main_menu_cleanup": menu_result,
                "post_menu_cleanup": {
                    name: cleanup_results[name]
                    for name in ("disconnect_controller", "restore_signal_handlers")
                    if name in cleanup_results
                },
                "cleanup_failures": cleanup_failures,
            }
            try:
                cleanup_record_path = write_cleanup_record(artifact_directory, cleanup_record)
                print(f"Gameplay cleanup record: {cleanup_record_path}", flush=True)
            except Exception as error:
                cleanup_status = "failed"
                cleanup_failures["write_cleanup_record"] = {
                    "status": "failed", "error_type": type(error).__name__, "error": str(error),
                }
                print(f"Gameplay cleanup record failed: {type(error).__name__}: {error}", flush=True)
        print("Policy stopped and held actions released.")
        if args.cube_approach is not None:
            print(f"\n=== CUBE APPROACH STOPPED ({stop_reason}) ===", flush=True)
            if stop_reason == "pickup_probe_ready":
                print(
                    "PICKUP PROBE READY. Press E once in Portal 2 without moving or aiming.",
                    flush=True,
                )
            elif args.cube_carry:
                print("CUBE CARRY TRIAL ENDED. Leave the cube untouched and share the run folder.", flush=True)
            elif args.cube_autonomous_pickup:
                print("AUTONOMOUS PICKUP TRIAL ENDED. Leave the game state unchanged and share the run folder.", flush=True)
            elif args.cube_pickup_aim:
                print("NO PICKUP PROBE. Enter no_probe if the shell prompts for a result.", flush=True)
        if not menu_cleanup_verified:
            raise RuntimeError(
                "Portal 2 main-menu cleanup failed: "
                + str(menu_result.get("error", menu_result))
            )
        if cleanup_results.get("restore_focus_guard", {}).get("error_type") == "FocusGuardViolation":
            raise FocusGuardViolation(
                "Could not restore Hyprland guard settings; see the cleanup commands"
            )
        if cleanup_failures:
            raise RuntimeError(f"Portal 2 cleanup failed: {cleanup_failures}")


if __name__ == "__main__":
    try:
        main()
    except FocusGuardViolation:
        # Let sequence orchestration recognize early setup failures even when
        # capture/log creation has not started yet.
        raise SystemExit(FOCUS_GUARD_EXIT_CODE) from None
