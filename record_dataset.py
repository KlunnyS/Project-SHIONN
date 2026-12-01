"""Continuously record human demonstrations from a Portal 2 chamber.

The recorder is intentionally video-only. ``WaylandCamera`` captures raw video
frames and ``FFmpegVideoWriter`` passes ``-an`` to FFmpeg, so episode MP4 files
never contain an audio stream.
"""

from __future__ import annotations

# Python standard library: CLI, event timing, and recording metadata.
import argparse
import hashlib
import json
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# Project modules at the repository root: capture and Portal 2 control.
from episode_events import EpisodeEvent, EpisodeEventStream
from recorder import EpisodeRecorder
from gameplay_cleanup import GameplaySignalHandlers, cleanup_live_controller, run_cleanup_steps
from wrapper import Portal2Controller, is_game_running, launch_game


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously record 24 FPS/FHD Portal 2 demonstration episodes."
    )
    parser.add_argument(
        "--map", dest="map_names", action="append", metavar="NAME",
        help="Map to record. Repeat for round-robin recording; defaults to dataset_test1.",
    )
    parser.add_argument(
        "--registered-start",
        help="Restore this registered setup-only start before each recorded attempt.",
    )
    parser.add_argument(
        "--start-config", type=Path, default=Path("configs/registered_starts_v1.json"),
        help="Registered-start JSON used with --registered-start.",
    )
    parser.add_argument(
        "--map-file", type=Path,
        help="Installed BSP to fingerprint for a named-start development recording.",
    )
    parser.add_argument("--port", type=int, default=8020)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument(
        "--setup-check-seconds", type=float,
        help="Record one short diagnostic capture after restoring a named start, then exit.",
    )
    parser.add_argument("--ordered-camera-frames", action="store_true",
                        help="Buffer short camera bursts and record successive camera frames")
    parser.add_argument(
        "--log-puzzle-progress", action="store_true",
        help="Save evaluation-only puzzle milestones in episode metadata.",
    )
    parser.add_argument("--focus-delay", type=float, default=5.0)
    parser.add_argument("--restart-delay", type=float, default=1.0)
    parser.add_argument("--ready-timeout", type=float, default=60.0)
    parser.add_argument(
        "--episodes", "--episode",
        type=int,
        default=0,
        help="Successful episodes per map; failures retry the same map. 0 cycles until stopped or capped.",
    )
    parser.add_argument(
        "--max-attempts", type=int,
        help="Stop after this many finalized attempts total, regardless of goal outcome. Useful for bounded skill clips.",
    )
    parser.add_argument(
        "--skill-focus",
        choices=("approach_pickup", "carry_place", "search_reacquisition", "interaction_recovery"),
        help=(
            "Record the intended skill focus in metadata. In this mode, K finalizes "
            "the current integrity-checked segment; it is not a frame-level label."
        ),
    )
    parser.add_argument(
        "--collection-session-id",
        help=(
            "Stable identifier for one physical recording session. Reuse it across "
            "separate per-map invocations performed in the same sitting."
        ),
    )
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--crf", type=int, default=20)
    parser.add_argument(
        "--episodes-root", type=Path, default=None,
        help="Recording root; proactive-turn mode defaults to its dedicated folder.",
    )
    parser.add_argument(
        "--proactive-turn", action="store_true",
        help=(
            "Record a training-only turn correction from a manually selected "
            "pre-wall position; press physical P to begin each clip."
        ),
    )
    parser.add_argument(
        "--turn-direction", choices=("left", "right"),
        help="Required with --proactive-turn; saved in episode metadata.",
    )
    parser.add_argument(
        "--output",
        help="Wayland output name from `wf-recorder -L`; defaults to the first output.",
    )
    parser.add_argument(
        "--mouse-device",
        help="Pointer event path or case-insensitive name fragment, such as /dev/input/event9 or Basilisk.",
    )
    parser.add_argument(
        "--no-launch",
        action="store_true",
        help="Fail instead of launching Portal 2 when it is not running.",
    )
    parser.add_argument('--oracle-source',action='store_true',help='One fresh diagnostic demonstration with pose/map fingerprint; excluded from training')
    parser.add_argument('--oracle-map-file',type=Path)
    parser.add_argument('--oracle-checkpoint',type=Path,default=Path('models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt'))
    args = parser.parse_args(argv)
    args.map_names = args.map_names or ["dataset_test1"]
    # Keep proactive examples separate by default while retaining the existing
    # normal-recording path and honoring an explicitly supplied root.
    if args.episodes_root is None:
        if args.setup_check_seconds is not None:
            args.episodes_root = Path("model_attempts/registered_start_validation")
        elif args.registered_start:
            args.episodes_root = Path("model_attempts/human_registered_start_pending")
        else:
            args.episodes_root = Path('model_attempts/expert_oracle_20261112/sources_pending') if args.oracle_source else Path(
                "episodes/corrections/proactive_turns"
                if args.proactive_turn else "episodes"
            )
    return args


def validate_args(args: argparse.Namespace) -> None:
    if args.setup_check_seconds is not None:
        if not 1.0 <= args.setup_check_seconds <= 30.0:
            raise ValueError("--setup-check-seconds must be between 1 and 30")
        if not args.registered_start:
            raise ValueError("--setup-check-seconds requires --registered-start")
        if any(
            args.episodes_root.resolve().is_relative_to(root.resolve())
            for root in (Path("episodes"), Path("data/datasets"), Path("models"))
        ):
            raise ValueError("Named-start setup checks must stay outside training roots")
    if getattr(args,'oracle_source',False):
        if args.episodes_root.resolve().is_relative_to(Path('episodes').resolve()) or args.episodes_root.resolve().is_relative_to(Path('data/datasets').resolve()):raise ValueError('Oracle sources must stay outside ordinary training roots')
        if args.proactive_turn or args.episodes!=1 or len(args.map_names)!=1 or args.map_names[0]!='dataset_test1' or args.fps!=24 or not args.no_launch or not args.output or not 0<args.duration<=55 or not 0<=args.focus_delay<=10 or not 0<args.ready_timeout<=60:
            raise ValueError('Oracle source requires one test1 episode,24FPS, no-launch, duration at most55, without proactive mode')
        if args.oracle_map_file is None or not args.oracle_map_file.is_file() or args.oracle_map_file.stem!=args.map_names[0] or args.oracle_map_file.suffix.lower()!='.bsp':
            raise ValueError('Provide the actual installed dataset_test1.bsp with --oracle-map-file')
        if not args.oracle_checkpoint.is_file() or not args.oracle_checkpoint.with_suffix('.json').is_file():raise ValueError('Oracle bin reference missing')
    if len(set(args.map_names)) != len(args.map_names):
        raise ValueError("--map names must be unique")
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in args.map_names):
        raise ValueError("--map names must contain only letters, digits, underscores, or hyphens")
    if args.duration <= 0:
        raise ValueError("--duration must be greater than zero")
    if args.focus_delay < 0 or args.restart_delay < 0:
        raise ValueError("delays must be zero or greater")
    if args.ready_timeout <= 0:
        raise ValueError("--ready-timeout must be greater than zero")
    if args.episodes < 0:
        raise ValueError("--episodes must be zero or greater")
    if args.max_attempts is not None and args.max_attempts < 1:
        raise ValueError("--max-attempts must be at least one")
    collection_session_id = getattr(args, "collection_session_id", None)
    if collection_session_id is not None and not re.fullmatch(
        r"[A-Za-z0-9_-]{1,80}", collection_session_id
    ):
        raise ValueError("--collection-session-id must use 1-80 letters, digits, underscores, or hyphens")
    if args.fps <= 0 or args.width <= 0 or args.height <= 0:
        raise ValueError("capture dimensions and FPS must be greater than zero")
    if args.proactive_turn:
        if args.turn_direction not in ("left", "right"):
            raise ValueError("--proactive-turn requires --turn-direction left or right")
        training_maps = {f"dataset_test{number}" for number in range(1, 11)}
        outside_training = sorted(set(args.map_names) - training_maps)
        if outside_training:
            raise ValueError(
                "proactive-turn training recordings must use dataset_test1 through "
                f"dataset_test10; got {', '.join(outside_training)}"
            )
    elif args.turn_direction is not None:
        raise ValueError("--turn-direction can only be used with --proactive-turn")
    if args.registered_start:
        if args.proactive_turn or args.oracle_source:
            raise ValueError(
                "--registered-start cannot be combined with proactive or oracle-source mode"
            )
        if len(args.map_names) != 1:
            raise ValueError("--registered-start requires exactly one --map per invocation")
        if not args.ordered_camera_frames:
            raise ValueError("--registered-start requires --ordered-camera-frames")
        if args.map_file is None or not args.map_file.is_file():
            raise ValueError(
                "--registered-start requires an existing --map-file BSP for provenance"
            )
        if args.map_file.suffix.lower() != ".bsp" or args.map_file.stem != args.map_names[0]:
            raise ValueError("--map-file must be the installed BSP matching the selected --map")
        args.map_sha256 = hashlib.sha256(args.map_file.read_bytes()).hexdigest()
        args.map_file_resolved = str(args.map_file.resolve())
        from registered_starts import load_start

        args.registered_start_record = load_start(
            args.start_config, args.registered_start, args.map_names[0]
        )
        pinned_bsp_sha256 = args.registered_start_record.get("map_bsp_sha256")
        if pinned_bsp_sha256 is not None and pinned_bsp_sha256 != args.map_sha256:
            raise ValueError(
                "Registered start BSP fingerprint does not match --map-file"
            )
        if any(
            args.episodes_root.resolve().is_relative_to(Path(root).resolve())
            for root in ("episodes", "data/datasets", "models")
        ):
            raise ValueError(
                "Named-start recordings must stay outside automatic training/data roots"
            )
    elif args.map_file is not None:
        raise ValueError("--map-file is only used with --registered-start")


def prepare_registered_start(
    recorder: EpisodeRecorder,
    controller: Portal2Controller,
    event_stream: EpisodeEventStream,
    args: argparse.Namespace,
) -> dict:
    """Restore and verify a named start, discarding all setup-time input."""
    from registered_starts import (
        SetupEventGuard,
        reject_setup_events,
        restore_start,
        verify_start,
    )

    start = args.registered_start_record
    controller.read_console(print_to_terminal=False)
    controller.event_buffer.clear()
    event_stream.clear()
    previous_observer = getattr(controller, "console_observer", None)
    previous_reject = getattr(controller, "_reject_setup_terminals", False)
    previous_diagnostics = getattr(controller, "_setup_query_diagnostics", None)
    guard = SetupEventGuard(wait_for_ready=True)
    query_diagnostics = []
    controller._setup_event_guard = guard
    controller.console_observer = guard.feed
    controller._reject_setup_terminals = True
    controller._setup_query_diagnostics = query_diagnostics
    stage = "load_map"
    try:
        load_map_and_wait_for_ready(
            controller, event_stream, start["map"], args.ready_timeout
        )
        if not guard.ready:
            raise RuntimeError(
                "Named-start setup did not observe chamber_ready; refusing recording"
            )
        guard.check()
        if controller.release_policy_actions() is False:
            raise RuntimeError("Could not release policy actions before named-start setup")
        stage = "restore_and_verify_pose"
        restored = restore_start(controller, start)
        controller.read_console(print_to_terminal=False)
        reject_setup_events(controller)
        controller.event_buffer.clear()
        recorder.tracker.get_snapshot_and_reset()
        final = verify_start(controller, start)
        controller.read_console(print_to_terminal=False)
        reject_setup_events(controller)
        controller.event_buffer.clear()
        trailing = recorder.tracker.get_snapshot_and_reset()
        if any(
            trailing.get(key)
            for key in (
                "move_w", "move_a", "move_s", "move_d", "jump", "crouch",
                "use", "fire_left", "fire_right",
            )
        ):
            raise RuntimeError("Release gameplay controls before named-start recording")
        setup_controls = recorder.tracker.pop_control_events()
        if setup_controls:
            raise RuntimeError(
                "A recorder control key was pressed during named-start setup; "
                f"no episode was started ({setup_controls})"
            )
        restored["pre_recording_verification"] = final
        restored["setup_query_diagnostics"] = query_diagnostics
        return restored
    except Exception as error:
        # Cleanup evidence is written by main(), but setup failures happen
        # before an episode exists. Preserve the query-level evidence beside
        # that cleanup record so timeouts can be diagnosed after the process
        # exits instead of relying on transient console output.
        episodes_root = getattr(args, "episodes_root", None)
        if episodes_root is not None:
            try:
                episodes_root.mkdir(parents=True, exist_ok=True)
                diagnostic_path = episodes_root / (
                    "setup_failure_"
                    + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
                    + "_"
                    + uuid.uuid4().hex[:8]
                    + ".json"
                )
                diagnostic = {
                    "schema": "shionn_registered_start_setup_failure_v1",
                    "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "start_id": start.get("id"),
                    "map": start.get("map"),
                    "start_config_sha256": start.get("config_sha256"),
                    "stage": stage,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "queries": query_diagnostics,
                }
                temporary = diagnostic_path.with_suffix(".json.tmp")
                temporary.write_text(
                    json.dumps(diagnostic, indent=2, sort_keys=True) + "\n"
                )
                temporary.replace(diagnostic_path)
                print(
                    f"Named-start setup diagnostics saved to: {diagnostic_path}",
                    flush=True,
                )
            except Exception as diagnostic_error:
                print(
                    "Could not persist named-start setup diagnostics: "
                    f"{type(diagnostic_error).__name__}: {diagnostic_error}",
                    file=sys.stderr,
                    flush=True,
                )
        raise
    finally:
        controller._reject_setup_terminals = previous_reject
        controller.console_observer = previous_observer
        if previous_diagnostics is None:
            del controller._setup_query_diagnostics
        else:
            controller._setup_query_diagnostics = previous_diagnostics
        if hasattr(controller, "_setup_event_guard"):
            del controller._setup_event_guard
        event_stream.clear()


def connect_controller(controller: Portal2Controller, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if controller.connect():
            time.sleep(0.5)
            controller.read_console(print_to_terminal=False)
            controller.event_buffer.clear()
            return
        print("Waiting for Portal 2's netconsole...")
        time.sleep(2.0)
    raise RuntimeError(
        "Could not connect to Portal 2. Restart it with '-netconport "
        f"{controller.port}'."
    )


def write_cleanup_record(episodes_root: Path, cleanup: dict) -> Path:
    """Persist shutdown evidence, including failures before an episode exists."""
    episodes_root.mkdir(parents=True, exist_ok=True)
    destination = episodes_root / "cleanup.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite cleanup record: {destination}")
    def contains_failure(value) -> bool:
        if isinstance(value, dict):
            return value.get("status") == "failed" or any(
                contains_failure(child) for child in value.values()
            )
        if isinstance(value, (list, tuple)):
            return any(contains_failure(child) for child in value)
        return False

    payload = {
        "schema": "shionn_gameplay_cleanup_v1",
        "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "overall_status": "failed" if contains_failure(cleanup) else "verified",
        "cleanup": cleanup,
    }
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(destination)
    return destination


def wait_for_camera(recorder: EpisodeRecorder, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while recorder.camera.get_latest_frame() is None:
        camera_error = getattr(recorder.camera, "capture_error", None)
        if isinstance(camera_error, str) and camera_error:
            raise RuntimeError(
                f"Camera capture failed before the first frame: {camera_error}"
            )
        if recorder.camera.proc and recorder.camera.proc.poll() is not None:
            detail = recorder.camera.error_summary()
            message = "wf-recorder exited before producing a frame"
            if detail:
                message += f":\n{detail}"
            raise RuntimeError(message)
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "No frames received from wf-recorder; check Wayland permissions and the selected output"
            )
        time.sleep(0.05)


def read_events(
    controller: Portal2Controller, event_stream: EpisodeEventStream
) -> list[EpisodeEvent]:
    event_stream.feed(controller.read_console(print_to_terminal=False))
    events = []
    while True:
        event = event_stream.pop()
        if event is None:
            return events
        events.append(event)


def load_map_and_wait_for_ready(
    controller: Portal2Controller,
    event_stream: EpisodeEventStream,
    map_name: str,
    timeout: float,
) -> None:
    # Discard any terminal output queued by the previous map before waiting for
    # this map's chamber-ready event.
    controller.read_console(print_to_terminal=False)
    controller.event_buffer.clear()
    event_stream.clear()
    controller.send_command(f"map {map_name}")
    print(f"Loading map '{map_name}' and waiting for EVT|chamber_ready...")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for event in read_events(controller, event_stream):
            if event.name == "chamber_ready":
                print("Chamber ready.")
                return
        time.sleep(0.05)
    raise RuntimeError(
        f"Map '{map_name}' did not emit EVT|chamber_ready within {timeout:g} seconds"
    )


def event_outcome(event: EpisodeEvent) -> str | None:
    if event.name == "goal_reached":
        return "goal_reached"
    if event.name == "episode_failed":
        reason = re.sub(r"[^a-zA-Z0-9_-]+", "_", event.value).strip("_")
        return reason or "episode_failed"
    return None


def wait_for_terminal_event(
    controller: Portal2Controller,
    event_stream: EpisodeEventStream,
    duration: float,
    recorder: EpisodeRecorder | None = None,
    reject_new_chamber: bool = False,
    require_focus: bool = False,
    requested_waypoint: str | None = None,
    waypoint_events: list | None = None,
    puzzle_events: list | None = None,
    allow_skill_segment_stop: bool = False,
) -> str:
    if requested_waypoint is not None and requested_waypoint not in ("A", "B"):
        raise ValueError("requested_waypoint must be A or B")
    remaining_duration = duration if duration > 0 else None
    previous_tick = time.monotonic()
    while True:
        tracker = getattr(recorder, "tracker", None) if recorder is not None else None
        tracker_errors = tracker.capture_errors() if tracker is not None and hasattr(tracker, "capture_errors") else ()
        if isinstance(tracker_errors, (tuple, list)) and tracker_errors:
            return "capture_error"
        capture_failure = getattr(recorder, "capture_failure_reason", None) if recorder is not None else None
        if isinstance(capture_failure, str) and capture_failure:
            return "capture_error"
        if require_focus:
            from run_imitation import query_hyprland_active_window
            if not (query_hyprland_active_window('auto') or {}).get('portal_focused'):
                return 'focus_lost'
        now = time.monotonic()
        if remaining_duration is not None and (recorder is None or not recorder.paused):
            remaining_duration -= now - previous_tick
        previous_tick = now

        if recorder is not None:
            for control in recorder.tracker.pop_control_events():
                if control == "stop":
                    if allow_skill_segment_stop:
                        print("K pressed; finalizing this focused skill segment.")
                        return "skill_segment_complete"
                    print("K pressed; ending recording session.")
                    return "interrupted"
                if control == "restart":
                    print("R pressed; restarting this chamber's model attempt.")
                    return "restart_requested"
                if control == "pause":
                    if require_focus:return "oracle_paused"
                    recorder.toggle_pause()

        for event in read_events(controller, event_stream):
            if reject_new_chamber and event.name == "chamber_ready":
                print("A new chamber-ready event arrived during recovery; rejecting this clip.")
                return "map_reloaded"
            if puzzle_events is not None and event.name == "puzzle_progress":
                puzzle_events.append({
                    "milestone": event.value,
                    "received_monotonic": time.monotonic(),
                })
            if requested_waypoint is not None:
                if waypoint_events is not None:
                    waypoint_events.append({"name": event.name, "value": event.value,
                                            "received_monotonic": time.monotonic()})
                if event.name == "waypoint_reached":
                    if event.value not in ("A", "B"):
                        return "invalid_waypoint_event"
                    return "waypoint_reached" if event.value == requested_waypoint else "wrong_waypoint"
                if event.name == "goal_reached":
                    return "wrong_destination"
            outcome = event_outcome(event)
            if outcome:
                print(f"Terminal event received: {event.name}|{event.value}")
                return outcome

        if recorder is not None and recorder.paused:
            time.sleep(0.05)
            continue
        if remaining_duration is not None and remaining_duration <= 0:
            print(f"Local {duration:g}-second recording limit reached.")
            return "timeout"
        time.sleep(min(0.05, remaining_duration) if remaining_duration is not None else 0.05)


def wait_for_proactive_start(
    recorder: EpisodeRecorder,
    controller: Portal2Controller,
    event_stream: EpisodeEventStream,
) -> str:
    """Wait for the operator to position before the turn and press physical P."""
    print(
        "Position Portal 2 at the chosen pre-wall turn approach. "
        "No data is being recorded yet; press P to start the proactive-turn clip."
    )
    while True:
        capture_errors = recorder.tracker.capture_errors()
        if isinstance(capture_errors, (tuple, list)) and capture_errors:
            print("Input capture failed before recording: " + "; ".join(capture_errors))
            return "capture_error"
        for control in recorder.tracker.pop_control_events():
            if control == "start":
                return "start"
            if control == "stop":
                print("K pressed before recording; ending session without a clip.")
                return "interrupted"
            if control == "pause":
                print("Esc has no effect before a proactive-turn clip starts.")

        for event in read_events(controller, event_stream):
            if event.name == "chamber_ready":
                print("Chamber reloaded before recording; retrying from a fresh chamber.")
                return "restart_requested"
            outcome = event_outcome(event)
            if outcome:
                print(
                    f"Chamber ended before recording ({outcome}); "
                    "no clip was written."
                )
                return "restart_requested"
        time.sleep(0.05)


@dataclass
class RecordingProgress:
    successes: int = 0
    attempts: int = 0
    successes_by_map: dict[str, int] = field(default_factory=dict)


def record_episodes(
    recorder: EpisodeRecorder,
    controller: Portal2Controller,
    event_stream: EpisodeEventStream,
    args: argparse.Namespace,
    progress: RecordingProgress,
) -> None:
    progress.successes_by_map = {name: 0 for name in args.map_names}
    map_index = 0
    session_id = getattr(args, "collection_session_id", None) or uuid.uuid4().hex
    setup_check_seconds = getattr(args, "setup_check_seconds", None)
    while True:
        map_name = args.map_names[map_index]
        start_verification = None
        if getattr(args, "registered_start", None):
            start_verification = prepare_registered_start(
                recorder, controller, event_stream, args
            )
        else:
            load_map_and_wait_for_ready(
                controller,
                event_stream,
                map_name,
                args.ready_timeout,
            )
        if getattr(args, "proactive_turn", False):
            start_result = wait_for_proactive_start(
                recorder, controller, event_stream
            )
            if start_result in ("interrupted", "capture_error"):
                return
            if start_result != "start":
                time.sleep(args.restart_delay)
                continue

        # Discard menu, positioning, and start-key input accumulated while no
        # episode was active. Held movement keys remain captured on tick 0.
        recorder.tracker.get_snapshot_and_reset()
        metadata_extra = {
            "source": "human_demonstration",
            "action_owner": "human",
            "dataset_role": (
                "training_candidate_pending_review"
                if getattr(args, "proactive_turn", False)
                else "human_development_pending_review"
            ),
            "training_approved": False,
            "session_id": session_id,
            "collection_session_id": session_id,
        }
        if getattr(args, "proactive_turn", False):
            metadata_extra.update({
                "recording_mode": "proactive_turn",
                "turn_direction": args.turn_direction,
            })
        if start_verification is not None:
            start = args.registered_start_record
            configuration = {
                "map": map_name,
                "map_sha256": args.map_sha256,
                "registered_start_bsp_pin": start.get("map_bsp_sha256"),
                "start_config_sha256": start["config_sha256"],
                "start_id": start["id"],
                "position": start["position"],
                "angles": start["angles"],
            }
            configuration_fingerprint = hashlib.sha256(
                json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            metadata_extra = {
                **(metadata_extra or {}),
                "source": (
                    "named_start_validation"
                    if setup_check_seconds is not None
                    else "human_demonstration"
                ),
                "action_owner": (
                    "none" if setup_check_seconds is not None else "human"
                ),
                "dataset_role": (
                    "diagnostic_only"
                    if setup_check_seconds is not None
                    else "development_pending"
                ),
                "training_approved": False,
                "collection_session_id": session_id,
                "map_file": args.map_file_resolved,
                "map_sha256": args.map_sha256,
                "registered_start_bsp_pin": start.get("map_bsp_sha256"),
                "registered_start_bsp_pin_status": (
                    "matched" if start.get("map_bsp_sha256") else "unbound"
                ),
                "registered_start": start_verification,
                "configuration_fingerprint": configuration_fingerprint,
                "capture_config": {
                    "fps": args.fps,
                    "width": args.width,
                    "height": args.height,
                    "crf": args.crf,
                    "output": args.output,
                    "camera_sampling": "ordered",
                },
            }
        if getattr(args,'oracle_source',False):
            from expert_action_replay import source_metadata,read_pose,verify_pose,wait_idle_frames
            metadata_extra=source_metadata(controller,recorder.tracker,map_name,args.oracle_map_file,args.oracle_checkpoint,recorder.camera)
        puzzle_events = [] if getattr(args, "log_puzzle_progress", False) else None
        if puzzle_events is not None:
            metadata_extra = {**(metadata_extra or {}), "puzzle_events": puzzle_events}
        if args.skill_focus is not None:
            metadata_extra = {
                **(metadata_extra or {}),
                "collection_focus": args.skill_focus,
                "capture_validity_scope": "focused_segment_integrity_only",
            }
        if getattr(args, "ordered_camera_frames", False):
            metadata_extra = {**(metadata_extra or {}), "camera_sampling": "ordered"}
        recorder.start_recording(map_name=map_name, metadata_extra=metadata_extra)
        if getattr(args,'oracle_source',False):
            print('ORACLE WAIT: keep all controls released for 3 seconds.',flush=True)
            time.sleep(3.)
            wait_idle_frames(recorder)
            verify_pose(metadata_extra['oracle']['initial_pose'],read_pose(controller))
            print('ORACLE GO: demonstrate the route through the exit. Do not pause.',flush=True)
        oracle_options={'reject_new_chamber':True,'require_focus':True} if getattr(args,'oracle_source',False) else {}
        duration = (
            setup_check_seconds
            if setup_check_seconds is not None
            else args.duration
        )
        if setup_check_seconds is not None:
            print(
                f"Recording {duration:g} seconds of setup validation; "
                "keep gameplay controls released. This capture is diagnostic-only."
            )
        outcome = wait_for_terminal_event(
            controller,
            event_stream,
            duration,
            recorder=recorder,
            puzzle_events=puzzle_events,
            allow_skill_segment_stop=args.skill_focus is not None,
            **oracle_options,
        )
        terminal_outcome = outcome
        finalized_outcome = recorder.stop_recording(outcome)
        if finalized_outcome == "invalid":
            outcome = finalized_outcome
        if setup_check_seconds is not None:
            progress.attempts += 1
            print(
                f"Named-start setup check finished with outcome {outcome}; "
                "it is diagnostic-only and cannot enter training."
            )
            return
        if getattr(args,'oracle_source',False):
            if finalized_outcome == "invalid":
                progress.attempts += 1
                print("Oracle recording invalidated; it was not finalized as a source episode.")
                return
            from expert_action_replay import finalize_source
            finalize_source(recorder.ep_dir,outcome)
            progress.attempts+=1
            progress.successes+=int(outcome=='goal_reached')
            print(f'Oracle source saved for review: {recorder.ep_dir}',flush=True)
            return
        progress.attempts += 1
        if terminal_outcome == "interrupted" or finalized_outcome == "invalid":
            return
        if outcome == "goal_reached":
            progress.successes += 1
            progress.successes_by_map[map_name] += 1
            map_index = (map_index + 1) % len(args.map_names)

        map_target = f"/{args.episodes}" if args.episodes else ""
        total_target = f"/{args.episodes * len(args.map_names)}" if args.episodes else ""
        attempt_word = "attempt" if progress.attempts == 1 else "attempts"
        print(
            f"{map_name}: {progress.successes_by_map[map_name]}{map_target} successful; "
            f"overall: {progress.successes}{total_target} "
            f"({progress.attempts} {attempt_word}; last outcome: {outcome})."
        )
        if args.episodes and all(
            count >= args.episodes for count in progress.successes_by_map.values()
        ):
            print("Success target reached. Returning Portal 2 to the main menu.")
            return

        if args.max_attempts is not None and progress.attempts >= args.max_attempts:
            print(
                f"Attempt cap reached ({progress.attempts}/{args.max_attempts}). "
                "Returning Portal 2 to the main menu."
            )
            return

        delay_unit = "second" if args.restart_delay == 1 else "seconds"
        print(f"Restarting the chamber in {args.restart_delay:g} {delay_unit}...")
        time.sleep(args.restart_delay)


def main() -> None:
    args = parse_args()
    validate_args(args)

    if os.geteuid() == 0 and os.environ.get("SUDO_USER"):
        raise RuntimeError(
            "Do not run this recorder with sudo. Root cannot normally access "
            "your Wayland capture session. Run ./install_dependencies.sh "
            "--permissions, log out and back in, then run it as your desktop user."
        )

    controller = Portal2Controller(args.port)
    recorder = None
    tracker_started = False
    camera_started = False
    progress = RecordingProgress()
    signal_handlers = GameplaySignalHandlers()
    event_stream = EpisodeEventStream()
    try:
        signal_handlers.install()
        # Constructing the recorder validates input-device access before
        # launching a game that the process would be unable to record. Keep
        # construction and process preflight inside cleanup scope as either can
        # fail before an episode exists.
        recorder = EpisodeRecorder(
            fps=args.fps,
            width=args.width,
            height=args.height,
            video_crf=args.crf,
            controller=controller,
            output_name=args.output,
            mouse_device=args.mouse_device,
            episodes_root=args.episodes_root,
            start_enabled=args.proactive_turn,
        )
        recorder.ordered_camera_frames = args.ordered_camera_frames
        if not is_game_running():
            if args.no_launch:
                raise RuntimeError("Portal 2 is not running")
            if not launch_game(args.port):
                raise RuntimeError(
                    f"Portal 2 netconsole did not become ready on port {args.port}"
                )
        else:
            print("Portal 2 is already running.")
        connect_controller(controller)
        recorder.tracker.start()
        tracker_started = True
        recorder.camera.start()
        camera_started = True
        wait_for_camera(recorder)

        print(
            f"Capture ready: {args.width}x{args.height} at {args.fps} FPS, audio disabled."
        )
        print(f"Capture output: {recorder.camera.output_name or 'wf-recorder default'}")
        print(
            "During recording: Esc pauses/resumes; K ends the current capture. "
            "With --skill-focus it saves an integrity-checked skill segment and "
            "continues within the attempt cap; otherwise K marks it interrupted. "
            "Ctrl+C stops the session."
        )
        if args.proactive_turn:
            print("Proactive-turn mode: position before the turn, then press physical P to begin capture.")
        print(
            f"Alt-tab to Portal 2 now. The first map load starts in {args.focus_delay:g} seconds."
        )
        time.sleep(args.focus_delay)

        record_episodes(recorder, controller, event_stream, args, progress)
    except KeyboardInterrupt:
        print("\nStopping after Ctrl+C.")
        if recorder.recording:
            recorder.stop_recording("interrupted")
    finally:
        signal_handlers.begin_cleanup()
        cleanup = run_cleanup_steps([
            (
                "finalize_recording",
                lambda: recorder.stop_recording("interrupted")
                if recorder is not None and recorder.recording else None,
            ),
            (
                "stop_tracker",
                recorder.tracker.stop
                if recorder is not None and tracker_started else lambda: None,
            ),
            (
                "stop_camera",
                recorder.camera.stop
                if recorder is not None and camera_started else lambda: None,
            ),
            ("release_and_return_to_menu", lambda: cleanup_live_controller(controller)),
            ("restore_signal_handlers", signal_handlers.restore),
        ])
        try:
            cleanup_path = write_cleanup_record(args.episodes_root, cleanup)
            print(f"Cleanup result saved to: {cleanup_path}")
        except Exception as error:
            print(
                f"Could not save cleanup result: {type(error).__name__}: {error}",
                file=sys.stderr,
                flush=True,
            )
        for name, result in cleanup.items():
            nested = result.get("result")
            if result["status"] == "failed" or (
                isinstance(nested, dict) and nested.get("status") == "failed"
            ):
                print(f"Recorder cleanup failed at {name}: {result}", file=sys.stderr, flush=True)
        print(
            f"Recorder stopped after {progress.successes} successful episode(s) "
            f"in {progress.attempts} completed attempt(s)."
        )


if __name__ == "__main__":
    main()
