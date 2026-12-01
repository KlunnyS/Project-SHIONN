"""Instrumented recording orchestration extracted from SHIONN."""
from __future__ import annotations

import re
import time

from .episode_events import EpisodeEvent, EpisodeEventStream, event_outcome
from .recorder import EpisodeRecorder
from .wrapper import Portal2Controller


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
            message = "Capture process exited before producing a frame"
            if detail:
                message += f":\n{detail}"
            raise RuntimeError(message)
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "No frames received; check permissions and the selected display or capture source"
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
) -> EpisodeEvent:
    # Discard any terminal output queued by the previous map before waiting for
    # this map's chamber-ready event.
    controller.read_console(print_to_terminal=False)
    controller.event_buffer.clear()
    event_stream.clear()
    if not controller.send_command(f"map {map_name}"):
        raise RuntimeError("Could not send map command to Portal 2")
    print(f"Loading map '{map_name}' and waiting for EVT|chamber_ready...")

    deadline = time.monotonic() + timeout
    map_started = False
    console_tail = ""
    map_marker = re.compile(r"\bHost_NewGame on map " + re.escape(map_name) + r"\s*$")
    while time.monotonic() < deadline:
        chunk = controller.read_console(print_to_terminal=False)
        lines = (console_tail + chunk).splitlines(keepends=True)
        console_tail = ""
        if lines and not lines[-1].endswith(("\r", "\n")):
            console_tail = lines.pop()[-65536:]
        for index, line in enumerate(lines):
            if not map_started:
                map_started = bool(map_marker.search(line))
                continue
            event_stream.feed(line)
            while (event := event_stream.pop()) is not None:
                if event.name == "chamber_ready":
                    event_stream.feed("".join(lines[index + 1:]) + console_tail)
                    print("Chamber ready.")
                    return event
        time.sleep(0.05)
    raise RuntimeError(
        f"Map '{map_name}' did not confirm a map load and EVT|chamber_ready within {timeout:g} seconds"
    )


def wait_for_terminal_event(
    controller: Portal2Controller,
    event_stream: EpisodeEventStream,
    duration: float,
    recorder: EpisodeRecorder | None = None,
    reject_new_chamber: bool = False,
    requested_waypoint: str | None = None,
    waypoint_events: list | None = None,
    puzzle_events: list | None = None,
    all_events: list | None = None,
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
        now = time.monotonic()
        if remaining_duration is not None and (recorder is None or not recorder.paused):
            remaining_duration -= now - previous_tick
        previous_tick = now

        if recorder is not None:
            for control in recorder.tracker.pop_control_events():
                if control == "stop":
                    print("K pressed; ending recording session.")
                    return "interrupted"
                if control == "restart":
                    print("R pressed; restarting this chamber's model attempt.")
                    return "restart_requested"
                if control == "pause":
                    if getattr(recorder, "strict_no_pause", False):
                        return "interrupted"
                    recorder.toggle_pause()

        for event in read_events(controller, event_stream):
            if all_events is not None:
                all_events.append(dict(name=event.name, value=event.value, received_monotonic=time.monotonic()))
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
    timeout: float = 60.0,
) -> str:
    """Wait for the operator to position before the turn and press physical P."""
    print(
        "Position Portal 2 at the chosen recovery state. "
        "No data is being recorded yet; press P to start the recovery clip."
    )
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if recorder.camera.capture_error:
            return "capture_error"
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
                print("Esc has no effect before a recovery clip starts.")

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
    return "start_timeout"
