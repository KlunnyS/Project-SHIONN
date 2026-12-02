"""Single-attempt human recording sessions, isolated from training data."""

from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import time
import uuid

from . import __version__
from .capture import camera_for
from .chambers import check, registry
from .config import find_portal
from .episode_events import EpisodeEventStream
from .input_timing_trace import InputTimingTrace
from .recorder import EpisodeRecorder
from .recording_events import (
    load_map_and_wait_for_ready, read_events, wait_for_camera, wait_for_proactive_start,
    wait_for_terminal_event,
)
from .registered_starts import SetupEventGuard, console_query, load_start, restore_start
from .storage import data_root, sha256, write_json
from .validation import MEDIA, validate
from .wrapper import Portal2Controller


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def register_start(args):
    if args.map not in registry():
        raise ValueError("Unknown chamber")
    path = args.start_config.expanduser()
    if path.exists():
        config = json.loads(path.read_text())
        if config.get("schema") != "shionn_registered_starts_v1":
            raise ValueError("Invalid registered start file")
    else:
        config = {"schema": "shionn_registered_starts_v1", "starts": []}
    name = args.id or uuid.uuid4().hex[:12]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or any(row["id"] == name for row in config["starts"]):
        raise ValueError("Invalid or duplicate start ID")
    if not all(math.isfinite(x) for x in (*args.position, *args.angles)) or not all(
        math.isfinite(x) and x > 0 for x in (args.position_tolerance, args.angle_tolerance)
    ):
        raise ValueError("Pose coordinates must be finite and tolerances must be positive")
    config["starts"].append({
        "id": name, "map": args.map, "position": args.position, "angles": args.angles,
        "position_tolerance_units": args.position_tolerance,
        "angle_tolerance_degrees": args.angle_tolerance, "description": args.description,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, config)
    return name


def record(args):
    if os.environ.get("SUDO_USER"):
        raise ValueError("Run as your desktop user with readable physical input devices")
    chamber = registry()[args.map]
    if args.task not in chamber["tasks"] or (args.task == "goal") != bool(args.goal):
        raise ValueError("This chamber does not support the selected task or goal")
    duration = chamber["duration_seconds"] if args.duration is None else args.duration
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(args.focus_delay) or args.focus_delay < 0:
        raise ValueError("Duration must be positive and focus delay must be nonnegative")
    if not 1 <= args.port <= 65535 or any(value <= 0 or value % 2 for value in (args.width, args.height)):
        raise ValueError("Use a valid port and positive even capture dimensions")
    game = find_portal(args.portal2)
    installed = check(game, chamber)
    incomplete = [path for path, detail in installed.items() if detail["status"] != "verified"]
    if incomplete:
        raise ValueError("Verify chamber assets before recording: " + ", ".join(incomplete))
    start = load_start(args.start_config, args.start, args.map) if args.start else None
    backend, camera = camera_for(args.backend, args.output, args.display, args.pipewire_node, args.width, args.height)
    controller = Portal2Controller(args.port, log_file=None)
    session_id = args.collection_session_id or uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", session_id):
        raise ValueError("Collection session ID must use 1–128 letters, digits, dot, underscore or hyphen")
    session = (args.sessions_root or data_root() / "sessions").expanduser().resolve() / session_id
    session.mkdir(parents=True, exist_ok=True)
    manifest_path = session / "session.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("schema") != "shionn_recorder_session_v1"
                or manifest.get("session_id") != session_id
                or manifest.get("recorder_version") != __version__
                or manifest.get("recording_mode") != args.task):
            raise ValueError("Collection session ID already belongs to an incompatible session; use a new ID")
        maps = manifest.get("maps", [manifest.get("map")])
        if not isinstance(maps, list) or not all(isinstance(item, str) for item in maps):
            raise ValueError("Collection session map list is malformed")
    else:
        maps = []
        manifest = {"schema": "shionn_recorder_session_v1", "session_id": session_id,
                    "collection_session_id": session_id, "map": args.map,
                    "recording_mode": args.task, "recorder_version": __version__,
                    "created_utc": utc_now(), "maps": maps}
    if args.map not in maps:
        maps.append(args.map)
    manifest["maps"] = maps
    manifest["last_updated_utc"] = utc_now()
    write_json(manifest_path, manifest)

    with ExitStack() as cleanup:
        cleanup.callback(controller.disconnect)
        if not controller.connect():
            raise RuntimeError(f"Open Portal 2 with Steam launch option -netconport {args.port}")
        recorder = EpisodeRecorder(
            width=args.width, height=args.height, camera=camera, controller=controller,
            episodes_root=session, mouse_device=args.mouse_device, keyboard_device=args.keyboard_device,
            start_enabled=args.task == "recovery",
        )
        recorder.ordered_camera_frames = args.camera_sampling == "ordered"
        recorder.strict_no_pause = True
        recorder.defer_publication = True
        devices = {"keyboards": recorder.kbds, "pointers": recorder.mice}
        for device in {device.path: device for group in devices.values() for device in group}.values():
            cleanup.callback(device.close)
        cleanup.callback(recorder.tracker.stop)
        recorder.tracker.start()
        cleanup.callback(camera.stop)
        camera.start()
        wait_for_camera(recorder)
        print(f"Focus Portal 2 now. Loading {args.map} in {args.focus_delay:g} seconds.", flush=True)
        time.sleep(args.focus_delay)
        events = EpisodeEventStream()
        ready = load_map_and_wait_for_ready(controller, events, args.map, 60)
        observed = [dict(name=ready.name, value=ready.value, received_monotonic=time.monotonic())]
        if read_events(controller, events):
            raise RuntimeError("Chamber emitted additional events before recording started")
        pose = None
        if start or args.task == "recovery":
            guard = SetupEventGuard(wait_for_ready=False)
            controller._setup_event_guard = guard
            controller._reject_setup_terminals = True
            controller.console_observer = guard.feed
            try:
                if args.task == "recovery":
                    response = console_query(
                        controller, 'script Entities.FindByName(null,"shionn_event_script").'
                        'GetScriptScope().DisableTimeoutForRecovery()',
                    )
                    if not any(line.strip() == "EVT|timeout_disabled|1" for line in response.splitlines()):
                        raise RuntimeError("Chamber did not acknowledge recovery timeout suppression")
                if start:
                    pose = restore_start(controller, start)
                guard.check()
            finally:
                controller.console_observer = None
                controller._reject_setup_terminals = False

        if args.task == "recovery" and wait_for_proactive_start(recorder, controller, events) != "start":
            raise RuntimeError("Recovery recording did not start")
        if read_events(controller, events):
            raise RuntimeError("Unexpected chamber event before recording started. Reload and try again.")
        return capture_episode(args, recorder, events, observed, session, manifest, installed, pose, backend, duration)


def capture_episode(args, recorder, stream, events, session, manifest, installed, pose, backend, duration):
    meta = {
        **{key: value for key, value in manifest.items() if key != "schema"},
        "map": args.map,
        "schema": "shionn_recorder_episode_v1",
        "collection_session_id": manifest["session_id"],
        "skill_focus": args.skill_focus,
        "capture_config": {"backend": backend, "source": recorder.camera.output_name,
                           "width": recorder.width, "height": recorder.height,
                           "fps": recorder.fps, "crf": recorder.video_crf, "duration_limit_seconds": duration},
        "camera_sampling": args.camera_sampling,
        "input_owner": "human_physical_evdev",
        "input_devices": {
            "keyboards": [{"path": device.path, "name": device.name} for device in recorder.kbds],
            "pointers": [{"path": device.path, "name": device.name} for device in recorder.mice],
        },
        "training_approved": False,
        "installed_assets_sha256": {path: detail["sha256"] for path, detail in installed.items()},
        "asset_verification": {path: detail["verification"] for path, detail in installed.items()},
        "goal": args.goal,
        "registered_start": pose,
        "puzzle_events": [],
        "waypoint_events": [],
    }
    with TemporaryDirectory(prefix=".timing-", dir=session) as timing_dir:
        trace = InputTimingTrace(Path(timing_dir) / "input_timing.json") if args.input_timing else None
        recorder.tracker.timing_trace = trace
        outcome = "capture_error"
        return_value = None
        try:
            recorder.tracker.get_snapshot_and_reset()
            meta.update(started_utc=utc_now(), started_monotonic=time.monotonic())
            recorder.start_recording(map_name=args.map, metadata_extra=meta)
            outcome = wait_for_terminal_event(
                recorder.controller, stream, duration, recorder=recorder,
                reject_new_chamber=True, requested_waypoint=args.goal,
                waypoint_events=meta["waypoint_events"], puzzle_events=meta["puzzle_events"],
                all_events=events,
            )
        except KeyboardInterrupt:
            outcome = "interrupted"
        except (OSError, RuntimeError, ValueError) as error:
            recorder._mark_capture_failure(str(error))
            if not recorder.ep_dir:
                raise
        finally:
            finalized = False
            try:
                if recorder.recording:
                    recorder.stop_recording(outcome)
                    finalized = True
                elif recorder.ep_dir and Path(recorder.ep_dir).is_dir():
                    if recorder.csv_file and not recorder.csv_file.closed:
                        recorder.csv_file.close()
                    if recorder.video_writer:
                        try:
                            recorder.video_writer.release()
                        except (OSError, RuntimeError) as error:
                            recorder._mark_capture_failure(str(error))
                    recorder._capture_metadata.update(
                        capture_status="invalid", capture_valid=False, capture_outcome=outcome,
                        capture_failure_reason=recorder.capture_failure_reason or "Recorder initialization interrupted",
                    )
                    recorder._write_capture_metadata()
                    finalized = True
            finally:
                recorder.tracker.timing_trace = None
                if trace:
                    trace.record("recording_finished", outcome=outcome)
                    trace.close()
                if finalized:
                    return_value = finalize(recorder, outcome, events, session, trace)
        return return_value


def finalize(recorder, outcome, events, session, trace):
    episode = Path(recorder.ep_dir)
    if not events or events[-1]["name"] not in ("goal_reached", "episode_failed", "waypoint_reached"):
        events.append({"name": "local_terminal", "value": outcome, "received_monotonic": time.monotonic()})
    write_json(episode / "events.json", events)
    if trace:
        trace.path.replace(episode / trace.path.name)
    hashes = {name: sha256(episode / name) for name in (*MEDIA, "events.json", "input_timing.json") if (episode / name).is_file()}
    metadata = json.loads((episode / "metadata.json").read_text())
    metadata.update(episode_id=episode.name, ended_utc=utc_now(), ended_monotonic=time.monotonic(), files_sha256=hashes)
    write_json(episode / "metadata.json", metadata)
    report = validate(episode)
    write_json(episode / "validation.json", report)
    if not report["valid"]:
        metadata.update(capture_valid=False, capture_status="invalid", capture_failure_reason="; ".join(report["errors"]))
        write_json(episode / "metadata.json", metadata)
    bucket = re.sub(r"[^a-zA-Z0-9_-]+", "_", outcome).strip("_") or "unknown"
    destination = session / (bucket if report["valid"] else "invalid")
    destination.mkdir(exist_ok=True)
    target = destination / episode.name
    episode.rename(target)
    return {"episode": str(target), "outcome": outcome, "validation": report}
