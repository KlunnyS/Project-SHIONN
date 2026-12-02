"""Check original SHIONN capture files without rewriting action labels."""

import csv
from fractions import Fraction
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess

from .storage import sha256

MEDIA = ("video.mp4", "actions.csv")
EPISODE_FILES = (*MEDIA, "metadata.json", "events.json")
KEYS = ("move_w", "move_a", "move_s", "move_d", "jump", "crouch", "use", "fire_left", "fire_right")


def finite(value) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite timestamp")
    return number


def check_actions(path: Path, *, bounds=None) -> int:
    previous = None
    count = 0
    with path.open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            try:
                if int(row["frame_idx"]) != index or any(row[key] not in ("0", "1") for key in KEYS):
                    raise ValueError("Invalid frame index or key state")
                for axis in ("mouse_dx", "mouse_dy"):
                    int(row[axis])
                finite(row["timestamp"])
                frame_id = int(row["frame_id"])
                received = finite(row["frame_received_monotonic"])
                sampled = finite(row["frame_sampled_monotonic"])
                started = finite(row["input_snapshot_started_monotonic"])
                finished = finite(row["input_snapshot_finished_monotonic"])
                age = finite(row["frame_age_seconds"])
                discard = int(row["input_discard_count"])
                if not 0 <= age <= 2.5 / 24 or abs(sampled - received - age) > 1e-6:
                    raise ValueError("Stale or inconsistent frame receipt timestamp")
                if not 0 <= started <= finished <= sampled or not 0 <= received or frame_id < 0 or discard < 0:
                    raise ValueError("Invalid input brackets or frame receipt")
                if bounds is not None and not bounds[0] <= started <= sampled <= bounds[1]:
                    raise ValueError("Capture sample outside episode boundaries")
                if discard != 0:
                    raise ValueError("Input discarded within strict capture")
                if row["frame_reused"] not in ("", "False"):
                    raise ValueError("Reused frame")
                if previous is not None:
                    last_id, last_sample, last_receipt = previous
                    if frame_id != last_id + 1 or started < last_sample or received <= last_receipt:
                        raise ValueError("Skipped, reused or out-of-order frame")
                    if sampled - last_sample > 2.5 / 24 or received - last_receipt > 2.5 / 24:
                        raise ValueError("Capture cadence gap exceeds 2.5 frame periods")
                previous = frame_id, sampled, received
                count += 1
            except (KeyError, ValueError, TypeError) as error:
                raise ValueError(f"Action row {index}: {error}") from error
    if not count:
        raise ValueError("No action frames")
    return count


def video_details(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v",
         "-count_frames", "-show_entries", "stream=nb_read_frames,avg_frame_rate,width,height",
         "-of", "json", str(path.resolve())],
        capture_output=True, text=True, check=True, timeout=120,
    )
    if result.stderr.strip():
        raise ValueError(f"Video decode reported errors: {result.stderr.strip()}")
    streams = json.loads(result.stdout)["streams"]
    if len(streams) != 1:
        raise ValueError("Expected exactly one video stream")
    stream = streams[0]
    if Fraction(stream["avg_frame_rate"]) != 24:
        raise ValueError("Video rate differs from the strict 24 Hz contract")
    return stream


def registry_events(map_name):
    from .chambers import registry
    return registry()[map_name]["events"]


def check_events(episode: Path, meta: dict) -> None:
    events = json.loads((episode / "events.json").read_text())
    start, end = (finite(meta[field]) for field in ("started_monotonic", "ended_monotonic"))
    if start >= end or not events or events[0]["name"] != "chamber_ready" or finite(events[0]["received_monotonic"]) > start:
        raise ValueError("Invalid episode boundaries or missing chamber-ready event")
    allowed = set(registry_events(meta["map"])) | {"local_terminal"}
    previous = 0.0
    picked_up = button_active = False
    for index, event in enumerate(events):
        received = finite(event["received_monotonic"])
        if received < previous or received > end or (index > 0 and received < start):
            raise ValueError("Event timestamp outside episode boundaries")
        previous = received
        name, value = event["name"], event["value"]
        if name not in allowed or (name == "chamber_ready" and index != 0):
            raise ValueError(f"Unexpected event {name}")
        if name == "puzzle_progress":
            if value == "cube_picked_up":
                picked_up = True
            elif value == "button_activated" and picked_up and not button_active:
                button_active = True
            elif value == "button_released" and button_active:
                button_active = False
            else:
                raise ValueError(f"Unexpected puzzle event sequence at {value}")
        if name in ("goal_reached", "episode_failed", "waypoint_reached", "local_terminal") and index != len(events) - 1:
            raise ValueError("Events recorded after terminal signal")
    terminal = events[-1]
    outcome = meta["capture_outcome"]
    if terminal["name"] == "waypoint_reached":
        expected = "waypoint_reached" if terminal["value"] == meta["goal"] else "wrong_waypoint"
        if terminal["value"] not in ("A", "B") or outcome != expected:
            raise ValueError("Waypoint terminal disagrees with selected goal")
    elif terminal["name"] == "goal_reached":
        expected = "wrong_destination" if meta["recording_mode"] == "goal" else "goal_reached"
        if outcome != expected:
            raise ValueError("Goal terminal disagrees with outcome")
        if meta["map"] == "shionn_cube_button_v1" and not button_active:
            raise ValueError("Successful puzzle requires pickup and sustained button activation")
    elif terminal["name"] == "episode_failed":
        from .episode_events import EpisodeEvent, event_outcome
        if outcome != event_outcome(EpisodeEvent("episode_failed", terminal["value"])):
            raise ValueError("Failure terminal disagrees with outcome")
    elif terminal["name"] != "local_terminal" or terminal["value"] != outcome or outcome != "timeout":
        raise ValueError("Missing or inconsistent terminal event")


def check_provenance(episode: Path, meta: dict) -> None:
    from .chambers import HASH, registry

    chamber = registry().get(meta.get("map"))
    if chamber is None or meta.get("recording_mode") not in chamber["tasks"]:
        raise ValueError("Unknown map or unsupported recording task")
    if meta["recording_mode"] == "goal" and meta.get("goal") not in ("A", "B"):
        raise ValueError("Missing selected goal")
    if not meta.get("recorder_version") or not meta.get("session_id") or meta.get("episode_id") != episode.name:
        raise ValueError("Missing recorder, session or episode identity")
    config = meta["capture_config"]
    if config["backend"] not in ("wayland", "x11", "pipewire") or config["fps"] != 24 or any(
        type(config[key]) is not int or config[key] <= 0 for key in ("width", "height")
    ):
        raise ValueError("Invalid capture configuration")
    times = [datetime.fromisoformat(meta[field]) for field in ("started_utc", "ended_utc")]
    if any(value.tzinfo is None for value in times) or times[1] < times[0]:
        raise ValueError("Invalid wall-clock episode timestamps")
    if meta.get("training_approved") is not False or meta.get("input_owner") != "human_physical_evdev":
        raise ValueError("Missing physical input ownership")
    devices = meta["input_devices"]
    if any(not devices.get(kind) or not all(
        device["path"].startswith("/dev/input/event") and device["name"] for device in devices[kind]
    ) for kind in ("keyboards", "pointers")):
        raise ValueError("Missing input device provenance")
    assets = meta["installed_assets_sha256"]
    verification = meta.get("asset_verification", {})
    if set(assets) != {asset["path"] for asset in chamber["assets"]} or any(
        not isinstance(value, str) or not HASH.fullmatch(value) for value in assets.values()
    ) or any(
        assets[asset["path"]] not in (asset["sha256"], *asset.get("compatible_sha256", []))
        and not (asset["path"].endswith(".bsp") and verification.get(asset["path"]) == "local_manifest")
        for asset in chamber["assets"]
    ):
        raise ValueError("Missing or incompatible chamber asset hashes")
    hashes = meta["files_sha256"]
    names = {*MEDIA, "events.json"}
    if (episode / "input_timing.json").is_file():
        names.add("input_timing.json")
    if set(hashes) != names or any(sha256(episode / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Episode file checksum mismatch")


def validate(episode: Path) -> dict:
    errors = []
    warnings = []
    count = 0
    try:
        meta = json.loads((episode / "metadata.json").read_text())
        if meta.get("capture_status") != "complete" or meta.get("capture_valid") is not True:
            errors.append(f"Recorder rejected capture: {meta.get('capture_failure_reason') or 'incomplete'}")
        if meta.get("dataset_role") == "diagnostic_only":
            errors.append("Timing diagnostic excluded from strict demonstration validation")
        config = meta.get("capture_config")
        if meta.get("schema") == "shionn_recorder_episode_v1":
            for check in (check_provenance, check_events):
                try:
                    check(episode, meta)
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                    errors.append(str(error))
        else:
            warnings.append("Original capture lacks standalone provenance or event contract")
            errors.append("Strict standalone provenance cannot be verified for this historical episode")
        bounds = None
        if meta.get("schema") == "shionn_recorder_episode_v1":
            bounds = tuple(finite(meta[field]) for field in ("started_monotonic", "ended_monotonic"))
        count = check_actions(episode / "actions.csv", bounds=bounds)
        if meta.get("map") == "shionn_cube_button_v1" and meta.get("capture_outcome") == "goal_reached":
            with (episode / "actions.csv").open(newline="") as handle:
                if not any(row["use"] == "1" for row in csv.DictReader(handle)):
                    errors.append("Successful puzzle capture has no recorded use action")
        video = video_details(episode / "video.mp4")
        if count != int(video["nb_read_frames"]):
            errors.append("Video and action frame counts differ")
        if config and (config["fps"] != 24 or any(config[key] != video[key] for key in ("width", "height"))):
            errors.append("Video differs from declared capture configuration")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError, subprocess.SubprocessError) as error:
        errors.append(str(error))
    return {"schema": "shionn_validation_v1", "valid": not errors, "frames": count,
            "errors": errors, "warnings": warnings}


def validate_session(session: Path) -> dict:
    try:
        manifest = json.loads((session / "session.json").read_text())
        if manifest["schema"] != "shionn_recorder_session_v1" or not manifest.get("session_id"):
            raise ValueError("Invalid session manifest")
        session_maps = manifest.get("maps", [manifest.get("map")])
        if not isinstance(session_maps, list) or not all(isinstance(name, str) for name in session_maps):
            raise ValueError("Invalid session map list")
        reports = {}
        for episode in sorted(session.glob("*/episode_*")):
            if not episode.is_dir():
                continue
            report = validate(episode)
            try:
                meta = json.loads((episode / "metadata.json").read_text())
                if any(meta.get(key) != manifest.get(key) for key in ("session_id", "recording_mode", "recorder_version")):
                    raise ValueError("Episode belongs to another session")
                if meta.get("map") not in session_maps:
                    raise ValueError("Episode map is not registered in this session")
                if (manifest.get("collection_session_id") is not None
                        and meta.get("collection_session_id") != manifest["collection_session_id"]):
                    raise ValueError("Episode collection session ID differs from session manifest")
                if episode.parent.name in (".in_progress", "invalid"):
                    raise ValueError("Episode is in progress or quarantined")
            except (OSError, ValueError, AttributeError) as error:
                report["errors"].append(str(error))
                report["valid"] = False
            reports[str(episode.relative_to(session))] = report
        return {"valid": bool(reports) and all(report["valid"] for report in reports.values()),
                "episodes": reports, "errors": [] if reports else ["No episodes found"]}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"valid": False, "episodes": {}, "errors": [str(error)]}
