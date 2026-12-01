"""Run and score a bounded, fingerprinted SHIONN calibration batch."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from score_puzzle_attempt import score
from scripts.diagnostics.score_placement import score_placement
from gameplay_cleanup import read_cleanup_record, return_game_to_main_menu


ROOT = Path(__file__).resolve().parent
DEFAULT_BUNDLE = ROOT / "docs/local/full-puzzle-early-floor-nov23"
SESSION_ROOT = ROOT / "docs/local/calibration-sessions"
PORT = 8020
STEAM_START_TIMEOUT = 240
INVALID_STOPS = {
    "approach_stale_capture", "approach_stale_action", "error",
    "escape_key", "focus_guard_restore_failed", "focus_guard_violation",
    "keyboard_interrupt", "mouse_capture_failed", "restart_requested", "session_stop",
}


def netconsole_ready():
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=0.4):
            return True
    except OSError:
        return False


def verify_bundle(bundle):
    return subprocess.run(
        [sys.executable, "-m", "scripts.diagnostics.verify_teacher_bundle", "--bundle", str(bundle)],
        cwd=ROOT, timeout=20, check=False, capture_output=True, text=True,
    ).returncode == 0


def desktop_monitors():
    result = subprocess.run(["hyprctl", "-j", "monitors"], timeout=5, capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        try:
            return json.loads(result.stdout)
        except ValueError:
            pass
    # An agent shell can outlive a desktop login and inherit stale socket
    # identifiers. Select the current session only when it is unambiguous.
    instances = subprocess.run(
        ["hyprctl", "-j", "instances"], timeout=5, capture_output=True, text=True,
    )
    if instances.returncode or not instances.stdout.strip():
        return None
    try:
        sessions = json.loads(instances.stdout)
    except ValueError:
        return None
    if len(sessions) != 1:
        return None
    session = sessions[0]
    os.environ["HYPRLAND_INSTANCE_SIGNATURE"] = session["instance"]
    os.environ["WAYLAND_DISPLAY"] = session["wl_socket"]
    result = subprocess.run(["hyprctl", "-j", "monitors"], timeout=5, capture_output=True, text=True)
    return json.loads(result.stdout) if result.returncode == 0 and result.stdout.strip() else None


def readiness(bundle):
    problems = []
    if not verify_bundle(bundle):
        problems.append("Frozen wrapper verification failed")
    monitors = desktop_monitors()
    if monitors is None:
        problems.append("Hyprland compositor socket is unavailable to this process")
    elif not any(monitor["name"] == "DP-1" for monitor in monitors):
        problems.append("Expected capture output DP-1 is unavailable")
    if not os.access("/dev/uinput", os.W_OK):
        problems.append("/dev/uinput is unavailable or unwritable")
    if not any(os.access(device, os.R_OK) for device in Path("/dev/input").glob("event*")):
        problems.append("No readable physical input devices for emergency stop and preflight")
    if not os.access(ROOT / "model_attempts", os.W_OK):
        problems.append("model_attempts is not writable")
    return problems


@contextmanager
def desktop_lock():
    SESSION_ROOT.mkdir(parents=True, exist_ok=True)
    with (SESSION_ROOT / ".desktop.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another SHIONN calibration owns the desktop") from error
        yield


def steam_environment():
    environment = os.environ.copy()
    display_keys = {"DISPLAY", "XAUTHORITY", "DBUS_SESSION_BUS_ADDRESS"}
    if display_keys - environment.keys():
        result = subprocess.run(
            ["systemctl", "--user", "show-environment"], timeout=5, capture_output=True, text=True,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                key, separator, value = line.partition("=")
                if separator and key in display_keys and value:
                    environment.setdefault(key, value)
    return environment


def ensure_game(allow_launch):
    if netconsole_ready():
        return
    if not allow_launch:
        raise RuntimeError("Portal 2 netconsole is unavailable on port 8020")
    # Steam manages the game independently of the calibration process.
    launcher = subprocess.Popen(
        ["steam", "-applaunch", "620", "-netconport", str(PORT)],
        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True, env=steam_environment(),
    )
    print("Waiting for Portal 2 and its network console...", flush=True)
    end = time.monotonic() + STEAM_START_TIMEOUT
    while time.monotonic() < end:
        if netconsole_ready():
            return
        if launcher.poll() not in (None, 0):
            raise RuntimeError("Steam launch failed")
        time.sleep(1)
    raise RuntimeError(f"Portal 2 did not make netconsole available within {STEAM_START_TIMEOUT} seconds")


def score_attempt(folder, manifest, execution_manifest=None, *, require_execution_manifest=False):
    try:
        if (folder / "configuration.sha256").read_bytes() != manifest:
            return {"path": str(folder), "valid": False, "reason": "fingerprint_mismatch"}
        execution_path = folder / "execution.sha256"
        if execution_manifest is not None:
            if not execution_path.is_file():
                if require_execution_manifest:
                    return {"path": str(folder), "valid": False,
                            "reason": "execution_fingerprint_missing"}
            elif execution_path.read_bytes() != execution_manifest:
                return {"path": str(folder), "valid": False,
                        "reason": "execution_fingerprint_mismatch"}
        elif require_execution_manifest:
            return {"path": str(folder), "valid": False,
                    "reason": "execution_fingerprint_not_supplied"}
        with (folder / "attempt.jsonl").open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    except (OSError, ValueError) as error:
        return {"path": str(folder), "valid": False, "reason": f"unreadable_attempt: {error}"}
    summary = rows[-1] if rows and rows[-1]["type"] == "summary" else {}
    last_tick = next((row for row in reversed(rows) if row["type"] == "tick"), {})
    stop_reason = summary.get("stop_reason", "missing_summary")
    if not summary:
        invalid = "missing_summary"
    elif stop_reason in INVALID_STOPS:
        invalid = stop_reason
    elif not last_tick:
        invalid = "no_action_ticks"
    elif summary.get("mouse_preflight") != "passed" or summary.get("input_ready") is not True:
        invalid = "input_not_verified"
    elif summary.get("focus_losses") != 0 or summary.get("telemetry", {}).get("cursor_exits") != 0:
        invalid = "focus_or_pointer_loss"
    elif summary.get("injection_failures") != 0:
        invalid = "input_injection_failed"
    else:
        invalid = None
    placement = score_placement(rows)
    full = score(rows)
    pickup = "cube_picked_up" in full["milestones"]
    settled_placement = bool(
        placement["release_tick"] and placement["visual_confirmation_tick"]
        and placement["button_active_at_end"] and not placement["button_deactivated_after_release"]
    )
    completed = settled_placement and full["mechanic_completed"]
    ticks = [row for row in rows if row["type"] == "tick"]
    policies = [(row.get("policy") or {}) for row in ticks]
    if completed:
        stage = "complete"
    elif placement["visual_confirmation_tick"] is not None:
        stage = "exit" if settled_placement else "placement_lost"
    elif placement["release_tick"] is not None:
        stage = "after_release"
    elif pickup:
        stage = "carry"
    elif any(policy.get("pickup_aim_active") for policy in policies):
        stage = "pickup"
    else:
        stage = "approach"
    edge_peaks = [
        row["tick"] for row, policy in zip(ticks, policies, strict=True)
        if (cube := policy.get("cube")) and cube.get("ring_area") == 0
        and (cube["y"] < 0.20 or cube["y"] > 0.86)
    ]
    return {
        "path": str(folder), "valid": invalid is None, "reason": invalid or stop_reason,
        "controller_stop": stop_reason,
        "elapsed_seconds": last_tick.get("elapsed_seconds"),
        "pickup": pickup, "placement": settled_placement, "full_completion": completed,
        "stage": stage if invalid is None else "infrastructure",
        "release_tick": placement["release_tick"],
        "placement_confirmed_tick": placement["visual_confirmation_tick"],
        "button_deactivated_after_release": placement["button_deactivated_after_release"],
        "unsupported_edge_peak_count": len(edge_peaks),
        "first_unsupported_edge_peak_tick": edge_peaks[0] if edge_peaks else None,
        "forward_updates_at_stop": (last_tick.get("policy") or {}).get("forward_ticks"),
        "exit_at_stop": (last_tick.get("policy") or {}).get("exit_check"),
    }


def attempt_path(transcript):
    options = set()
    for line in transcript.read_text(errors="replace").splitlines():
        value = Path(line.strip())
        if len(value.parts) == 2 and value.parts[0] == "model_attempts" and value.name.startswith("cube_"):
            options.add(value)
    return ROOT / options.pop() if len(options) == 1 else None


def run_attempt(bundle, session, index, manifest, execution_manifest):
    transcript = session / f"trial-{index:02d}.txt"
    with transcript.open("w") as output:
        child = subprocess.Popen(["fish", str(bundle / "run.fish")], cwd=ROOT, stdout=output,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = child.wait(timeout=180)
        except (KeyboardInterrupt, subprocess.TimeoutExpired) as error:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait(timeout=5)
            folder = attempt_path(transcript)
            return {"path": str(folder) if folder else None, "valid": False,
                    "reason": "interrupted" if isinstance(error, KeyboardInterrupt) else "runner_timeout",
                    "transcript": str(transcript)}
    folder = attempt_path(transcript)
    result = (score_attempt(folder, manifest, execution_manifest,
                            require_execution_manifest=True) if folder else
              {"valid": False, "reason": "missing_unique_attempt_path"})
    if status:
        if result["valid"]:
            result.update(valid=False, reason="wrapper_failed")
        result["wrapper_status"] = status
    return {**result, "transcript": str(transcript)}


def verified_attempt_cleanup(folder):
    """Return the attempt runner's menu evidence when its cleanup verified."""
    if folder is None:
        return None
    cleanup_record = read_cleanup_record(folder)
    if cleanup_record is not None:
        menu = cleanup_record.get("main_menu_cleanup")
        if cleanup_record.get("status") != "verified" or not isinstance(menu, dict):
            return None
        return menu if menu.get("status") == "verified" else None
    log_path = folder / "attempt.jsonl"
    try:
        rows = log_path.read_text(errors="replace").splitlines()
        summary = None
        for line in reversed(rows):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") == "summary":
                summary = row
                break
    except (OSError, json.JSONDecodeError):
        return None
    if summary is None:
        return None
    menu = summary.get("main_menu_cleanup")
    if summary.get("cleanup_status") != "verified" or not isinstance(menu, dict):
        return None
    if menu.get("status") != "verified":
        return None
    return menu


def batch_menu_cleanup(trials):
    """Reuse verified child cleanup; otherwise run the supervisor fallback."""
    last_path = Path(trials[-1]["path"]) if trials and trials[-1].get("path") else None
    attempt_menu = verified_attempt_cleanup(last_path)
    if attempt_menu is not None:
        from wrapper import is_game_running

        if is_game_running():
            return {
                "status": "verified",
                "cleanup_status": "verified",
                "verification": "attempt runner confirmed main-menu return; Portal 2 remains running",
                "fallback": "skipped because attempt cleanup was already verified",
                "attempt_main_menu_cleanup": attempt_menu,
                "key_release_submitted": True,
                "portal_2_running": True,
            }
    return return_game_to_main_menu(PORT)


def summarize(trials):
    valid = [trial for trial in trials if trial["valid"]]
    return {
        "attempts": len(trials), "valid": len(valid),
        "pickups": sum(trial["pickup"] for trial in valid),
        "placements": sum(trial["placement"] for trial in valid),
        "completions": sum(trial["full_completion"] for trial in valid),
        "stops": dict(Counter(trial["reason"] for trial in trials)),
        "valid_stages": dict(Counter(trial["stage"] for trial in valid)),
    }


def index_teacher_trials(session, trials):
    index_path = session / "teacher-index.jsonl"
    attempts = [
        Path(trial["path"]).resolve()
        for trial in trials
        if trial.get("path") and Path(trial["path"]).is_dir()
    ]
    unindexed = sum(1 for trial in trials if not trial.get("path") or not Path(trial["path"]).is_dir())
    if not attempts:
        index_path.touch(exist_ok=False)
        return {"path": str(index_path), "status": "complete", "records": 0, "unindexed_trials": unindexed}

    command = [
        sys.executable, "-m", "scripts.diagnostics.index_puzzle_teacher",
        "--session", session.name,
        "--expected-configuration", str(session / "configuration.sha256"),
        "--expected-execution", str(session / "execution.sha256"),
        "--output", str(index_path),
        *(str(attempt) for attempt in attempts),
    ]
    try:
        result = subprocess.run(
            command, cwd=ROOT, timeout=300, check=False, capture_output=True, text=True,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {
            "path": str(index_path), "status": "failed", "reason": str(error),
            "records": 0, "unindexed_trials": unindexed,
        }
    if result.returncode or not index_path.is_file():
        return {
            "path": str(index_path), "status": "failed", "returncode": result.returncode,
            "error": result.stderr[-2000:], "records": 0, "unindexed_trials": unindexed,
        }
    rows = [json.loads(line) for line in index_path.read_text().splitlines() if line.strip()]
    statuses = Counter(row.get("status", "missing_status") for row in rows)
    outcomes = Counter(row.get("outcome") for row in rows if row.get("outcome"))
    return {
        "path": str(index_path), "status": "complete", "records": len(rows),
        "review_ready": statuses.get("review_ready", 0),
        "outcomes": dict(outcomes), "statuses": dict(statuses),
        "unindexed_trials": unindexed,
    }


def run_batch(bundle, attempts, allow_launch):
    with desktop_lock():
        problems = readiness(bundle)
        if problems:
            raise RuntimeError("; ".join(problems))
        ensure_game(allow_launch)
        session = SESSION_ROOT / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        session.mkdir()
        manifest = (bundle / "SHA256SUMS").read_bytes()
        execution_manifest = (bundle / "EXECUTION_SHA256SUMS").read_bytes()
        (session / "configuration.sha256").write_bytes(manifest)
        (session / "execution.sha256").write_bytes(execution_manifest)
        journal = session / "trials.jsonl"
        trials = []
        gameplay_started = False
        print(f"Calibration session {session}", flush=True)
        try:
            for index in range(1, attempts + 1):
                print(f"Running trial {index}/{attempts}", flush=True)
                gameplay_started = True
                trial = run_attempt(bundle, session, index, manifest, execution_manifest)
                trials.append(trial)
                with journal.open("a") as history:
                    history.write(json.dumps(trial) + "\n")
                print(json.dumps(trial), flush=True)
                if not trial["valid"]:
                    break
            teacher_index = index_teacher_trials(session, trials)
            report = {
                "bundle": str(bundle), "configuration": hashlib.sha256(manifest).hexdigest(),
                "execution_configuration": hashlib.sha256(execution_manifest).hexdigest(),
                "requested_attempts": attempts, **summarize(trials),
                "teacher_index": teacher_index,
            }
            (session / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
            return 0 if len(trials) == attempts and all(trial["valid"] for trial in trials) else 1
        finally:
            if gameplay_started:
                cleanup = batch_menu_cleanup(trials)
                (session / "main_menu_cleanup.json").write_text(
                    json.dumps(cleanup, indent=2) + "\n"
                )
                if cleanup.get("cleanup_status") != "verified":
                    raise RuntimeError(f"Calibration batch menu cleanup failed: {cleanup}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Check the frozen wrapper and desktop access")
    modes.add_argument("--run", action="store_true", help="Start live calibration")
    modes.add_argument("--audit", nargs="+", type=Path, help="Score existing attempts without touching the desktop")
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--attempts", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--launch", action="store_true", help="Permit Steam launch if Portal 2 is closed")
    args = parser.parse_args()
    if args.launch and not args.run:
        parser.error("--launch requires --run")
    bundle = args.bundle.resolve()
    if args.audit:
        manifest = (bundle / "SHA256SUMS").read_bytes()
        execution_manifest = (bundle / "EXECUTION_SHA256SUMS").read_bytes()
        results = [score_attempt(folder, manifest, execution_manifest) for folder in args.audit]
        print(json.dumps({"trials": results, **summarize(results)}, indent=2))
        return 0
    try:
        if args.check:
            problems = readiness(bundle)
            if not netconsole_ready():
                problems.append("Portal 2 netconsole is unavailable on port 8020")
            print(json.dumps({"bundle": str(bundle), "ready": not problems, "blockers": problems}, indent=2))
            return int(bool(problems))
        def interrupt(_signal, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupt)
        return run_batch(bundle, args.attempts, args.launch)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Calibration stopped: {error}", flush=True)
        return 1
    except KeyboardInterrupt:
        print("Calibration interrupted.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
