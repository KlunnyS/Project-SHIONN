"""Index teacher recordings without assigning them to a training split."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from scripts.diagnostics.score_placement import score_placement

ACTION_KEYS = frozenset({
    "move_w", "move_a", "move_s", "move_d", "jump", "crouch", "use",
    "fire_left", "fire_right", "mouse_dx", "mouse_dy",
})


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_video_frames(path):
    video = cv2.VideoCapture(str(path))
    try:
        count = 0
        while video.grab():
            count += 1
        return count
    finally:
        video.release()


def index_attempt(folder, expected_configuration=None, expected_execution=None):
    log = folder / "attempt.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    result = {"source": str(folder.resolve()), "role": "development_review"}
    summary = rows[-1] if rows and rows[-1]["type"] == "summary" else {}
    metadata = rows[0] if rows and rows[0]["type"] == "metadata" else {}
    config = folder / "configuration.sha256"
    configuration_hash = fingerprint(config) if config.is_file() else None
    if expected_configuration is not None and configuration_hash != expected_configuration:
        return {**result, "status": "rejected", "reason": "configuration_fingerprint_mismatch"}
    execution = folder / "execution.sha256"
    execution_hash = fingerprint(execution) if execution.is_file() else None
    if expected_execution is not None and execution_hash != expected_execution:
        return {**result, "status": "rejected", "reason": "execution_fingerprint_mismatch"}
    placement = score_placement(rows)
    result["stop_reason"] = placement["stop_reason"]
    if metadata.get("staged_contact") or any(r["type"] == "staged_contact_handoff" for r in rows):
        return {**result, "status": "diagnostic_only", "reason": "human_staging"}
    if (
        metadata.get("map") != "shionn_cube_button_v1"
        or metadata.get("policy_kind") != "cube_approach"
        or metadata.get("dry_run") is not False
        or metadata.get("capture", {}).get("fps") != 24
        or summary.get("mouse_preflight") != "passed"
        or summary.get("focus_losses") != 0 or summary.get("injection_failures") != 0
        or summary.get("input_ready") is not True
        or summary.get("telemetry", {}).get("cursor_exits") != 0
    ):
        return {**result, "status": "rejected", "reason": "incomplete_or_invalid_input_run"}
    if not (
        placement["release_count"] == 1 and placement["visual_confirmation_tick"] is not None
        and placement["button_active_at_end"] and not placement["button_deactivated_after_release"]
    ):
        return {**result, "status": "diagnostic_only", "reason": "placement_unconfirmed"}
    ticks = [row for row in rows if row["type"] == "tick"]
    pickup = next((row["tick"] for row in rows if row["type"] == "puzzle_progress"
                   and row["milestone"] == "cube_picked_up"), None)
    handoff = next((row["tick"] for row in ticks
                    if (row.get("policy") or {}).get("carry_transition") == "pickup_confirmed"), None)
    release = placement["release_tick"]
    if not (pickup is not None and handoff is not None and pickup <= handoff < release):
        return {**result, "status": "rejected", "reason": "missing_ordered_pickup_handoff"}
    prerolls = [r.get("video_preroll_frames") for r in rows if r["type"] == "approach_warmup"]
    videos = sorted(folder.glob("*.mp4"))
    if prerolls != [1] or len(videos) != 1 or len(ticks) != summary.get("ticks"):
        return {**result, "status": "rejected", "reason": "unknown_video_alignment"}
    for expected_tick, row in enumerate(ticks, 1):
        timing = row.get("frame_timing") or {}
        age = timing.get("age_at_action_seconds")
        if (
            row["tick"] != expected_tick or row.get("action_applied") is not True
            or timing.get("reused") is True or age is None or not 0 <= age <= 0.10
            or not row.get("action", {}).keys() <= ACTION_KEYS
        ):
            return {**result, "status": "rejected", "reason": "invalid_action_alignment"}
    video = videos[0]
    if verified_video_frames(video) != len(ticks) + 1:
        return {**result, "status": "rejected", "reason": "video_length_mismatch"}
    terminal_success = any(row["type"] == "terminal" and row.get("outcome") == "goal_reached"
                           for row in rows)
    # Frame zero is preroll. Video index n corresponds to the applied action
    # on tick n. Keep release and post-release evidence outside carry labels.
    carry = [
        {"frame_index": row["tick"], "action": row["action"]}
        for row in ticks[handoff:release - 1]
    ]
    return {
        **result, "status": "review_ready",
        "outcome": "full_solve" if terminal_success else "placement_only",
        "video": video.name, "video_sha256": fingerprint(video),
        "log_sha256": fingerprint(log),
        "configuration_sha256": configuration_hash,
        "execution_sha256": execution_hash,
        "video_frame_count": len(ticks) + 1,
        "carry": carry,
        "release_frame_index": release,
        "confirmation_frame_index": placement["visual_confirmation_tick"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Collection session identifier for these recordings")
    parser.add_argument("--expected-configuration", type=Path,
                        help="Require this frozen configuration manifest for every attempt")
    parser.add_argument("--expected-execution", type=Path,
                        help="Require this cleanup-compatible execution manifest for every attempt")
    parser.add_argument("--output", required=True, type=Path, help="New JSONL file")
    parser.add_argument("attempts", nargs="+", type=Path)
    args = parser.parse_args()
    configuration = fingerprint(args.expected_configuration) if args.expected_configuration else None
    execution = fingerprint(args.expected_execution) if args.expected_execution else None
    results = []
    seen = set()
    for attempt in args.attempts:
        try:
            result = index_attempt(attempt, configuration, execution)
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as error:
            result = {"source": str(attempt), "status": "rejected", "reason": str(error)}
        video_hash = result.get("video_sha256")
        if video_hash and video_hash in seen:
            result = {"source": str(attempt), "status": "rejected", "reason": "duplicate_video"}
        if video_hash:
            seen.add(video_hash)
        results.append({"session": args.session, **result})
    with args.output.open("x") as output:
        for result in results:
            output.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
