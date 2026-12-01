"""Offline scheduling and coarse camera-response report for oracle replay logs."""

from __future__ import annotations

import argparse
import bisect
import json
import math
from pathlib import Path

from live_input_telemetry import angle_delta
from models.imitation.visual_targets import sha256


def vector(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(type(x) in (int, float) and math.isfinite(x) for x in value)
    )


def summarize(records, *, allow_terminal_hold=False):
    metadata = next((r for r in records if r.get("type") == "metadata"), {})
    if metadata.get("policy_kind") != "expert_replay":
        raise ValueError("Not a recorded-action oracle replay")
    if not allow_terminal_hold and (
        metadata.get("expert_replay", {}).get("terminal_hold_ticks", 0)
        or any(
            r.get("policy", {}).get("expert_replay", {}).get("phase") == "terminal_hold"
            for r in records
        )
    ):
        raise ValueError(
            "Synthetic terminal-hold diagnostic cannot be scored as ordinary expert replay"
        )
    verified = next(
        (r for r in records if r.get("type") == "expert_replay_start_verified"), {}
    )
    summary = next((r for r in reversed(records) if r.get("type") == "summary"), {})
    ticks = [
        r
        for r in records
        if r.get("type") == "tick"
        and r.get("policy", {}).get("expert_replay", {}).get("phase") == "source"
    ]
    if not ticks:
        raise ValueError("No source-action replay ticks")
    invalid = []
    unknown = []
    drifts = []
    times = []
    source_indices = []
    frame_ages = []
    reused_frames = 0
    skipped_frames = 0
    for tick in ticks:
        detail = tick["policy"]["expert_replay"]
        source_indices.append(detail["source_frame"])
        drift = detail.get("timing_drift_seconds")
        time = tick.get("action_started_monotonic")
        if type(drift) not in (int, float) or not math.isfinite(drift):
            raise ValueError("Invalid replay timing drift")
        if type(time) not in (int, float) or not math.isfinite(time):
            raise ValueError("Missing submission time")
        if any(
            type(tick.get("action", {}).get(k)) not in (int, float)
            or not math.isfinite(tick["action"][k])
            for k in ("mouse_dx", "mouse_dy")
        ):
            raise ValueError("Nonfinite or missing submitted mouse action")
        drifts.append(drift)
        times.append(time)
        if tick.get("action_applied") is not True:
            invalid.append("unapplied_source_action")
        focus = tick.get("desktop_sample", {}).get("portal_focused")
        if focus is False:
            invalid.append("focus_lost_during_submission")
        elif focus is not True:
            unknown.append("focus_not_verified_for_every_tick")
        capture = tick.get("frame_timing", {})
        age = capture.get("age_at_action_seconds")
        if age is None:
            unknown.append("capture_age_missing")
        elif (
            type(age) not in (int, float)
            or not math.isfinite(age)
            or not 0 <= age <= 0.25
        ):
            invalid.append("stale_or_invalid_capture_at_submission")
        else:
            frame_ages.append(age)
        reused_frames += capture.get("reused") is True
        skipped = capture.get("skipped_frames")
        if type(skipped) is int and skipped >= 0:
            skipped_frames += skipped
        if tick.get("frame_timing", {}).get("frame_id") is None:
            unknown.append("frame_identity_missing")
    if source_indices != list(range(len(ticks))):
        invalid.append("source_indices_missing_or_repeated")
    intervals = [b - a for a, b in zip(times, times[1:])]
    if any(t <= 0 or t < 1 / 48 for t in intervals):
        invalid.append("nonmonotonic_or_catchup_submissions")
    if max(abs(v) for v in drifts) > 0.125:
        invalid.append("replay_schedule_drift_exceeds_guard")
    if not verified:
        invalid.append("initial_pose_verification_missing")
    cameras = [
        r
        for r in records
        if r.get("type") == "camera_response"
        and not r.get("error")
        and vector(r.get("angles"))
    ]
    if not cameras:
        unknown.append("camera_measurements_missing")
    if not summary or not summary.get("stop_reason"):
        unknown.append("terminal_summary_missing")
    if any(r.get("error") for r in records if r.get("type") == "camera_response"):
        unknown.append("camera_response_errors")
    for camera in cameras:
        if type(camera.get("requested_monotonic")) not in (
            int,
            float,
        ) or not math.isfinite(camera["requested_monotonic"]):
            raise ValueError("Invalid camera query timestamp")
    windows = []
    for before, after in zip(cameras, cameras[1:]):
        lo, hi = before["requested_monotonic"], after["requested_monotonic"]
        if hi <= lo:
            invalid.append("nonmonotonic_camera_queries")
            continue
        submitted = [t for t in ticks if lo < t["action_started_monotonic"] <= hi]
        dx = sum(t["action"]["mouse_dx"] for t in submitted)
        dy = sum(t["action"]["mouse_dy"] for t in submitted)
        yaw = angle_delta(after["angles"][1], before["angles"][1])
        pitch = angle_delta(after["angles"][0], before["angles"][0])
        mixed = any(t["action"]["mouse_dx"] * dx < 0 for t in submitted) or any(
            t["action"]["mouse_dy"] * dy < 0 for t in submitted
        )
        windows.append(
            {
                "query_interval": [lo, hi],
                "submissions": len(submitted),
                "mouse_dx_sum": dx,
                "mouse_dy_sum": dy,
                "yaw_delta_degrees": yaw,
                "pitch_delta_degrees": pitch,
                "yaw_per_mouse_count_proxy": yaw / dx if dx and not mixed else None,
                "pitch_per_mouse_count_proxy": pitch / dy if dy and not mixed else None,
                "mixed_direction": mixed,
                "attribution": "coarse query-time proxy; not per-pulse gain or causal calibration",
            }
        )
    positions = [r["position"] for r in cameras if vector(r.get("position"))]
    if len(positions) != len(cameras):
        unknown.append("position_not_recorded_in_some_camera_samples")
    if summary.get("injection_failures", 0):
        invalid.append("injection_failure")
    return {
        "encoding": metadata.get("expert_replay", {}).get("encoding"),
        "source_manifest_sha256": metadata.get("expert_replay", {}).get(
            "source_manifest_sha256"
        ),
        "initial_pose_agreement": verified.get("comparison"),
        "outcome": summary.get("stop_reason"),
        "source_ticks": len(ticks),
        "maximum_absolute_schedule_drift_seconds": max(abs(v) for v in drifts),
        "minimum_submission_interval_seconds": min(intervals) if intervals else None,
        "maximum_submission_interval_seconds": max(intervals) if intervals else None,
        "maximum_capture_age_at_action_seconds": max(frame_ages)
        if frame_ages
        else None,
        "reused_observation_ticks": reused_frames,
        "skipped_capture_frames": skipped_frames,
        "camera_samples": len(cameras),
        "camera_response_windows": windows,
        "final_measured_position": positions[-1] if positions else None,
        "human_reference_route_drift": None,
        "human_reference_angle_drift": None,
        "invalid_evidence": sorted(set(invalid)),
        "unknown_evidence": sorted(set(unknown)),
        "status": "invalid" if invalid else "pending_manual_capture_and_route_review",
        "limits": [
            "Camera queries bracket engine state, not exact response to one pulse",
            "Multiple submissions and response lag confound interval gain proxies",
            "Human reference has no per-frame engine pose trace; no invented route/angle drift",
            "Completion and log validity are separate; no neural model score or training approval",
        ],
    }


def compare_replays(raw, binned):
    """Coarse paired telemetry at equal last-submitted source row, never human drift."""

    def metadata(records):
        return next((r for r in records if r.get("type") == "metadata"), {}).get(
            "expert_replay", {}
        )

    left, right = metadata(raw), metadata(binned)
    if (
        left.get("encoding") != "raw"
        or right.get("encoding") != "binned"
        or not left.get("source_manifest_sha256")
        or left.get("source_manifest_sha256") != right.get("source_manifest_sha256")
    ):
        raise ValueError("Pair requires raw/binned logs from the same source manifest")

    def samples(records):
        ticks = [
            r
            for r in records
            if r.get("type") == "tick"
            and r.get("policy", {}).get("expert_replay", {}).get("phase") == "source"
        ]
        times = [r["action_started_monotonic"] for r in ticks]
        result = {}
        for camera in records:
            if (
                camera.get("type") != "camera_response"
                or camera.get("error")
                or not vector(camera.get("angles"))
            ):
                continue
            query = camera.get("requested_monotonic")
            if type(query) not in (int, float) or not math.isfinite(query):
                continue
            if not times or not times[0] <= query <= times[-1] + 1 / 24:
                continue
            i = bisect.bisect_right(times, query) - 1
            result[ticks[i]["policy"]["expert_replay"]["source_frame"]] = camera
        return result

    a, b = samples(raw), samples(binned)
    matched = []
    for row in sorted(a.keys() & b.keys()):
        left, right = a[row], b[row]
        matched.append(
            {
                "source_frame": row,
                "wrapped_angle_difference_degrees": [
                    angle_delta(y, x) for x, y in zip(left["angles"], right["angles"])
                ],
                "position_distance": math.dist(left["position"], right["position"])
                if vector(left.get("position")) and vector(right.get("position"))
                else None,
            }
        )
    distances = [
        r["position_distance"] for r in matched if r["position_distance"] is not None
    ]
    return {
        "status": "pending_video_review"
        if matched
        else "unknown_no_common_telemetry_rows",
        "reference": "raw replay, not human engine trajectory",
        "alignment": "last source submission preceding camera query; query phases and response lag differ",
        "paired_samples": matched,
        "maximum_wrapped_angle_difference_degrees": max(
            (abs(v) for r in matched for v in r["wrapped_angle_difference_degrees"]),
            default=None,
        ),
        "maximum_position_distance": max(distances, default=None),
        "human_reference_drift": None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    reports = []
    record_sets = []
    for path in args.attempt:
        if path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("Attempt exceeds 20 MiB report budget")
        records = []
        with path.open() as handle:
            for line in handle:
                records.append(json.loads(line))
                if len(records) > 10000:
                    raise ValueError("Attempt exceeds record budget")
        record_sets.append(records)
        reports.append(
            {
                "attempt_path": str(path),
                "attempt_sha256": sha256(path),
                **summarize(records),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(
            json.dumps(
                {
                    "schema": "shionn_expert_replay_control_review_v1",
                    "attempts": reports,
                    "raw_binned_drift_comparison": compare_replays(
                        record_sets[0], record_sets[1]
                    )
                    if len(reports) == 2
                    and [r["encoding"] for r in reports] == ["raw", "binned"]
                    else None,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )
    print(json.dumps({"attempts": len(reports), "output": str(args.output)}))


if __name__ == "__main__":
    main()
