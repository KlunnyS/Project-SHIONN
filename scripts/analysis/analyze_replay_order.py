"""Bounded read-only eight-run timing, video and pose review; no game access."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.analysis.analyze_expert_replay import summarize
from scripts.analysis.analyze_quantization_route import PHASES, compare
from models.imitation.visual_targets import sha256
from scripts.experiments.run_counterbalanced_replay import ORDER, read_records


def stats(values):
    a = np.asarray([v for v in values if v is not None], float)
    return (
        None
        if not len(a)
        else {
            "minimum": float(a.min()),
            "median": float(np.median(a)),
            "maximum": float(a.max()),
        }
    )


def inspect(records):
    ticks = [r for r in records if r.get("type") == "tick"]
    source = [r for r in ticks if r["policy"]["expert_replay"]["phase"] == "source"]
    verified = next(
        r for r in records if r.get("type") == "expert_replay_start_verified"
    )
    settle = [r for r in records if r.get("type") == "startup_settle"]
    cameras = [
        r for r in records if r.get("type") == "camera_response" and not r.get("error")
    ]
    responses = [
        r
        for r in records
        if r.get("type") == "mouse_preflight" and r.get("phase") == "response"
    ]
    first = source[0]["action_started_monotonic"]
    nonzero = next((r for r in source if any(r["action"].values())), None)
    poses = [
        r
        for r in cameras
        if r["requested_monotonic"]
        < (nonzero["action_started_monotonic"] if nonzero else first)
    ]
    start = np.array(verified["actual_pose"]["position"])
    angle = np.array(verified["actual_pose"]["angles"])

    def offset(r):
        return r["action_started_monotonic"] - first

    keys = [
        r for r in source if r.get("injection_result", {}).get("key_transitions_sent")
    ]
    mouse = [
        r for r in source if r["action"].get("mouse_dx") or r["action"].get("mouse_dy")
    ]
    return {
        "start_pose": verified,
        "settle_events": settle,
        "unknown_intervals": [
            "reset_command_to_chamber_ready",
            "release_command_to_engine_release",
            "render_exposure_to_frame_receipt",
        ],
        "settle_complete_to_first_action_seconds": first
        - settle[-1]["monotonic_seconds"],
        "pose_query_end_to_first_action_seconds": first
        - verified["actual_pose"]["query_finished_monotonic"],
        "verification_log_to_first_action_seconds": first
        - verified["monotonic_seconds"],
        "first_tick_elapsed_seconds": source[0]["elapsed_seconds"],
        "first_nonzero_source_row": nonzero["policy"]["expert_replay"]["source_frame"]
        if nonzero
        else None,
        "first_nonzero_offset_seconds": offset(nonzero) if nonzero else None,
        "first_keyboard_transition_offset_seconds": offset(keys[0]) if keys else None,
        "first_mouse_offset_seconds": offset(mouse[0]) if mouse else None,
        "first_frame_timing": source[0]["frame_timing"],
        "source_action_age_seconds": stats(
            [r["frame_timing"].get("age_at_action_seconds") for r in source]
        ),
        "source_action_duration_seconds": stats(
            [
                r["action_finished_monotonic"] - r["action_started_monotonic"]
                for r in source
            ]
        ),
        "source_schedule_drift_seconds": stats(
            [r["policy"]["expert_replay"]["timing_drift_seconds"] for r in source]
        ),
        "initial_idle_position_max_distance": max(
            (float(np.linalg.norm(np.asarray(r["position"]) - start)) for r in poses),
            default=None,
        ),
        "initial_idle_angle_max_difference": max(
            (
                float(
                    np.max(np.abs((np.asarray(r["angles"]) - angle + 180) % 360 - 180))
                )
                for r in poses
            ),
            default=None,
        ),
        "preflight_yaw_deltas": [r["yaw_delta"] for r in responses],
        "camera_response_latency_seconds": stats(
            [r["received_monotonic"] - r["requested_monotonic"] for r in cameras]
        ),
        "last_pose": {
            k: cameras[-1][k]
            for k in ("position", "angles", "requested_monotonic", "received_monotonic")
        },
        "source_actions_sha256": __import__("hashlib")
        .sha256(json.dumps([r["action"] for r in source], sort_keys=True).encode())
        .hexdigest(),
        "source_rows": len(source),
        "ticks": len(ticks),
        "console_events": [
            {"tick": r["tick"], "events": r["console_events"]}
            for r in ticks
            if r.get("console_events")
        ],
    }


def video_review(path, expected_frames, output):
    cap = cv2.VideoCapture(str(path))
    frames = []
    means = []
    changes = []
    previous = None
    count = 0
    samples = set(range(0, expected_frames, 16)) | {
        0,
        72,
        120,
        156,
        180,
        210,
        240,
        270,
        300,
        319,
        expected_frames - 1,
    }
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            small = cv2.resize(frame, (160, 90))
            means.append(float(small.mean()))
            changes.append(
                None
                if previous is None
                else float(np.abs(small.astype(float) - previous).mean())
            )
            previous = small.astype(float)
            if count in samples:
                frames.append((count, cv2.resize(frame, (320, 180))))
            count += 1
            if count > 400:
                raise ValueError("Video exceeds review bound")
    finally:
        cap.release()
    if count != expected_frames:
        raise ValueError(f"Video/log tick count mismatch: {count} != {expected_frames}")
    sheet = np.full(((len(frames) + 4) // 5 * 202, 1600, 3), 255, np.uint8)
    for k, (index, img) in enumerate(frames):
        x = k % 5 * 320
        y = k // 5 * 202
        sheet[y + 22 : y + 202, x : x + 320] = img
        cv2.putText(
            sheet,
            f"video/log row {index}",
            (x + 4, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 0),
            1,
        )
    if not cv2.imwrite(str(output), sheet):
        raise RuntimeError("Could not write review sheet")
    return {
        "sha256": sha256(Path(path)),
        "decoded_frames": count,
        "contact_sheet": output.name,
        "sampled_video_rows": [i for i, _ in frames],
        "frame_mean_range": stats(means),
        "frame_change": changes,
        "black_frame_count": sum(v < 1 for v in means),
        "limits": "All frames decoded; contact sheets sample every16 ticks plus phase boundaries. Video row is log tick order; engine exposure is unknown. First visible frame occurs after settle, not at reset completion.",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args(argv)
    report = json.loads((a.session / "report.json").read_text())
    expected = [
        (i, j, e) for i, pair in enumerate(ORDER, 1) for j, e in enumerate(pair, 1)
    ]
    if (
        report["status"] != "completed_pending_review"
        or [(r["pair"], r["slot"], r["encoding"]) for r in report["attempts"]]
        != expected
    ):
        raise ValueError("Complete fixed8 block required")
    a.output_dir.mkdir(parents=True, exist_ok=False)
    data = []
    attempts = []
    for i, item in enumerate(report["attempts"], 1):
        if sha256(Path(item["log"])) != item["log_sha256"]:
            raise ValueError("Changed attempt log")
        records = read_records(item["log"])
        validity = summarize(records)
        if validity["invalid_evidence"] or validity["unknown_evidence"]:
            raise ValueError("Invalid or unknown capture/control evidence")
        data.append(records)
        x = inspect(records)
        x.update(
            run=i,
            pair=item["pair"],
            slot=item["slot"],
            encoding=item["encoding"],
            outcome=item["outcome"],
            log_sha256=item["log_sha256"],
        )
        x["video"] = video_review(
            item["video"], x["ticks"], a.output_dir / f"run_{i:02d}_all_phases.jpg"
        )
        attempts.append(x)
    comparisons = {
        f"{i + 1}_vs_{j + 1}": {
            name: compare(data[i], data[j], phase) for name, phase in PHASES.items()
        }
        for i, j in itertools.combinations(range(8), 2)
    }
    result = {
        "schema": "shionn_replay_order_review_v1",
        "analyzer_sha256": sha256(Path(__file__)),
        "session_report_sha256": sha256(a.session / "report.json"),
        "attempts": attempts,
        "comparisons": comparisons,
        "limits": [
            "Observational single-source8-run block; pair slot and predecessor were not independently randomized, and successful binned run5 also followed raw",
            "No exact engine velocity/input queue/trigger hull samples exist",
            "Camera query phase sensitivity is required; completion is not trajectory equality",
        ],
        "training_approved": False,
    }
    (a.output_dir / "report.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({"output": str(a.output_dir), "videos": 8, "comparisons": 28}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
