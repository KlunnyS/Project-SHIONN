"""Verify diagnostic event/reset ownership against unchanged recording CSV rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from scripts.analysis.action_alignment_audit import validate_trace
from models.imitation.visual_targets import sha256

KEYS = {
    "move_w": "W",
    "move_a": "A",
    "move_s": "S",
    "move_d": "D",
    "jump": "SPACE",
    "use": "E",
    "fire_left": "BTN_LEFT",
    "fire_right": "BTN_RIGHT",
    "crouch": "CROUCH",
}


def summarize(trace, rows, capture_metadata=None):
    if trace.get("schema") != "shionn_input_timing_trace_v1":
        raise ValueError("Unsupported input trace")
    validate_trace(rows)
    events = trace.get("events", [])
    if len(events) > 100000:
        raise ValueError("Event budget exceeded")
    times = [e.get("handled_monotonic") for e in events]
    if any(type(t) not in (int, float) or not math.isfinite(t) for t in times) or any(
        a > b for a, b in zip(times, times[1:])
    ):
        raise ValueError("Invalid trace timestamp ordering")
    failures = []
    unknown = []
    if trace.get("status") != "complete" or trace.get("dropped_events", 0):
        failures.append("incomplete_or_overflowed_trace")
    ended = [e for e in events if e["kind"] == "recording_finished"]
    if not any(e["kind"] == "recording_begin" for e in events) or not ended:
        failures.append("recording_markers_missing")
    intervals = {}
    pending = []
    prior_reset = False
    for index, event in enumerate(events):
        if event["kind"] == "mouse_event":
            pending.append(event)
        elif event["kind"] == "mouse_reset":
            intervals[index] = list(pending) if prior_reset else None
            pending = []
            prior_reset = True
    if ended and ended[-1].get("outcome") not in (
        "timeout",
        "goal_reached",
        "waypoint_reached",
    ):
        failures.append("recording_outcome_invalid")
    if capture_metadata is None:
        unknown.append("capture_metadata_not_supplied")
    elif (
        capture_metadata.get("capture_valid") is not True
        or capture_metadata.get("capture_status") != "complete"
        or capture_metadata.get("capture_failure_reason")
    ):
        failures.append("capture_invalid_or_incomplete")
    if capture_metadata and capture_metadata.get('frame_sampling_warnings'):
        unknown.append('logged_diagnostic_frame_sampling_gaps')
    matches = []
    for i, row in enumerate(rows):
        start, end = (
            float(row["input_snapshot_started_monotonic"]),
            float(row["input_snapshot_finished_monotonic"]),
        )
        reset = [
            (j, e)
            for j, e in enumerate(events)
            if e["kind"] == "mouse_reset" and start <= e["handled_monotonic"] <= end
        ]
        keys = [
            e
            for e in events
            if e["kind"] == "key_snapshot" and start <= e["handled_monotonic"] <= end
        ]
        if len(reset) != 1 or len(keys) != 1:
            failures.append("snapshot_match_missing_or_ambiguous")
            continue
        j, event = reset[0]
        key = keys[0]
        if any(
            bool(key["keys"][v]) != (bool(key["held"][v]) or bool(key["pressed"][v]))
            for v in KEYS.values()
        ):
            failures.append("key_latch_contract_mismatch")
        if any(
            int(row.get(k, 0)) != int(bool(key["keys"][v])) for k, v in KEYS.items()
        ):
            failures.append("keyboard_label_mismatch")
        if any(int(row[k]) != event[k] for k in ("mouse_dx", "mouse_dy")):
            failures.append("mouse_reset_label_mismatch")
        physical = intervals[j]
        if physical is None:
            unknown.append("initial_event_window_unknown")
        elif any(e["event_type"] != 2 for e in physical):
            unknown.append("absolute_pointer_delta_reconstruction_not_supported")
        else:
            expected = [
                sum(e["value"] for e in physical if e["code"] == axis)
                for axis in (0, 1)
            ]
            if expected != [event["mouse_dx"], event["mouse_dy"]]:
                failures.append("event_sum_mismatch")
        matches.append(
            {
                "row": i,
                "mouse_reset_trace_index": j,
                "event_count": len(physical) if physical is not None else None,
                "W_emitted": bool(key["keys"]["W"]),
                "W_held": bool(key["held"]["W"]),
                "W_latched": bool(key["pressed"]["W"]),
            }
        )
    return {
        "status": "fail" if failures else "warning" if unknown else "pass",
        "failure_reasons": sorted(set(failures)),
        "warnings": sorted(set(unknown)),
        "rows": len(rows),
        "matched_rows": len(matches),
        "matches": matches,
        "physical_key_events": sum(e["kind"] == "key_event" for e in events),
        "physical_mouse_events": sum(e["kind"] == "mouse_event" for e in events),
        "kernel_clock": trace.get("kernel_clock"),
        "limits": [
            "Host handler time is not hardware contact or render exposure",
            "Trace is opt-in and adds bounded locking/allocation overhead",
            "Ownership consistency does not select a causal training target offset",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.output.resolve().is_relative_to(args.episode.resolve()):
        raise ValueError("Keep diagnostic reports outside source episodes")
    path = args.episode / "actions.csv"
    if (
        args.trace.stat().st_size > 40 * 1024 * 1024
        or path.stat().st_size > 2 * 1024 * 1024
    ):
        raise ValueError("Diagnostic size bound exceeded")
    trace = json.loads(args.trace.read_text())
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if not 1 <= len(rows) <= 1000:
        raise ValueError("Bounded calibration requires1..1000 rows")
    ended = [
        e for e in trace.get("events", []) if e.get("kind") == "recording_finished"
    ]
    if ended and Path(ended[-1]["episode"]).resolve() != args.episode.resolve():
        raise ValueError("Trace belongs to a different episode")
    metadata_path = args.episode / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if (
        not ended
        or ended[-1].get("actions_sha256") != sha256(path)
        or ended[-1].get("metadata_sha256") != sha256(metadata_path)
    ):
        raise ValueError("Trace source hashes missing or changed")
    report = {
        "metadata_sha256": sha256(metadata_path),
        "trace_sha256": sha256(args.trace),
        "actions_sha256": sha256(path),
        **summarize(trace, rows, metadata),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "status": report["status"]}))


if __name__ == "__main__":
    main()
