"""Bounded input-window/frame-receipt audit; never chooses a target shift."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from models.imitation.visual_targets import sha256


def summarize_rows(rows):
    fields = [
        "input_snapshot_started_monotonic",
        "input_snapshot_finished_monotonic",
        "frame_received_monotonic",
        "frame_sampled_monotonic",
        "input_discard_count",
    ]
    counts = {
        "unknown_initial_window": 0,
        "discard_boundary": 0,
        "receipt_inside_action_window": 0,
        "receipt_before_action_window": 0,
        "receipt_after_action_window": 0,
        "reset_boundary_uncertain": 0,
    }
    receive_to_snapshot = []
    ages = []
    previous = None
    for index, row in enumerate(rows):
        values = {k: float(row[k]) for k in fields}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Nonfinite timing")
        start, end, receive, sampled = [values[k] for k in fields[:4]]
        if end < start or sampled < end or receive > sampled:
            raise ValueError("Invalid timestamp ordering")
        if int(row["frame_idx"]) != index:
            raise ValueError("Noncontiguous frame index")
        receive_to_snapshot.append(start - receive)
        ages.append(sampled - receive)
        if previous is None:
            counts["unknown_initial_window"] += 1
        elif values["input_discard_count"] != previous["input_discard_count"]:
            counts["discard_boundary"] += 1
        else:
            if start < previous["input_snapshot_finished_monotonic"]:
                raise ValueError("Overlapping/backwards input snapshots")
            # Reset occurs somewhere within each snapshot call bracket.
            if previous["input_snapshot_finished_monotonic"] < receive < start:
                counts["receipt_inside_action_window"] += 1
            elif receive < previous["input_snapshot_started_monotonic"]:
                counts["receipt_before_action_window"] += 1
            elif receive > end:
                counts["receipt_after_action_window"] += 1
            else:
                counts["reset_boundary_uncertain"] += 1
        previous = values
    if not rows:
        raise ValueError("Empty timing trace")
    return {
        "rows": len(rows),
        "window_relationships": counts,
        "median_receive_to_snapshot_ms": 1000 * statistics.median(receive_to_snapshot),
        "median_receive_age_ms": 1000 * statistics.median(ages),
        "max_receive_age_ms": 1000 * max(ages),
        "limits": [
            "Mouse labels sum events across a reset-to-reset interval; events cannot be split retrospectively",
            "Held/latched keyboard state is not the same quantity as interval mouse displacement",
            "Receive time is not capture exposure; event timestamps and engine latency are unobserved",
            "No fixed future label shift is selected or validated by this report",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path, action="append", required=True)
    p.add_argument("--max-rows", type=int, default=5000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if not 1 <= args.max_rows <= 100000:
        raise ValueError("Invalid row bound")
    if args.output.exists():
        raise FileExistsError(args.output)
    reports = []
    for episode in args.episode:
        path = episode / "actions.csv"
        rows = []
        with path.open() as f:
            for row in csv.DictReader(f):
                rows.append(row)
                if len(rows) > args.max_rows:
                    raise ValueError("Timing trace exceeds row budget")
        reports.append(
            {
                "episode": str(episode),
                "actions_sha256": sha256(path),
                **summarize_rows(rows),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(
            json.dumps(
                {"schema": "shionn_input_window_audit_v1", "reports": reports}, indent=2
            )
            + "\n"
        )
    print(json.dumps({"episodes": len(reports), "output": str(args.output)}))


if __name__ == "__main__":
    main()
