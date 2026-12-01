"""Read-only replay drift with request/midpoint/reply timing sensitivity."""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

from scripts.analysis.analyze_expert_replay import summarize, vector
from expert_action_replay import load_source
from models.imitation.visual_targets import sha256
from scripts.experiments.run_counterbalanced_replay import read_records

PHASES = {"request": 0.0, "midpoint": 0.5, "reply": 1.0}


def series(records, phase):
    ticks = [
        r
        for r in records
        if r.get("type") == "tick"
        and r.get("policy", {}).get("expert_replay", {}).get("phase") == "source"
    ]
    times = np.asarray([r["action_started_monotonic"] for r in ticks])
    indices = np.asarray([r["policy"]["expert_replay"]["source_frame"] for r in ticks])
    cameras = [
        r
        for r in records
        if r.get("type") == "camera_response"
        and not r.get("error")
        and vector(r.get("position"))
        and vector(r.get("angles"))
    ]
    if len(ticks) < 2 or len(cameras) < 2:
        raise ValueError("Insufficient source/pose samples")
    request = np.asarray([r["requested_monotonic"] for r in cameras])
    reply = np.asarray([r["received_monotonic"] for r in cameras])
    measured = request + (reply - request) * phase
    if (
        not np.isfinite(measured).all()
        or np.any(reply < request)
        or np.any(np.diff(measured) <= 0)
    ):
        raise ValueError("Invalid camera times")
    good = (measured >= times[0]) & (measured <= times[-1])
    x = np.interp(measured[good], times, indices)
    xyz = np.asarray([r["position"] for r in cameras])[good]
    angles = np.degrees(
        np.unwrap(np.radians(np.asarray([r["angles"] for r in cameras])[good]), axis=0)
    )
    return x, measured[good], xyz, angles


def interpolate(x, time, values, grid, max_gap=0.2):
    if len(x) < 2:
        raise ValueError("Insufficient interpolation samples")
    out = np.column_stack([np.interp(grid, x, values[:, j]) for j in range(3)])
    right = np.searchsorted(x, grid, side="right")
    left = right - 1
    valid = (grid >= x[0]) & (grid <= x[-1])
    left = np.clip(left, 0, len(x) - 1)
    right = np.clip(right, 0, len(x) - 1)
    exact_index = np.searchsorted(x, grid, side="left")
    exact = (exact_index < len(x)) & (x[np.clip(exact_index, 0, len(x) - 1)] == grid)
    valid &= ((time[right] - time[left]) <= max_gap) | exact
    out[~valid] = np.nan
    return out


def first_sustained(grid, values, threshold):
    flags = np.isfinite(values) & (values > threshold)
    for i in range(len(grid) - 2):
        if flags[i : i + 3].all() and grid[i + 2] - grid[i] == 2:
            return int(grid[i])
    return None


def compare(left, right, phase):
    a, at, ap, aa = series(left, phase)
    b, bt, bp, ba = series(right, phase)
    grid = np.arange(np.ceil(max(a[0], b[0])), np.floor(min(a[-1], b[-1])) + 1)
    if not len(grid):
        raise ValueError("No common source rows")
    p = interpolate(a, at, ap, grid)
    q = interpolate(b, bt, bp, grid)
    anglea = interpolate(a, at, aa, grid)
    angleb = interpolate(b, bt, ba, grid)
    distance = np.linalg.norm(p - q, axis=1)
    angles = np.max(np.abs((angleb - anglea + 180) % 360 - 180), axis=1)
    valid = np.isfinite(distance) & np.isfinite(angles)
    if not valid.any():
        raise ValueError("No telemetry pairs within gap bound")
    sections = {}
    for lo, hi in (
        (1, 120),
        (121, 180),
        (181, 220),
        (221, 260),
        (261, 290),
        (291, 318),
    ):
        mask = valid & (grid >= lo) & (grid <= hi)
        if mask.any():
            sections[f"{lo}-{hi}"] = {
                "mean_position_distance": float(distance[mask].mean()),
                "maximum_position_distance": float(distance[mask].max()),
                "maximum_wrapped_angle_difference": float(angles[mask].max()),
            }
    return {
        "grid_rows": int(valid.sum()),
        "excluded_interpolation_gaps": int((~valid).sum()),
        "first_three_rows_angle_gt_0_5_degrees": first_sustained(grid, angles, 0.5),
        "first_three_rows_angle_gt_2_degrees": first_sustained(grid, angles, 2),
        "first_three_rows_position_gt_1_unit": first_sustained(grid, distance, 1),
        "first_three_rows_position_gt_8_units": first_sustained(grid, distance, 8),
        "maximum_position_distance": float(distance[valid].max()),
        "maximum_wrapped_angle_difference": float(angles[valid].max()),
        "sections": sections,
        "samples": [
            {
                "source_row": int(row),
                "position_distance": float(d),
                "wrapped_angle_difference": float(v),
            }
            for row, d, v, ok in zip(grid, distance, angles, valid)
            if ok
        ],
    }


def inspect_map_metadata(path):
    """Fingerprint only; model bounds are not a verified player-hull touch test."""
    path = Path(path)
    with path.open("rb") as handle:
        header = handle.read(8)
    if len(header) != 8:
        raise ValueError("Truncated map header")
    magic, version = struct.unpack("<4sI", header)
    if magic != b"VBSP":
        raise ValueError("Unexpected map format")
    return {
        "map_sha256": sha256(path),
        "bsp_version": version,
        "goal_models": [],
        "status": "collision_and_trigger_overlap_unverified",
        "limit": "Replay telemetry and video do not provide frame-perfect player-hull/brush overlap; no trigger malfunction or exact clearance is inferred",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-file", type=Path)
    args = parser.parse_args()
    if len(args.session) != 2:
        raise ValueError("Exactly two historical pairs for bounded repeat analysis")
    if args.output.exists():
        raise FileExistsError(args.output)
    data = {}
    identities = {}
    source_hashes = set()
    source_directories = set()
    for i, session in enumerate(args.session):
        report = json.loads((session / "report.json").read_text())
        if report.get("status") != "completed_pending_review":
            raise ValueError("Completed historical pair required")
        source_directories.add(report["source"])
        for attempt in report["attempts"]:
            path = Path(attempt["log"])
            records = read_records(path)
            review = summarize(records)
            if review["invalid_evidence"] or review["unknown_evidence"]:
                raise ValueError("Invalid/unknown replay evidence")
            source_hashes.add(review["source_manifest_sha256"])
            key = f"{i}_{attempt['encoding']}"
            data[key] = records
            identities[key] = {
                "path": str(path.resolve()),
                "sha256": sha256(path),
                "outcome": review["outcome"],
            }
    if len(source_hashes) != 1 or len(data) != 4:
        raise ValueError("Historical cohort/source mismatch")
    if len(source_directories) != 1:
        raise ValueError("Historical source directory mismatch")
    source = load_source(next(iter(source_directories)))
    if source["manifest_sha256"] != next(iter(source_hashes)):
        raise ValueError("Historical source changed")
    if (
        args.map_file
        and sha256(args.map_file) != source["metadata"]["oracle"]["map_sha256"]
    ):
        raise ValueError("Exploratory map differs from frozen oracle map")
    comparisons = {}
    for a, b in (
        ("0_raw", "0_binned"),
        ("1_raw", "1_binned"),
        ("0_raw", "1_raw"),
        ("0_binned", "1_binned"),
    ):
        comparisons[a + "__" + b] = {
            name: compare(data[a], data[b], phase) for name, phase in PHASES.items()
        }
    latency = {}
    for name, records in data.items():
        values = [
            1000 * (r["received_monotonic"] - r["requested_monotonic"])
            for r in records
            if r.get("type") == "camera_response" and not r.get("error")
        ]
        latency[name] = dict(
            zip(
                ("minimum_ms", "median_ms", "p95_ms", "maximum_ms"),
                map(float, np.percentile(values, [0, 50, 95, 100])),
            )
        )
    endpoints = {
        name: next(
            r["position"]
            for r in reversed(records)
            if r.get("type") == "camera_response"
            and vector(r.get("position"))
            and not r.get("error")
        )
        for name, records in data.items()
    }
    trajectories = {}
    for name, records in data.items():
        x, t, xyz, angles = series(records, 0.5)
        trajectories[name] = [
            dict(source_row=float(i), position=p.tolist(), angles=a.tolist())
            for i, p, a in zip(x, xyz, angles)
        ]
    result = {
        "last_logged_positions_not_exact_touch_points": endpoints,
        "midpoint_trajectories": trajectories,
        "schema": "shionn_quantization_route_sensitivity_v1",
        "source_manifest_sha256": next(iter(source_hashes)),
        "historical_non_counterbalanced": True,
        "exploratory_goal_bounds": inspect_map_metadata(args.map_file)
        if args.map_file
        else None,
        "logs": identities,
        "camera_query_latency": latency,
        "comparisons": comparisons,
        "limits": [
            "Request/midpoint/reply are sensitivity conventions, not measured engine sample times",
            "No extrapolation or interpolation across query gaps over200ms",
            "Angle unwrap assumes no unobserved full rotations between samples",
            "Historical raw-first order and one chamber/source do not establish generalization",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "comparisons": len(comparisons)}))


if __name__ == "__main__":
    main()
