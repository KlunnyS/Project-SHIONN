"""Summarize held-still horizontal camera-turn segments in puzzle action logs.

This is a read-only coverage audit. It does not infer camera gain or alter
recordings, labels, or training membership.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


CONTROL_COLUMNS = (
    "move_w", "move_a", "move_s", "move_d", "use", "fire_left", "fire_right",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_actions(path: Path, *, root: Path) -> dict:
    rows = []
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required = {"frame_idx", "mouse_dx", "mouse_dy", *CONTROL_COLUMNS}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing action columns {sorted(missing)}")
        for row_number, row in enumerate(reader, start=2):
            try:
                values = {key: int(row[key]) for key in required}
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{row_number}: non-integer action value") from exc
            rows.append(values)

    intervals = []
    current = []
    previous_frame = None
    for row in rows:
        frame = row["frame_idx"]
        mouse_only = (
            row["mouse_dx"] != 0
            and row["mouse_dy"] == 0
            and all(row[key] == 0 for key in CONTROL_COLUMNS)
        )
        contiguous = previous_frame is None or frame == previous_frame + 1
        if not mouse_only or not contiguous:
            if current:
                intervals.append(current)
                current = []
        if mouse_only:
            current.append(row)
        previous_frame = frame
    if current:
        intervals.append(current)

    episode_dir = path.parent
    metadata_path = episode_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    lengths = [len(interval) for interval in intervals]
    return {
        "episode_id": episode_dir.name,
        "map": metadata.get("map"),
        "actions_path": str(path.relative_to(root)),
        "actions_sha256": sha256_file(path),
        "action_rows": len(rows),
        "mouse_only_rows": sum(lengths),
        "intervals": [
            {
                "start_frame_idx": interval[0]["frame_idx"],
                "end_frame_idx": interval[-1]["frame_idx"],
                "rows": len(interval),
                "mouse_dx_sum": sum(row["mouse_dx"] for row in interval),
            }
            for interval in intervals
        ],
        "longest_interval": max(lengths, default=0),
    }


def analyze(root: Path) -> dict:
    action_files = sorted(root.glob("goal_reached/*/actions.csv"))
    if not action_files:
        raise ValueError(f"No goal_reached action files found under {root}")
    episodes = [summarize_actions(path, root=root) for path in action_files]
    return {
        "schema": "shionn_stationary_turn_coverage_v1",
        "method": {
            "mouse_only_row": (
                "mouse_dx != 0; mouse_dy, move_w/a/s/d, use, fire_left, and "
                "fire_right are zero"
            ),
            "interval": "Adjacent qualifying CSV rows with consecutive frame_idx values",
        },
        "episodes": episodes,
        "totals": {
            "episode_count": len(episodes),
            "action_rows": sum(row["action_rows"] for row in episodes),
            "mouse_only_rows": sum(row["mouse_only_rows"] for row in episodes),
            "longest_interval": max(row["longest_interval"] for row in episodes),
            "episodes_with_interval_at_least_3_rows": sum(
                any(interval["rows"] >= 3 for interval in row["intervals"])
                for row in episodes
            ),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes-root", type=Path,
        default=Path("model_attempts/human_layout_validation_v1"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.episodes_root.resolve()
    report = analyze(root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["totals"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
