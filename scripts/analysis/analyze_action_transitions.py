"""Read-only transition diagnostics from existing expert-comparison CSVs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from models.imitation.dataset import ACTION_COLUMNS
from models.imitation.visual_targets import sha256


def summarize(path: Path, *, max_rows=200000):
    if type(max_rows) is not int or not 1 <= max_rows <= 1000000:
        raise ValueError("Row budget must be 1..1000000")
    groups = {
        name: {
            "frames": 0,
            "binary_exact": 0,
            "dx_absolute_error": 0.0,
            "dy_absolute_error": 0.0,
            "predicted_mouse_idle": 0,
        }
        for name in [
            "first_observed_row",
            "binary_change",
            "binary_sustained",
            "mouse_onset",
            "mouse_direction_reversal",
        ]
    }
    previous = {}
    seen_closed = set()
    last_episode = None
    gaps = 0
    count = 0
    target_cohort = hashlib.sha256()
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"episode", "frame_idx"} | {
            prefix + k for prefix in ("expected_", "predicted_") for k in ACTION_COLUMNS
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Comparison CSV columns missing")
        for row in reader:
            count += 1
            if count > max_rows:
                raise ValueError("Comparison exceeds bounded row budget")
            episode = row["episode"]
            index = int(row["frame_idx"])
            if not episode or index < 0:
                raise ValueError("Invalid episode/frame identity")
            if last_episode is not None and episode != last_episode:
                seen_closed.add(last_episode)
            if episode in seen_closed:
                raise ValueError("Interleaved/repeated episode block")
            last_episode = episode
            expected = [float(row["expected_" + k]) for k in ACTION_COLUMNS]
            predicted = [float(row["predicted_" + k]) for k in ACTION_COLUMNS]
            if not all(math.isfinite(v) for v in expected + predicted):
                raise ValueError("Nonfinite action")
            if any(v not in (0, 1) for v in expected[:8] + predicted[:8]):
                raise ValueError("Invalid binary action")
            target_cohort.update(
                (
                    json.dumps([episode, index, expected], separators=(",", ":")) + "\n"
                ).encode()
            )
            old = previous.get(episode)
            selected = []
            if old is None:
                selected = ["first_observed_row"]
            else:
                if index <= old[0]:
                    raise ValueError("Duplicate/backwards frame index")
                if index != old[0] + 1:
                    gaps += 1
                else:
                    before = old[1]
                    selected.append(
                        "binary_change"
                        if expected[:8] != before[:8]
                        else "binary_sustained"
                    )
                    if before[8:] == [0, 0] and expected[8:] != [0, 0]:
                        selected.append("mouse_onset")
                    if any(a * b < 0 for a, b in zip(before[8:], expected[8:])):
                        selected.append("mouse_direction_reversal")
            for name in selected:
                group = groups[name]
                group["frames"] += 1
                group["binary_exact"] += int(expected[:8] == predicted[:8])
                group["dx_absolute_error"] += abs(expected[8] - predicted[8])
                group["dy_absolute_error"] += abs(expected[9] - predicted[9])
                group["predicted_mouse_idle"] += int(predicted[8:] == [0, 0])
            previous[episode] = (index, expected)
    if not count:
        raise ValueError("Empty comparison CSV")
    for group in groups.values():
        n = group["frames"]
        group["binary_exact_rate"] = group["binary_exact"] / n if n else None
        group["dx_mae"] = group.pop("dx_absolute_error") / n if n else None
        group["dy_mae"] = group.pop("dy_absolute_error") / n if n else None
        group["mouse_idle_rate"] = group["predicted_mouse_idle"] / n if n else None
    return {
        "source_csv": str(path),
        "source_sha256": sha256(path),
        "rows": count,
        "episodes": len(previous),
        "ordered_target_cohort_sha256": target_cohort.hexdigest(),
        "excluded_nonconsecutive_pairs": gaps,
        "groups": groups,
        "definitions": {
            "binary_change": "any of eight expected binary actions changes across consecutive same-episode rows",
            "mouse_onset": "both raw mouse axes zero then at least one nonzero",
            "first_observed_row": "not necessarily actual episode/spawn start; trimming may precede this CSV",
        },
        "limits": [
            "Saved prediction diagnostic only; no new model inference or training",
            "Frames are not independent trials; overlapping groups are not additive",
            "Transition weakness does not isolate visual-motion copycat causality",
            "Mouse-bin class transitions differ from raw onset/direction definitions",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, action="append", required=True)
    parser.add_argument("--max-rows", type=int, default=200000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = {
        "schema": "shionn_action_transition_review_v1",
        "reports": [summarize(p, max_rows=args.max_rows) for p in args.comparison],
    }
    result["identical_ordered_target_cohorts"] = (
        len({r["ordered_target_cohort_sha256"] for r in result["reports"]}) == 1
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"reports": len(result["reports"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
