"""Replay a vertical pickup-aim deadband against fixed logged observations.

This is an offline rethreshold only: candidate commands do not affect later
observations. It cannot estimate the live closed-loop effect of a deadband.
"""

import argparse
import json
import math
from pathlib import Path


DEFAULT_DEADBAND = 0.045
DEFAULT_CONTROL = 0.035


def sign_reversals(values):
    signs = [1 if value > 0 else -1 for value in values if value]
    return sum(left != right for left, right in zip(signs, signs[1:])), len(signs)


def analyze_attempt(path: Path, *, deadband=DEFAULT_DEADBAND) -> dict:
    if not math.isfinite(deadband) or not DEFAULT_CONTROL < deadband <= 0.20:
        raise ValueError("deadband must be greater than 0.035 and at most 0.20")
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON on line {line_number}") from exc
        if record.get("type") != "tick":
            continue
        policy = record.get("policy", {})
        if not policy.get("pickup_aim_active"):
            continue
        cube = policy.get("cube", {})
        y = cube.get("y")
        if not isinstance(y, (int, float)) or not math.isfinite(y):
            raise ValueError(f"missing finite cube y on pickup-aim tick {record.get('tick')}")
        action = record.get("action", {})
        dy = action.get("mouse_dy", 0) or 0
        if type(dy) not in (int, float) or not math.isfinite(dy):
            raise ValueError(f"invalid mouse_dy on pickup-aim tick {record.get('tick')}")
        rows.append((record.get("tick"), y, dy))

    control = [dy for _, _, dy in rows]
    candidate = [0 if abs(y - 0.5) <= deadband else dy for _, y, dy in rows]
    control_reversals, control_nonzero = sign_reversals(control)
    candidate_reversals, candidate_nonzero = sign_reversals(candidate)
    return {
        "schema": "shionn_pickup_aim_deadband_replay_v1",
        "source_log": str(path),
        "replay_type": "fixed_observation_postfilter",
        "control_deadband": DEFAULT_CONTROL,
        "candidate_deadband": deadband,
        "pickup_aim_rows": len(rows),
        "control_nonzero_vertical_commands": control_nonzero,
        "candidate_nonzero_vertical_commands": candidate_nonzero,
        "suppressed_vertical_commands": sum(a != b for a, b in zip(control, candidate)),
        "control_sign_reversals": control_reversals,
        "candidate_sign_reversals": candidate_reversals,
        "limitations": [
            "Candidate commands are post-filtered from recorded commands against the same logged y observations.",
            "The replay does not simulate changed game observations, controller state, target loss, or task success.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt_log", type=Path)
    parser.add_argument("--deadband", type=float, default=DEFAULT_DEADBAND)
    args = parser.parse_args(argv)
    try:
        result = analyze_attempt(args.attempt_log, deadband=args.deadband)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Deadband replay failed: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
