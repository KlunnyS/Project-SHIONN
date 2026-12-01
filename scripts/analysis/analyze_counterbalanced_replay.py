"""Review a frozen eight-attempt experiment; never promotes or controls anything."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.analysis.analyze_expert_replay import summarize
from scripts.analysis.analyze_quantization_route import PHASES, compare
from models.imitation.visual_targets import sha256
from scripts.experiments.run_counterbalanced_replay import ORDER, read_records, verify_attempt_provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    report_path = args.session / "report.json"
    report = json.loads(report_path.read_text())
    plan = report["plan"]
    if report.get("schema") != "shionn_counterbalanced_replay_report_v1":
        raise ValueError("Unexpected counterbalanced replay report schema")
    plan_file = Path(report.get("plan_file", ""))
    if not plan_file.is_file() or sha256(plan_file) != report.get("plan_sha256"):
        raise ValueError("Saved frozen plan is missing or its fingerprint changed")
    if json.loads(plan_file.read_text()) != plan:
        raise ValueError("Embedded replay plan differs from the saved frozen plan")
    if (
        plan.get("schema") != "shionn_counterbalanced_replay_plan_v1"
        or plan.get("order") != [list(pair) for pair in ORDER]
        or not plan.get("source_manifest_sha256")
        or not plan.get("raw_reference_sha256")
        or plan.get("input_guard_required") is not True
        or plan.get("training_approved") is not False
        or plan.get("historical_trials_included") is not False
    ):
        raise ValueError("Frozen plan is missing required provenance or control gates")
    expected = [
        (p, s, e) for p, pair in enumerate(ORDER, 1) for s, e in enumerate(pair, 1)
    ]
    if (
        report.get("status") != "completed_pending_review"
        or len(report["attempts"]) != 8
    ):
        raise ValueError(
            "Complete fixed eight-attempt block required; do not pool interrupted blocks"
        )
    seen = set()
    results = []
    pairs = {}
    for attempt, (pair, slot, encoding) in zip(report["attempts"], expected):
        if (attempt["pair"], attempt["slot"], attempt["encoding"]) != (
            pair,
            slot,
            encoding,
        ):
            raise ValueError("Counterbalanced order changed")
        log = Path(attempt["log"])
        digest = sha256(log)
        if digest != attempt["log_sha256"] or digest in seen:
            raise ValueError("Log changed or duplicated")
        seen.add(digest)
        records = read_records(log)
        verify_attempt_provenance(plan, attempt, records, log)
        review = summarize(records)
        if (
            review["outcome"] != attempt["outcome"]
            or review["invalid_evidence"]
            or review["unknown_evidence"]
        ):
            raise ValueError("Invalid or inconsistent attempt evidence")
        states = [
            r.get("status")
            for r in records
            if r.get("type") == "replay_input_ownership"
        ]
        if (
            "armed_physical_controls_released" not in states
            or "verified_until_control_end" not in states
        ):
            raise ValueError("Physical ownership evidence missing")
        results.append(
            {
                "pair": pair,
                "slot": slot,
                "encoding": encoding,
                **{k: v for k, v in review.items() if k != "camera_response_windows"},
            }
        )
        pairs.setdefault(pair, {})[encoding] = records
    counts = {
        encoding: {
            "goal_reached": sum(
                r["encoding"] == encoding and r["outcome"] == "goal_reached"
                for r in results
            ),
            "attempts": 4,
        }
        for encoding in ("raw", "binned")
    }
    drift = {
        str(pair): {
            name: compare(values["raw"], values["binned"], phase)
            for name, phase in PHASES.items()
        }
        for pair, values in pairs.items()
    }
    output = {
        "schema": "shionn_counterbalanced_review_v1",
        "report_sha256": sha256(report_path),
        "plan_sha256": report["plan_sha256"],
        "status": "pending_manual_video_and_route_review",
        "counts": counts,
        "attempts": results,
        "pair_drift": drift,
        "training_approved": False,
        "historical_trials_pooled": False,
        "control_gate": "raw4of4"
        if counts["raw"]["goal_reached"] == 4
        else "raw_control_not_reproducible",
        "limits": [
            "Single exposed source/chamber, counterbalanced order controls one confound",
            "Pending manual game-only video/route review; telemetry is not frame-perfect pose alignment",
            "No decoder/checkpoint promotion or training approval follows automatically",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(
        json.dumps(
            {"output": str(args.output), "counts": counts, "status": output["status"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
