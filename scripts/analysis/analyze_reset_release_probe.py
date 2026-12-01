"""Read-only validation and timing-sensitive review of a four-attempt release probe."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from scripts.analysis.analyze_expert_replay import summarize
from scripts.analysis.analyze_quantization_route import PHASES, compare
from scripts.analysis.analyze_replay_order import inspect, video_review
from models.imitation.visual_targets import sha256
from scripts.experiments.run_counterbalanced_replay import read_records, verify_attempt_provenance
from scripts.experiments.run_reset_release_probe import probe_conditions


def validate_report(report):
    if (
        report.get("schema") != "shionn_reset_release_probe_report_v1"
        or report.get("status") != "completed_pending_review"
    ):
        raise ValueError("Complete reset-release probe required")
    plan = report["plan"]
    path = Path(report["plan_file"])
    if sha256(path) != report["plan_sha256"] or json.loads(path.read_text()) != plan:
        raise ValueError("Frozen plan changed")
    if (
        plan.get("schema") != "shionn_reset_release_probe_v1"
        or plan.get("training_approved") is not False
    ):
        raise ValueError("Invalid reset-release plan contract")
    expected = [(i, c, "binned") for i, c in enumerate(probe_conditions(plan), 1)]
    if [
        (a["index"], a["clear_inputs"], a["encoding"]) for a in report["attempts"]
    ] != expected:
        raise ValueError("Four fixed ABBA attempts required")
    return plan


def validate_attempt(plan, item, records):
    if sha256(Path(item["log"])) != item["log_sha256"]:
        raise ValueError("Attempt log changed")
    verify_attempt_provenance(plan, item, records, item["log"])
    review = summarize(records)
    if (
        review["invalid_evidence"]
        or review["unknown_evidence"]
        or review["outcome"] != item["outcome"]
    ):
        raise ValueError("Invalid outcome/capture/control evidence")
    ownership = [
        r.get("status") for r in records if r.get("type") == "replay_input_ownership"
    ]
    if not {"armed_physical_controls_released", "verified_until_control_end"}.issubset(
        ownership
    ):
        raise ValueError("Missing ownership evidence")
    releases = [
        r
        for r in records
        if r.get("type") == "replay_reset" and r.get("phase") == "input_release"
    ]
    if len(releases) != int(item["clear_inputs"]) or any(
        r.get("submitted") is not True for r in releases
    ):
        raise ValueError("Release condition mismatch")
    ticks = [
        r
        for r in records
        if r.get("type") == "tick" and r["policy"]["expert_replay"]["phase"] == "source"
    ]
    if [r["policy"]["expert_replay"]["source_frame"] for r in ticks] != list(
        range(plan["source_frames"])
    ):
        raise ValueError("Source action indices changed")
    return review


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = json.loads((args.session / "report.json").read_text())
    plan = validate_report(report)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    attempts = []
    all_records = []
    for item in report["attempts"]:
        records = read_records(item["log"])
        validity = validate_attempt(plan, item, records)
        all_records.append(records)
        result = inspect(records)
        reset = [r for r in records if r.get("type") == "replay_reset"]
        by_phase = {r["phase"]: r for r in reset}
        ticks = [r for r in records if r.get("type") == "tick"]
        first = ticks[0]["action_started_monotonic"]
        result.update(
            index=item["index"],
            clear_inputs=item["clear_inputs"],
            outcome=item["outcome"],
            validity=validity,
            reset_events=reset,
            reset_to_ready_seconds=by_phase["chamber_ready"]["monotonic_seconds"]
            - by_phase["map_command"]["monotonic_seconds"],
            ready_to_first_action_seconds=first
            - by_phase["chamber_ready"]["monotonic_seconds"],
            release_to_first_action_seconds=first
            - by_phase["input_release"]["finished_monotonic"]
            if item["clear_inputs"]
            else None,
            unknown_intervals=[
                "release_submission_to_engine_consumption",
                "render_exposure_to_frame_receipt",
                "engine_tick_phase",
            ],
            scheduler=[r for r in records if r.get("type") == "replay_scheduler"],
            first_frame_verification=[
                r for r in records if r.get("type") == "replay_start_frame"
            ],
            video=video_review(
                item["video"],
                len(ticks),
                args.output_dir / f"run_{item['index']:02d}_phases.jpg",
            ),
        )
        attempts.append(result)
    if len({a["source_actions_sha256"] for a in attempts}) != 1:
        raise ValueError("Source actions differ across release conditions")
    comparisons = {
        f"{i + 1}_vs_{j + 1}": {
            name: compare(all_records[i], all_records[j], phase)
            for name, phase in PHASES.items()
        }
        for i, j in itertools.combinations(range(4), 2)
    }
    output = {
        "schema": "shionn_reset_release_detailed_review_v1",
        "analyzer_sha256": sha256(Path(__file__)),
        "helper_sha256": {
            name: sha256(Path(name))
            for name in (
                "scripts/analysis/analyze_replay_order.py",
                "scripts/analysis/analyze_quantization_route.py",
                "scripts/analysis/analyze_expert_replay.py",
            )
        },
        "source_report_sha256": sha256(args.session / "report.json"),
        "plan_sha256": report["plan_sha256"],
        "attempts": attempts,
        "comparisons": comparisons,
        "training_approved": False,
        "limits": [
            "One failed baseline,three successes: no statistical causal attribution",
            "Camera query request/midpoint/reply sensitivity; exact trigger overlap and velocity unmeasured",
            "Same-codec open-loop repeatability is separate from quantization distortion and neural closed-loop performance",
        ],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps({"output": str(args.output_dir), "videos": 4, "pair_comparisons": 6})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
