"""Prepare four binned replays differing only in explicit boundary release."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from scripts.analysis.analyze_expert_replay import summarize
from expert_action_replay import load_source
from models.imitation.visual_targets import sha256
from scripts.experiments.run_counterbalanced_replay import (
    build_plan,
    read_records,
    verify_attempt_provenance,
)
from run_expert_replay import command

CONDITIONS = (False, True, True, False)


def probe_conditions(plan):
    values = tuple(plan.get("conditions", CONDITIONS))
    if any(type(value) is not bool for value in values) or values not in (
        CONDITIONS,
        tuple(not v for v in CONDITIONS),
    ):
        raise ValueError("Expected four ABBA or BAAB release conditions")
    return values


def plan_for(episode, reference, clear_first=False):
    plan = build_plan(episode, reference)
    conditions = tuple(not value for value in CONDITIONS) if clear_first else CONDITIONS
    plan.update(
        schema="shionn_reset_release_probe_v1",
        order=["clear" if value else "baseline" for value in conditions],
        conditions=list(conditions),
        hypothesis="Explicit release of unknown held inputs changes binned repeatability",
        probe_code_sha256=sha256(Path(__file__)),
    )
    return plan


def commands(plan, session):
    source = load_source(plan["source"])
    items = []
    for i, clear in enumerate(probe_conditions(plan), 1):
        directory = session / f"{i:02d}_{'clear' if clear else 'baseline'}"
        cmd = command(source, "binned", directory) + ["--replay-input-guard"]
        if clear:
            cmd += ["--replay-clear-inputs"]
        items.append(
            {
                "index": i,
                "clear_inputs": clear,
                "encoding": "binned",
                "directory": str(directory),
                "command": cmd,
            }
        )
    return items


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path)
    p.add_argument("--raw-reference", type=Path)
    p.add_argument("--write-plan", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--clear-first",
        action="store_true",
        help="Prepare reversed clear/baseline/baseline/clear order",
    )
    p.add_argument(
        "--recording-root",
        type=Path,
        default=Path("model_attempts/replay_reset_probe_20261117"),
    )
    args = p.parse_args(argv)
    if args.plan:
        if args.episode or args.raw_reference or args.write_plan or args.clear_first:
            p.error("--plan is exclusive")
        plan = json.loads(args.plan.read_text())
        if (
            plan_for(plan["source"], plan["raw_reference"], probe_conditions(plan)[0])
            != plan
        ):
            raise ValueError("Frozen reset probe changed")
    else:
        if args.execute:
            p.error("Execution requires a saved --plan")
        if not args.episode or not args.raw_reference:
            p.error("Provide episode and successful raw reference")
        plan = plan_for(args.episode, args.raw_reference, args.clear_first)
    root = args.recording_root.resolve()
    source = load_source(plan["source"])
    protected = [
        Path(source["directory"]).resolve(),
        Path(source["metadata"]["oracle"]["checkpoint"]).resolve().parent,
    ]
    if any(root.is_relative_to(p) for p in protected):
        raise ValueError("Output overlaps source/checkpoint")
    if args.write_plan:
        args.write_plan.parent.mkdir(parents=True, exist_ok=True)
        with args.write_plan.open("x") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
    session = root / datetime.now().strftime("release_probe_%Y%m%d_%H%M%S_%f")
    items = commands(plan, session)
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "plan_only_no_gameplay",
                    "attempts": 4,
                    "conditions": list(probe_conditions(plan)),
                    "action_seconds_maximum": 4
                    * plan["maximum_action_seconds_per_attempt"],
                },
                indent=2,
            )
        )
        return 0
    from run_model_sequence import (
        inspect_attempt,
        persistent_virtual_mouse,
        run_persistent_attempt,
    )

    session.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "shionn_reset_release_probe_report_v1",
        "plan": plan,
        "plan_file": str(args.plan.resolve()),
        "plan_sha256": sha256(args.plan),
        "attempts": [],
        "status": "running",
        "training_approved": False,
    }

    def write():
        temp = session / "report.tmp.json"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(session / "report.json")

    write()
    print(f"Reset release diagnostic: {session}", flush=True)
    try:
        with persistent_virtual_mouse(True) as mouse:
            for item in items:
                if (
                    plan_for(
                        plan["source"], plan["raw_reference"], probe_conditions(plan)[0]
                    )
                    != plan
                ):
                    raise ValueError("Frozen reset probe changed")
                code = run_persistent_attempt(item["command"], mouse)
                reason, log, video = inspect_attempt(Path(item["directory"]))
                entry = {k: v for k, v in item.items() if k != "command"}
                entry.update(
                    returncode=code,
                    outcome=reason,
                    log=str(log) if log else None,
                    video=str(video) if video else None,
                    log_sha256=sha256(log) if log else None,
                )
                report["attempts"].append(entry)
                write()
                if (
                    code
                    or reason
                    not in ("goal_reached", "expert_replay_exhausted", "episode_failed")
                    or not log
                ):
                    raise ValueError(
                        "Invalid or interrupted attempt; do not pool partial block"
                    )
                rows = read_records(log)
                verify_attempt_provenance(plan, item, rows, log)
                review = summarize(rows)
                states = [
                    r.get("status")
                    for r in rows
                    if r.get("type") == "replay_input_ownership"
                ]
                if (
                    review["invalid_evidence"]
                    or review["unknown_evidence"]
                    or "verified_until_control_end" not in states
                ):
                    raise ValueError("Invalid capture/control evidence")
                releases = [
                    r
                    for r in rows
                    if r.get("type") == "replay_reset"
                    and r.get("phase") == "input_release"
                ]
                if bool(releases) != item["clear_inputs"] or (
                    releases and not all(r["submitted"] for r in releases)
                ):
                    raise ValueError("Release condition mismatch")
                if (
                    plan_for(
                        plan["source"], plan["raw_reference"], probe_conditions(plan)[0]
                    )
                    != plan
                ):
                    raise ValueError("Frozen reset probe changed during attempt")
        report["status"] = "completed_pending_review"
        write()
    except BaseException as error:
        report.update(
            status="stopped_invalid_or_interrupted",
            error=f"{type(error).__name__}: {error}",
        )
        write()
        raise
    print(f"Finished: {session}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
