"""Plan-only by default: normal vs synthetic125ms terminal movement margin."""

from __future__ import annotations

import argparse
import json
import math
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

HOLD_TICKS = (0, 3, 3, 0)


def prepare(episode, reference):
    plan = build_plan(episode, reference)
    source = load_source(episode)
    final = source["actions"][-1]
    if final["move_w"] != 1 or any(
        final[k]
        for k in (
            "move_a",
            "move_s",
            "move_d",
            "jump",
            "use",
            "fire_left",
            "fire_right",
        )
    ):
        raise ValueError("This probe requires a final forward-only held keyboard state")
    plan.update(
        schema="shionn_terminal_margin_plan_v1",
        order=list(HOLD_TICKS),
        probe_code_sha256=sha256(Path(__file__)),
        synthetic_actions_not_expert=True,
        hypothesis="Fixed termination margin affects completion on this source",
        clear_inputs_fixed=True,
        release_tail_ticks=12,
    )
    return plan


def commands(plan, session):
    source = load_source(plan["source"])
    result = []
    for index, hold in enumerate(HOLD_TICKS, 1):
        directory = session / f"{index:02d}_hold{hold}"
        cmd = command(source, "binned", directory) + [
            "--replay-input-guard",
            "--replay-clear-inputs",
            "--replay-terminal-hold-ticks",
            str(hold),
        ]
        result.append(
            {
                "index": index,
                "terminal_hold_ticks": hold,
                "encoding": "binned",
                "directory": str(directory),
                "command": cmd,
            }
        )
    return result


def validate_attempt(plan, item, records, log):
    verify_attempt_provenance(plan, item, records, log)
    metadata = next(r for r in records if r.get("type") == "metadata")["expert_replay"]
    hold = item["terminal_hold_ticks"]
    if metadata.get("terminal_hold_ticks") != hold or metadata.get(
        "synthetic_terminal_extension"
    ) != bool(hold):
        raise ValueError("Synthetic terminal extension provenance mismatch")
    review = summarize(records, allow_terminal_hold=True)
    if review["invalid_evidence"] or review["unknown_evidence"]:
        raise ValueError("Invalid capture/control evidence")
    ticks = [r for r in records if r.get("type") == "tick"]
    source = [r for r in ticks if r["policy"]["expert_replay"]["phase"] == "source"]
    if [r["policy"]["expert_replay"]["source_frame"] for r in source] != list(
        range(plan["source_frames"])
    ):
        raise ValueError("Complete unchanged source sequence required")
    phases = [r["policy"]["expert_replay"]["phase"] for r in ticks]
    expected = (
        ["source"] * plan["source_frames"]
        + ["terminal_hold"] * hold
        + ["release_tail"] * 12
    )
    if phases != expected[: len(phases)] or len(phases) > len(expected):
        raise ValueError("Unexpected extension/release sequence")
    final = source[-1]["action"]
    previous_time = source[-1]["action_started_monotonic"]
    first_submission = source[0]["action_started_monotonic"]
    for index, row in enumerate(ticks[len(source) :], start=len(source)):
        detail = row["policy"]["expert_replay"]
        submitted = row.get("action_started_monotonic")
        drift = detail.get("timing_drift_seconds")
        if (
            detail.get("source_frame", "missing") is not None
            or detail.get("source_raw_action", "missing") is not None
        ):
            raise ValueError("Synthetic/tail action incorrectly claims source identity")
        if (
            type(submitted) not in (int, float)
            or not math.isfinite(submitted)
            or submitted - previous_time < 1 / 48
            or type(drift) not in (int, float)
            or not math.isfinite(drift)
            or abs(drift) > 0.125
            or abs((submitted - first_submission) - index / 24) > 0.125
        ):
            raise ValueError("Invalid synthetic/tail action scheduling")
        previous_time = submitted
        action = row["action"]
        is_hold = row["policy"]["expert_replay"]["phase"] == "terminal_hold"
        expected_action = {
            k: (
                final[k]
                if is_hold and k in ("move_w", "move_a", "move_s", "move_d")
                else 0
            )
            for k in final
        }
        if action != expected_action or row.get("action_applied") is not True:
            raise ValueError("Unexpected or unapplied synthetic action")
        timing = row.get("frame_timing", {})
        age = timing.get("age_at_action_seconds")
        if (
            age is None
            or not 0 <= age <= 0.25
            or row.get("desktop_sample", {}).get("portal_focused") is not True
        ):
            raise ValueError("Invalid extension capture/focus")
    states = [
        r.get("status") for r in records if r.get("type") == "replay_input_ownership"
    ]
    if not {"armed_physical_controls_released", "verified_until_control_end"}.issubset(
        states
    ):
        raise ValueError("Missing input ownership")
    release = [
        r
        for r in records
        if r.get("type") == "replay_reset" and r.get("phase") == "input_release"
    ]
    if len(release) != 1 or release[0].get("submitted") is not True:
        raise ValueError("Explicit release required in both arms")
    return review


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--episode", type=Path)
    p.add_argument("--raw-reference", type=Path)
    p.add_argument("--write-plan", type=Path)
    p.add_argument("--plan", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument(
        "--recording-root",
        type=Path,
        default=Path("model_attempts/terminal_margin_probe_20261117"),
    )
    a = p.parse_args(argv)
    if a.plan:
        if a.episode or a.raw_reference or a.write_plan:
            p.error("--plan is exclusive")
        plan = json.loads(a.plan.read_text())
        if prepare(plan["source"], plan["raw_reference"]) != plan:
            raise ValueError("Frozen terminal-margin plan changed")
    else:
        if a.execute:
            p.error("Execution requires a saved --plan")
        if not a.episode or not a.raw_reference:
            p.error("Provide episode and raw reference")
        plan = prepare(a.episode, a.raw_reference)
    source = load_source(plan["source"])
    root = a.recording_root.resolve()
    if any(
        root.is_relative_to(d)
        for d in (
            Path(source["directory"]).resolve(),
            Path(source["metadata"]["oracle"]["checkpoint"]).resolve().parent,
        )
    ):
        raise ValueError("Output overlaps source/checkpoint")
    if a.write_plan:
        a.write_plan.parent.mkdir(parents=True, exist_ok=True)
        with a.write_plan.open("x") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
    session = root / datetime.now().strftime("terminal_margin_%Y%m%d_%H%M%S_%f")
    items = commands(plan, session)
    if not a.execute:
        print(
            json.dumps(
                {
                    "mode": "plan_only_no_gameplay",
                    "attempts": 4,
                    "extra_movement_ticks": list(HOLD_TICKS),
                    "extra_ms": 125,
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
        "schema": "shionn_terminal_margin_report_v1",
        "plan": plan,
        "plan_file": str(a.plan.resolve()),
        "plan_sha256": sha256(a.plan),
        "status": "running",
        "attempts": [],
        "training_approved": False,
    }

    def write():
        temp = session / "report.tmp.json"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(session / "report.json")

    write()
    print(f"Terminal-margin diagnostic: {session}", flush=True)
    try:
        with persistent_virtual_mouse(True) as mouse:
            for item in items:
                if prepare(plan["source"], plan["raw_reference"]) != plan:
                    raise ValueError("Frozen plan changed")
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
                print(
                    f"Attempt {item['index']}/4, extra hold {item['terminal_hold_ticks'] / 24:.3f}s: {reason}",
                    flush=True,
                )
                if (
                    code
                    or not log
                    or reason
                    not in ("goal_reached", "expert_replay_exhausted", "episode_failed")
                ):
                    raise ValueError("Invalid or interrupted block")
                review = validate_attempt(plan, item, read_records(log), log)
                if review["outcome"] != reason:
                    raise ValueError("Inconsistent outcome")
                if prepare(plan["source"], plan["raw_reference"]) != plan:
                    raise ValueError("Frozen plan changed during attempt")
        report["status"] = "completed_pending_review"
        write()
    except BaseException as error:
        report.update(
            status="stopped_invalid_or_interrupted",
            error=f"{type(error).__name__}: {error}",
        )
        write()
        raise
    print(
        f"Finished: {session}; diagnostic only, no historical scores changed",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
