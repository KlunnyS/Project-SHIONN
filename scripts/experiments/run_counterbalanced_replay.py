"""Prepare/freeze eight guarded replay attempts; execute only with --execute."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import shlex
import sys
from datetime import datetime
from pathlib import Path

from scripts.analysis.analyze_expert_replay import summarize
from experimental_mouse_decoder import load_candidate
from expert_action_replay import load_source
from models.imitation.visual_targets import sha256
from run_expert_replay import command

ORDER = (("raw", "binned"), ("binned", "raw"), ("binned", "raw"), ("raw", "binned"))
ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = (
    "scripts/experiments/run_counterbalanced_replay.py",
    "run_expert_replay.py",
    "run_imitation.py",
    "expert_action_replay.py",
    "experimental_mouse_decoder.py",
    "replay_input_guard.py",
    "wrapper.py",
    "live_input_telemetry.py",
    "recorder.py",
    "run_model_sequence.py",
    "registered_starts.py",
    "scripts/analysis/analyze_counterbalanced_replay.py",
    "scripts/analysis/analyze_quantization_route.py",
    "episode_events.py",
    "focus_guard.py",
    "policy_decision_rate.py",
    "models/imitation/mouse_bins.py",
)


def read_records(path):
    path = Path(path)
    if path.stat().st_size > 40 * 1024 * 1024:
        raise ValueError("Reference log exceeds bound")
    records = []
    with path.open() as handle:
        for line in handle:
            records.append(json.loads(line))
            if len(records) > 10000:
                raise ValueError("Reference record bound exceeded")
    return records


def event_script_fingerprints(source):
    root = (
        Path(source["metadata"]["oracle"]["map_file"]).parent.parent
        / "scripts"
        / "vscripts"
    )
    if not (root / "shionn_events.nut").is_file():
        raise ValueError("Declared installed event script is missing")
    return {
        str((root / name).resolve()): sha256(root / name)
        for name in ("shionn_events.nut", "shionn_waypoints.nut")
        if (root / name).is_file()
    }


def environment_versions():
    result = {"python": sys.version}
    for name in ("numpy", "torch", "evdev", "opencv-python", "opencv-python-headless"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def build_plan(episode, reference, manifest=None, candidate=None):
    source = load_source(episode)
    records = read_records(reference)
    review = summarize(records)
    if (
        review["encoding"] != "raw"
        or review["outcome"] != "goal_reached"
        or review["source_manifest_sha256"] != source["manifest_sha256"]
        or review["invalid_evidence"]
        or review["unknown_evidence"]
    ):
        raise ValueError(
            "Clean successful raw reference for this exact source is required"
        )
    if (manifest is None) != (candidate is None):
        raise ValueError("Candidate manifest/id required together")
    decoder = None
    if manifest is not None:
        _, decoder = load_candidate(manifest, candidate, source)
    return {
        "schema": "shionn_counterbalanced_replay_plan_v1",
        "source": source["directory"],
        "source_manifest_sha256": source["manifest_sha256"],
        "raw_reference": str(Path(reference).resolve()),
        "raw_reference_sha256": sha256(Path(reference)),
        "experimental_decoder": decoder,
        "order": [list(pair) for pair in ORDER],
        "fps": 24,
        "source_frames": len(source["actions"]),
        "release_tail_ticks": 12,
        "maximum_action_seconds_per_attempt": len(source["actions"]) / 24 + 1.5,
        "code_sha256": {
            name: sha256(ROOT / name) for name in CODE_FILES
        },
        "installed_event_scripts": event_script_fingerprints(source),
        "environment_versions": environment_versions(),
        "input_guard_required": True,
        "training_approved": False,
        "historical_trials_included": False,
        "interpretation": "Fixed counterbalanced order; keep valid noncompletion outcomes. Abort on invalid capture/control/source evidence. Historical raw-first trials are reference only.",
    }


def commands(plan, session):
    source = load_source(plan["source"])
    result = []
    for pair_index, pair in enumerate(ORDER, 1):
        for slot, encoding in enumerate(pair, 1):
            directory = session / f"{pair_index:02d}_{slot}_{encoding}"
            cmd = command(source, encoding, directory) + ["--replay-input-guard"]
            if encoding == "binned" and plan["experimental_decoder"] is not None:
                decoder = plan["experimental_decoder"]
                cmd += [
                    "--replay-decoder-manifest",
                    decoder["manifest"],
                    "--replay-decoder-id",
                    decoder["candidate_id"],
                ]
            result.append(
                {
                    "pair": pair_index,
                    "slot": slot,
                    "encoding": encoding,
                    "directory": str(directory),
                    "command": cmd,
                }
            )
    return result


def revalidate(plan):
    decoder = plan.get("experimental_decoder")
    current = build_plan(
        plan["source"],
        plan["raw_reference"],
        decoder["manifest"] if decoder else None,
        decoder["candidate_id"] if decoder else None,
    )
    if current != plan:
        raise ValueError(
            "Frozen experiment source, code, reference or candidate changed"
        )


def verify_attempt_provenance(plan, attempt, records, log):
    if not Path(log).resolve().is_relative_to(Path(attempt["directory"]).resolve()):
        raise ValueError("Attempt log is outside its exclusive output directory")
    metadata = next((r for r in records if r.get("type") == "metadata"), {})
    identity = metadata.get("expert_replay", {})
    if (
        metadata.get("policy_kind") != "expert_replay"
        or identity.get("encoding") != attempt["encoding"]
        or identity.get("source_manifest_sha256") != plan["source_manifest_sha256"]
        or metadata.get("replay_input_guard_requested") is not True
    ):
        raise ValueError("Attempt source/condition/input-guard provenance mismatch")
    expected = plan["experimental_decoder"] if attempt["encoding"] == "binned" else None
    actual = identity.get("experimental_decoder")
    if expected is None:
        if actual is not None:
            raise ValueError("Unexpected experimental decoder")
    elif not actual or any(
        actual.get(k) != expected.get(k)
        for k in ("manifest_sha256", "candidate_id", "mode")
    ):
        raise ValueError("Attempt decoder provenance mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path)
    parser.add_argument("--raw-reference", type=Path)
    parser.add_argument("--decoder-manifest", type=Path)
    parser.add_argument("--decoder-id")
    parser.add_argument("--write-plan", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--recording-root",
        type=Path,
        default=Path("model_attempts/expert_oracle_20261117/counterbalanced"),
    )
    args = parser.parse_args(argv)
    if args.plan:
        if any(
            (
                args.episode,
                args.raw_reference,
                args.decoder_manifest,
                args.decoder_id,
                args.write_plan,
            )
        ):
            parser.error("--plan is exclusive with plan-building inputs")
        plan = json.loads(args.plan.read_text())
        revalidate(plan)
    else:
        if not args.episode or not args.raw_reference:
            parser.error("Provide --episode and --raw-reference")
        if args.execute:
            parser.error("Execute only an explicitly saved --plan")
        plan = build_plan(
            args.episode, args.raw_reference, args.decoder_manifest, args.decoder_id
        )
    if args.write_plan:
        args.write_plan.parent.mkdir(parents=True, exist_ok=True)
        with args.write_plan.open("x") as handle:
            json.dump(plan, handle, indent=2)
            handle.write("\n")
    source = load_source(plan["source"])
    root = args.recording_root.resolve()
    protected = [
        Path(source["directory"]).resolve(),
        Path(source["metadata"]["oracle"]["checkpoint"]).resolve().parent,
    ]
    if any(root.is_relative_to(p) for p in protected):
        raise ValueError("Experiment output overlaps input")
    session = root / datetime.now().strftime("counterbalanced_%Y%m%d_%H%M%S_%f")
    attempts = commands(plan, session)
    if not args.execute:
        print(
            json.dumps(
                {
                    "mode": "plan_only_no_gameplay",
                    "attempts": len(attempts),
                    "plan": str(args.write_plan or args.plan),
                    "commands": [shlex.join(a["command"]) for a in attempts],
                    "maximum_total_action_seconds": len(attempts)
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
        "schema": "shionn_counterbalanced_replay_report_v1",
        "plan": plan,
        "plan_file": str(args.plan.resolve()),
        "plan_sha256": sha256(args.plan),
        "status": "running",
        "attempts": [],
        "training_approved": False,
        "neural_policy_used": False,
    }

    def write():
        temp = session / "report.tmp.json"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(session / "report.json")

    write()
    print(f"Counterbalanced experiment: {session}", flush=True)
    try:
        with persistent_virtual_mouse(True) as mouse:
            for attempt in attempts:
                revalidate(plan)
                print(
                    f"Pair{attempt['pair']} slot{attempt['slot']}: {attempt['encoding']}; hands off",
                    flush=True,
                )
                code = run_persistent_attempt(attempt["command"], mouse)
                reason, log, video = inspect_attempt(Path(attempt["directory"]))
                item = {k: v for k, v in attempt.items() if k != "command"}
                item.update(
                    returncode=code,
                    outcome=reason,
                    log=str(log) if log else None,
                    video=str(video) if video else None,
                    log_sha256=sha256(log) if log else None,
                )
                report["attempts"].append(item)
                write()
                revalidate(plan)
                if (
                    code != 0
                    or reason
                    not in ("goal_reached", "expert_replay_exhausted", "episode_failed")
                    or log is None
                ):
                    report["status"] = "stopped_invalid_or_interrupted"
                    write()
                    return 1
                records = read_records(log)
                verify_attempt_provenance(plan, attempt, records, log)
                review = summarize(records)
                ownership = [
                    r.get("status")
                    for r in records
                    if r.get("type") == "replay_input_ownership"
                ]
                if (
                    review["invalid_evidence"]
                    or review["unknown_evidence"]
                    or "verified_until_control_end" not in ownership
                ):
                    report["status"] = "stopped_invalid_or_unknown_evidence"
                    write()
                    return 1
        report["status"] = "completed_pending_review"
        write()
    except BaseException as error:
        report.update(
            status="stopped_invalid_or_interrupted",
            error=f"{type(error).__name__}: {error}",
        )
        write()
        raise
    print(f"Finished; review all eight outcomes: {session}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
