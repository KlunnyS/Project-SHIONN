"""Summarize screenshot-memory reacquisition attempts from run_imitation JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _memory(record: dict[str, Any], target: str) -> dict[str, Any]:
    policy = record.get("policy")
    if not isinstance(policy, dict):
        return {}
    memory = policy.get("visual_memory")
    if not isinstance(memory, dict):
        return {}
    if target == "cube":
        value = memory.get("cube")
        return value if isinstance(value, dict) else {}
    return memory


def _visual_memory(record: dict[str, Any]) -> dict[str, Any]:
    policy = record.get("policy")
    if not isinstance(policy, dict):
        return {}
    memory = policy.get("visual_memory")
    return memory if isinstance(memory, dict) else {}
def _target_visible(record: dict[str, Any], target: str) -> bool:
    memory = _memory(record, target)
    if target == "cube":
        return memory.get("visible") is True
    return memory.get("button_visible") is True


def _scan_updates(record: dict[str, Any], target: str) -> int:
    memory = _visual_memory(record)
    key = "cube_reacquisition_updates" if target == "cube" else "reacquisition_updates"
    value = memory.get(key, 0)
    return value if type(value) is int and value >= 0 else 0


def _scan_active(record: dict[str, Any], target: str, action: Any) -> bool:
    memory = _visual_memory(record)
    key = "cube_reacquisition_active" if target == "cube" else "reacquisition_active"
    if type(memory.get(key)) is bool:
        return memory[key]
    # Backward compatibility for logs created before explicit active flags.
    return (
        _scan_updates(record, target) > 0
        and isinstance(action, dict)
        and bool(action.get("mouse_dx"))
    )


def _stationary(action: Any) -> bool:
    if not isinstance(action, dict):
        return False
    return not any(
        action.get(key, 0)
        for key in ("move_w", "move_a", "move_s", "move_d", "jump", "use",
                    "fire_left", "fire_right")
    )


def _elapsed(record: dict[str, Any]) -> float | None:
    value = record.get("elapsed_seconds")
    return float(value) if isinstance(value, (int, float)) else None


def summarize_target(records: list[dict[str, Any]], target: str) -> dict[str, Any]:
    """Group consecutive memory-search ticks and label cue-return outcomes."""
    attempts: list[dict[str, Any]] = []
    visible_cues = [
        record for record in records
        if record.get("type") == "tick" and _target_visible(record, target)
    ]
    active: dict[str, Any] | None = None

    def finish(outcome: str, record: dict[str, Any] | None = None) -> None:
        nonlocal active
        if active is None:
            return
        if record is not None:
            end_time = _elapsed(record)
            start_time = active.get("start_elapsed_seconds")
            if end_time is not None and isinstance(start_time, (int, float)):
                active["end_elapsed_seconds"] = end_time
                active["elapsed_seconds"] = round(end_time - start_time, 4)
        active["outcome"] = outcome
        attempts.append(active)
        active = None

    for record in records:
        if record.get("type") != "tick":
            continue
        updates = _scan_updates(record, target)
        memory = _visual_memory(record)
        stop_key = "cube_reacquisition_stop" if target == "cube" else "reacquisition_stop"
        stop_reason = memory.get(stop_key)
        policy = record.get("policy")
        policy_stop = policy.get("approach_stop") if isinstance(policy, dict) else None
        tick = record.get("tick")
        elapsed = _elapsed(record)
        action = record.get("action")
        searching = _scan_active(record, target, action)

        if searching and active is None:
            active = {
                "start_tick": tick,
                "start_elapsed_seconds": elapsed,
                "active_scan_ticks": 0,
                "active_mouse_ticks": 0,
                "stationary_ticks": 0,
                "max_updates": updates,
            }
        if active is not None:
            if searching:
                active["active_scan_ticks"] += 1
                active["max_updates"] = max(active["max_updates"], updates)
                active["stationary_ticks"] += int(_stationary(action))
                if isinstance(action, dict) and action.get("mouse_dx"):
                    active["active_mouse_ticks"] += 1
            active["end_tick"] = tick

            if stop_reason == "target_lost":
                finish("search_budget_exhausted", record)
            elif _target_visible(record, target):
                finish("visual_cue_returned", record)
            elif policy_stop:
                finish("interrupted_by_policy_stop", record)
            elif not searching and updates == 0:
                # A scan can be reset by a cue even if the stop field is absent.
                finish("scan_reset_without_visible_cue", record)

    finish("log_ended_during_scan")
    return {
        "target": target,
        "memory_visible_cue_tick_count": len(visible_cues),
        "first_memory_visible_cue": (
            {
                "tick": visible_cues[0].get("tick"),
                "elapsed_seconds": _elapsed(visible_cues[0]),
            }
            if visible_cues else None
        ),
        "attempt_count": len(attempts),
        "visual_cue_returned_count": sum(a["outcome"] == "visual_cue_returned" for a in attempts),
        "search_budget_exhausted_count": sum(a["outcome"] == "search_budget_exhausted" for a in attempts),
        "attempts": attempts,
        "interpretation": (
            "A returned cue is a detector/memory event only. It does not prove target identity; "
            "review the corresponding video. A missing scan is not evidence that the target was visible."
        ),
    }


def analyze(path: Path) -> dict[str, Any]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metadata = next((r for r in records if r.get("type") == "metadata"), {})
    tick_records = [r for r in records if r.get("type") == "tick"]
    memory_diagnostic_ticks = sum(
        isinstance((r.get("policy") or {}).get("visual_memory"), dict)
        for r in tick_records
        if isinstance(r.get("policy"), dict)
    )
    cube_memory_diagnostic_ticks = sum(
        isinstance(
            r.get("policy", {}).get("visual_memory", {}).get("cube"), dict
        )
        for r in tick_records
        if isinstance(r.get("policy"), dict)
        and isinstance(r["policy"].get("visual_memory"), dict)
    )
    warnings = []
    if metadata.get("cube_visual_memory") is True and tick_records and not memory_diagnostic_ticks:
        warnings.append("memory variant selected but no per-tick visual_memory diagnostics were logged")
    if metadata.get("cube_visual_memory") is True and not metadata.get("policy_source_sha256"):
        warnings.append("memory variant selected but controller source fingerprints are absent")
    if memory_diagnostic_ticks and not cube_memory_diagnostic_ticks:
        warnings.append("per-tick logs predate cube-memory diagnostics; cube cue metrics are unavailable")
    return {
        "log": str(path),
        "metadata": {
            key: metadata.get(key)
            for key in ("map", "policy_kind", "controller_class", "cube_visual_memory",
                        "checkpoint", "checkpoint_sha256", "policy_source_sha256")
            if key in metadata
        },
        "cube": summarize_target(records, "cube"),
        "pressure_button": summarize_target(records, "pressure_button"),
        "tick_count": len(tick_records),
        "memory_diagnostic_tick_count": memory_diagnostic_ticks,
        "cube_memory_diagnostic_tick_count": cube_memory_diagnostic_ticks,
        "warnings": warnings,
        "terminal": next((r for r in reversed(records) if r.get("type") == "terminal"), None),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="One or more run_imitation JSONL logs")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if args.output is not None:
        output = args.output.resolve()
        if any(path.resolve() == output for path in args.logs):
            parser.error("--output must not overwrite an input attempt log")
    report = {
        "schema": "shionn_visual_reacquisition_summary_v1",
        "purpose": "Offline event summary of screenshot-memory search from policy logs.",
        "runs": [analyze(path) for path in args.logs],
        "limitations": [
            "A trusted visual cue is not a human-verified object identity.",
            "The report does not establish closed-loop benefit or compare matched runs automatically.",
            "Review video, controller fingerprints, reset conditions, and failures before interpreting results.",
        ],
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
