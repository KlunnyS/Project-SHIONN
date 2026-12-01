"""Summarize release, visual confirmation, and independent button events."""

import argparse
import json
from pathlib import Path


def score_placement(records):
    carry_ticks = [
        (row, carry) for row in records if row["type"] == "tick"
        and (carry := (row.get("policy") or {}).get("carry"))
    ]
    releases = [
        (row, carry) for row, carry in carry_ticks
        if carry.get("release_age") == 0 and row.get("action", {}).get("use")
        and row.get("action_applied")
    ]
    release, release_info = releases[0] if releases else ({}, {})
    release_time = release.get("action_started_monotonic")
    events = [
        row for row in records if row["type"] == "puzzle_progress"
        and row.get("milestone") in ("button_activated", "button_released")
    ]
    before = [row for row in events if release_time is None or row["monotonic_seconds"] < release_time]
    after = [row for row in events if release_time is not None and row["monotonic_seconds"] >= release_time]
    visual = next((row for row, info in carry_ticks if info.get("placement_confirmed")), {})
    active_at_release = bool(release and before and before[-1]["milestone"] == "button_activated")
    active_at_end = bool(events and events[-1]["milestone"] == "button_activated")
    released_after_drop = any(row["milestone"] == "button_released" for row in after)
    summary = next((row for row in reversed(records) if row["type"] == "summary"), {})
    return {
        "pre_release_button_events": [[row["tick"], row["milestone"]] for row in before],
        "release_tick": release.get("tick"),
        "release_count": len(releases),
        "held_contact_observations_at_release": release_info.get("held_contact_stable"),
        "button_active_at_release": active_at_release,
        "post_release_button_events": [[row["tick"], row["milestone"]] for row in after],
        "visual_confirmation_tick": visual.get("tick"),
        "button_active_at_end": active_at_end,
        "button_deactivated_after_release": released_after_drop,
        "stop_reason": summary.get("stop_reason"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        print(json.dumps({"log": str(path), **score_placement(records)}))


if __name__ == "__main__":
    main()
