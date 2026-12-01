"""Locate candidate puzzle transitions in a human capture for visual review."""

import argparse
from bisect import bisect_left
import csv
import json
import math
from pathlib import Path

from .score_puzzle_attempt import MILESTONES

REVIEW_EVENTS = (*MILESTONES, "button_released")


def review_episode(episode: Path) -> dict:
    metadata = json.loads((episode / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("capture_valid") is not True or metadata.get("capture_outcome") != "goal_reached":
        raise ValueError("Expected a valid, completed demonstration")

    frame_times = []
    use_frames = []
    with (episode / "actions.csv").open(encoding="utf-8", newline="") as actions:
        for frame, row in enumerate(csv.DictReader(actions)):
            sampled = float(row["frame_sampled_monotonic"])
            if int(row["frame_idx"]) != frame or not math.isfinite(sampled):
                raise ValueError("Expected contiguous frame indices and finite sample times")
            if frame_times and sampled <= frame_times[-1]:
                raise ValueError("Frame sample times must increase")
            frame_times.append(sampled)
            if row["use"] == "1":
                use_frames.append(frame)
    if not frame_times:
        raise ValueError("Capture has no action rows")

    candidates = []
    previous_event_time = frame_times[0]
    for event in metadata.get("puzzle_events", []):
        milestone = event["milestone"]
        if milestone not in REVIEW_EVENTS:
            raise ValueError(f"Unknown puzzle milestone: {milestone}")
        received = float(event["received_monotonic"])
        if not math.isfinite(received) or received < previous_event_time:
            raise ValueError("Invalid or out-of-order milestone timestamp")
        previous_event_time = received
        offset = bisect_left(frame_times, received)
        candidates.append({
            "milestone": milestone,
            "last_frame_before_receipt": offset - 1 if offset else None,
            "first_frame_at_or_after_receipt": offset if offset < len(frame_times) else None,
        })

    picked_up = False
    button_active = False
    for candidate in candidates:
        match candidate["milestone"]:
            case "cube_picked_up":
                picked_up = True
            case "button_activated":
                button_active = picked_up
            case "button_released":
                button_active = False
    if not button_active or not use_frames:
        raise ValueError("Missing use input or ordered pickup and sustained button activation")

    return {
        "episode": str(episode),
        "frame_count": len(frame_times),
        "use_frames": use_frames,
        "candidate_transitions": candidates,
        "status": "requires_visual_review",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    try:
        result = review_episode(args.episode)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Capture review failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
