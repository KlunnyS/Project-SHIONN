"""Compare carry decisions on expert video after the recorded pickup input."""

import argparse
import csv
import json
from pathlib import Path

import cv2

from models.imitation.cube_carry import CubeCarry
from models.imitation.cube_pickup import pickup_visual_observation


class CarryWithEarlyCorrection(CubeCarry):
    early_carry_correction = True


def replay(episode):
    with (episode / "actions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    events = json.loads((episode / "metadata.json").read_text())["puzzle_events"]

    def event_frame(milestone):
        timestamp = [e["received_monotonic"] for e in events if e["milestone"] == milestone][-1]
        return min(range(len(rows)),
                   key=lambda i: abs(float(rows[i]["frame_sampled_monotonic"]) - timestamp))

    use_edges = [
        i for i, row in enumerate(rows) if row["use"] == "1" and (i == 0 or rows[i - 1]["use"] == "0")
    ]
    pickup_event = event_frame("cube_picked_up")
    activation = event_frame("button_activated")
    pickup = max(i for i in use_edges if i <= pickup_event)
    release = max(i for i in use_edges if pickup < i <= activation + 2)
    if pickup == 0:
        raise ValueError("Pickup has no preceding video frame")

    policies = []
    for cls in (CubeCarry, CarryWithEarlyCorrection):
        policy = cls.__new__(cls)
        policy.reset()
        policy.place_cube = True
        policies.append(policy)
    outcomes = [{}, {}]
    first_difference = None
    video = cv2.VideoCapture(str(episode / "video.mp4"))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, pickup - 1)
        ok, frame = video.read()
        if not ok:
            raise ValueError("Cannot read frame before pickup")
        area, glow, _ = pickup_visual_observation(frame)
        for policy in policies:
            # The human's E press anchors the experiment. Subsequent
            # confirmation and the transition to carry use normal inference.
            policy.pickup_wait = 0
            policy.beam_before = glow
            policy.area_before_use = area
        for i in range(pickup, min(len(rows), release + 12)):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {i}")
            decisions = []
            for policy, outcome in zip(policies, outcomes, strict=True):
                action, info = policy.predict_with_diagnostics(frame)
                decisions.append(action)
                if info.get("carry_transition"):
                    outcome.setdefault("handoff_frame", i)
                if info.get("carry") and action:
                    outcome.setdefault("first_carry_action", [i, action])
                if action.get("use"):
                    outcome.setdefault("release_frame", i)
                if info.get("approach_stop"):
                    outcome.setdefault("stop", [i, info["approach_stop"]])
            if first_difference is None and decisions[0] != decisions[1]:
                first_difference = [i, *decisions]
    finally:
        video.release()
    return {
        "episode": str(episode),
        "expert_pickup_input_frame": pickup,
        "expert_release_input_frame": release,
        "current": outcomes[0],
        "with_early_correction": outcomes[1],
        "first_action_difference": first_difference,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", nargs="+", type=Path)
    for episode in parser.parse_args().episodes:
        print(json.dumps(replay(episode)))


if __name__ == "__main__":
    main()
