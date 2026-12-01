"""Score one cube-button-exit attempt from run_imitation JSONL."""
import argparse
import json

MILESTONES = ("cube_picked_up", "button_activated")


def score(records):
    reached = []
    terminal = None
    for record in records:
        if record["type"] == "terminal":
            terminal = record["outcome"]
            break
        if record["type"] != "puzzle_progress":
            continue
        milestone = record["milestone"]
        if len(reached) < len(MILESTONES) and milestone == MILESTONES[len(reached)]:
            reached.append(milestone)
        elif milestone == "button_released" and reached == list(MILESTONES):
            reached.pop()
    return {
        "milestones": reached,
        "terminal": terminal,
        "mechanic_completed": reached == list(MILESTONES) and terminal == "goal_reached",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=argparse.FileType("r"))
    args = parser.parse_args()
    with args.log as log:
        print(json.dumps(score(json.loads(line) for line in log if line.strip())))


if __name__ == "__main__":
    main()
