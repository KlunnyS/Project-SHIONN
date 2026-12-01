"""Replay the deployed floor-button cue over audited human demonstration videos.

This reports cue coverage and bearing tracks only. The demonstrations are not
frame-labeled for button visibility, so detections are not precision/recall.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from models.imitation.puzzle_landmarks import observe_floor_button


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_variant(frames: list[dict], total_frames: int) -> dict:
    indices = [item["frame"] for item in frames]
    runs = []
    for item in frames:
        if not runs or item["frame"] != runs[-1]["end_frame"] + 1:
            runs.append({
                "start_frame": item["frame"],
                "end_frame": item["frame"],
                "detections": 1,
                "first_x": item["x"],
                "last_x": item["x"],
                "max_confidence": item["confidence"],
            })
        else:
            run = runs[-1]
            run["end_frame"] = item["frame"]
            run["detections"] += 1
            run["last_x"] = item["x"]
            run["max_confidence"] = max(run["max_confidence"], item["confidence"])
    return {
        "frames_with_detection": len(indices),
        "frames_without_detection": total_frames - len(indices),
        "first_detection_frame": indices[0] if indices else None,
        "last_detection_frame": indices[-1] if indices else None,
        "detection_runs": runs,
        "detections": frames,
    }


def analyze_episode(root: Path, episode: dict) -> dict:
    video_path = root / episode["relative_path"] / "video.mp4"
    actual_hash = sha256_file(video_path)
    expected_hash = episode["files"]["video.mp4"]["sha256"]
    if actual_hash != expected_hash:
        raise ValueError(f"Source video hash changed: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open source video: {video_path}")
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    detections = {False: [], True: []}
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        for include_high in (False, True):
            detection = observe_floor_button(frame, include_high=include_high)
            if detection is not None:
                detections[include_high].append({
                    "frame": frame_index,
                    "x": round(detection.x, 6),
                    "y": round(detection.y, 6),
                    "width": round(detection.width, 6),
                    "area": detection.area,
                    "confidence": round(detection.confidence, 6),
                })
        frame_index += 1
    capture.release()
    if frame_index != declared_frames or frame_index != episode["capture"]["decoded_video_frames"]:
        raise ValueError(
            f"Unexpected frame count for {episode['episode_id']}: "
            f"decoded={frame_index}, container={declared_frames}, "
            f"audit={episode['capture']['decoded_video_frames']}"
        )

    return {
        "map": episode["map"],
        "episode_id": episode["episode_id"],
        "video": str(video_path.relative_to(root)),
        "video_sha256": actual_hash,
        "frame_count": frame_index,
        "fps": fps,
        "include_high_false": summarize_variant(detections[False], frame_index),
        "include_high_true": summarize_variant(detections[True], frame_index),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-json", type=Path,
        default=Path("docs/reviews/human_layout_validation_v1_audit.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    audit_path = args.audit_json.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    episodes = audit.get("goal_reached_episodes", [])
    if not episodes:
        parser.error("audit JSON has no goal_reached_episodes")
    reports = [analyze_episode(root, episode) for episode in episodes]
    report = {
        "schema": "shionn_floor_button_cue_timeline_replay_v1",
        "purpose": "Offline screenshot-cue replay; coverage and detections only, not labeled precision/recall.",
        "source": str(audit_path.relative_to(root)) if audit_path.is_relative_to(root) else str(audit_path),
        "source_audit_sha256": sha256_file(audit_path),
        "method": {
            "function": "models.imitation.puzzle_landmarks.observe_floor_button",
            "variants": {
                "include_high_false": "default floor crop begins at resized y=65",
                "include_high_true": "extended floor crop begins at resized y=28",
            },
            "training": False,
            "live_gameplay": False,
            "controller_state_replay": False,
            "deployed_detector_modified": False,
        },
        "episodes": reports,
        "limitations": [
            "Four standard-spawn human development episodes only; frames are correlated.",
            "No per-frame button-visibility labels; detections cannot be called true or false positives.",
            "The two crop variants are evaluated statelessly and do not reproduce the controller's near_button state transitions.",
            "Human action paths and object interactions are not autonomous-control evidence.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "episodes": len(reports),
        "frames": sum(item["frame_count"] for item in reports),
        "detections": {
            "include_high_false": sum(item["include_high_false"]["frames_with_detection"] for item in reports),
            "include_high_true": sum(item["include_high_true"]["frames_with_detection"] for item in reports),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
