"""Replay the extent cube detector across every frame in audited puzzle clips.

Read-only inference on existing footage. Scores are uncalibrated and are not
per-frame visibility labels or a closed-loop tracking result.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import cv2
import torch

from scripts.analysis.replay_cube_detector import load_extent_detector, sha256_file


def analyze_episode(root: Path, episode: dict, detector, threshold: float) -> dict:
    video_path = root / episode["relative_path"] / "video.mp4"
    video_hash = sha256_file(video_path)
    if video_hash != episode["files"]["video.mp4"]["sha256"]:
        raise ValueError(f"Source video hash changed: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {video_path}")
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    samples = []
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            confidence, x, y, extent = detector.observe(frame)
            if not all(math.isfinite(value) for value in (confidence, x, y, extent)):
                raise ValueError(
                    f"Non-finite detector output in {episode['episode_id']} "
                    f"frame {frame_index}"
                )
            samples.append({
                "frame_index": frame_index,
                "confidence": round(confidence, 7),
                "x": round(x, 7),
                "y": round(y, 7),
                "width": round(extent, 7),
                "above_threshold": confidence >= threshold,
            })
            frame_index += 1
    finally:
        capture.release()

    expected_frames = episode["capture"]["decoded_video_frames"]
    if frame_index != declared_frames or frame_index != expected_frames:
        raise ValueError(
            f"Unexpected frame count for {episode['episode_id']}: "
            f"decoded={frame_index}, container={declared_frames}, audit={expected_frames}"
        )
    confidence_values = [item["confidence"] for item in samples]
    visible_indices = [item["frame_index"] for item in samples if item["above_threshold"]]
    runs = []
    for sample in samples:
        if not sample["above_threshold"]:
            continue
        if not runs or sample["frame_index"] != runs[-1]["end_frame"] + 1:
            runs.append({
                "start_frame": sample["frame_index"],
                "end_frame": sample["frame_index"],
                "frames": 1,
                "max_confidence": sample["confidence"],
                "x_start": sample["x"],
                "x_end": sample["x"],
            })
        else:
            run = runs[-1]
            run["end_frame"] = sample["frame_index"]
            run["frames"] += 1
            run["max_confidence"] = max(run["max_confidence"], sample["confidence"])
            run["x_end"] = sample["x"]

    return {
        "map": episode["map"],
        "episode_id": episode["episode_id"],
        "video": str(video_path.relative_to(root)),
        "video_sha256": video_hash,
        "frame_count": frame_index,
        "fps": fps,
        "dimensions": [width, height],
        "frames_above_threshold": len(visible_indices),
        "frames_below_threshold": frame_index - len(visible_indices),
        "first_above_threshold_frame": visible_indices[0] if visible_indices else None,
        "last_above_threshold_frame": visible_indices[-1] if visible_indices else None,
        "detection_runs": runs,
        "confidence_min": min(confidence_values),
        "confidence_median": statistics.median(confidence_values),
        "confidence_max": max(confidence_values),
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-json", type=Path,
        default=Path("docs/reviews/human_layout_validation_v1_audit.json"),
    )
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("docs/local/puzzle-first-completion-k3mUjQ/pilot.pt"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path.cwd()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")
    audit_path = args.audit_json.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    episodes = audit.get("goal_reached_episodes", [])
    if not episodes:
        parser.error("audit JSON has no goal_reached_episodes")

    torch.set_num_threads(2)
    detector, payload = load_extent_detector(args.checkpoint)
    threshold = float(payload["threshold"])
    reports = [analyze_episode(root, episode, detector, threshold) for episode in episodes]
    report = {
        "schema": "shionn_cube_extent_full_timeline_replay_v1",
        "purpose": "Offline full-frame detector replay; not labeled accuracy, training, or closed-loop tracking.",
        "source_audit": str(audit_path.relative_to(root)) if audit_path.is_relative_to(root) else str(audit_path),
        "source_audit_sha256": sha256_file(audit_path),
        "checkpoint": {
            "path": str(args.checkpoint),
            "sha256": sha256_file(args.checkpoint),
            "threshold": threshold,
            "extent": True,
        },
        "method": {
            "input_size": [640, 360],
            "training": False,
            "live_gameplay": False,
            "controller_modified": False,
        },
        "episodes": reports,
        "limitations": [
            "The four clips are one human development cohort at standard spawn; source metadata lacks demonstrator/session provenance.",
            "No dense cube visibility or object-center labels are available for these frames.",
            "Confidence is not a calibrated probability; above-threshold peaks do not prove localization.",
            "Human action paths do not measure autonomous discovery or closed-loop reacquisition.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "episodes": len(reports),
        "frames": sum(item["frame_count"] for item in reports),
        "frames_above_threshold": sum(item["frames_above_threshold"] for item in reports),
        "checkpoint_sha256": report["checkpoint"]["sha256"],
    }, indent=2))


if __name__ == "__main__":
    main()
