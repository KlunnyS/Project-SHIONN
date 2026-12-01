"""Replay an extent cube detector on selected frames of an existing video.

This is read-only offline inference. It does not annotate frames, update model
weights, or simulate the closed-loop effect of policy actions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import torch

from models.imitation.cube_heatmap import ExtentCubeHeatmap


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_frame_indices(frame_indices: list[int]) -> list[int]:
    if not frame_indices:
        raise ValueError("at least one frame index is required")
    if any(type(index) is not int or index < 0 for index in frame_indices):
        raise ValueError("frame indices must be non-negative integers")
    if len(set(frame_indices)) != len(frame_indices):
        raise ValueError("frame indices must be unique")
    return sorted(frame_indices)


def load_extent_detector(checkpoint_path: Path) -> tuple[ExtentCubeHeatmap, dict]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        not isinstance(payload, dict)
        or payload.get("extent") is not True
        or payload.get("threshold") != 0.5
    ):
        raise ValueError("expected an extent checkpoint with confidence threshold 0.5")
    detector = ExtentCubeHeatmap()
    detector.load_state_dict(payload["model"])
    detector.eval()
    return detector, payload


def replay_video(
    video_path: Path,
    frame_indices: list[int],
    detector: ExtentCubeHeatmap,
) -> dict:
    indices = validate_frame_indices(frame_indices)
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if frame_count < 1 or width < 1 or height < 1:
            raise ValueError(f"video has invalid metadata: {video_path}")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"video has invalid frame rate: {video_path}")

        samples = []
        for index in indices:
            if index >= frame_count:
                raise ValueError(
                    f"frame {index} is outside the video ({frame_count} frames)"
                )
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"cannot decode frame {index} from {video_path}")
            confidence, x, y, extent = detector.observe(frame)
            values = (confidence, x, y, extent)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"detector returned a non-finite result at frame {index}")
            samples.append({
                "frame_index": index,
                "time_seconds": index / fps,
                "confidence": confidence,
                "x": x,
                "y": y,
                "width": extent,
                "above_threshold": confidence >= 0.5,
            })
    finally:
        capture.release()

    return {
        "schema": "shionn_cube_detector_video_replay_v1",
        "video": {
            "path": str(video_path),
            "sha256": sha256_file(video_path),
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
        },
        "input_size": [640, 360],
        "confidence_threshold": 0.5,
        "samples": samples,
        "limitations": [
            "Predicted peaks are not ground-truth object centers.",
            "Selected-frame replay does not measure intermediate-frame tracking.",
            "The replay does not simulate closed-loop camera or movement changes.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--frame", type=int, action="append", required=True,
                        help="zero-based frame index; repeat for multiple frames")
    parser.add_argument("--output", type=Path,
                        help="optional JSON output path; default prints to stdout")
    args = parser.parse_args(argv)
    try:
        indices = validate_frame_indices(args.frame)
        if not args.video.is_file() or not args.checkpoint.is_file():
            raise ValueError("video and checkpoint must be existing files")
        torch.set_num_threads(2)
        detector, _payload = load_extent_detector(args.checkpoint)
        report = replay_video(args.video, indices, detector)
        report["checkpoint"] = {
            "path": str(args.checkpoint),
            "sha256": sha256_file(args.checkpoint),
            "extent": True,
        }
        encoded = json.dumps(report, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encoded, encoding="utf-8")
        else:
            print(encoded, end="")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, f"Cube detector replay failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
