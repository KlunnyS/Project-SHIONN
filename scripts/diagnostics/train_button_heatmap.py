"""CPU-only button-bearing pilot using reviewed, session-separated frames."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import cv2
import torch

from models.imitation.cube_heatmap import CubeHeatmap, IMAGE_SIZE
from models.imitation.puzzle_landmarks import observe_floor_button
from scripts.diagnostics.train_cube_heatmap import fit


class ColorBaseline:
    @staticmethod
    def locate(frame):
        button = observe_floor_button(frame, include_high=True)
        return (button.confidence, button.x, button.y) if button else (0., 0., 0.)


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_reviewed_frames(path):
    manifest = json.loads(path.read_text())
    if manifest.get("schema") != "shionn_button_bearing_review_v1":
        raise ValueError("Expected reviewed button-bearing manifest")
    seen_sessions, seen_videos = set(), set()
    rows = []
    for session in manifest["sessions"]:
        name, role = session["id"], session["role"]
        if name in seen_sessions or role not in {"train", "evaluation"}:
            raise ValueError(f"Duplicate session or invalid role: {name}")
        seen_sessions.add(name)
        for clip in session["clips"]:
            video = (path.parent / clip["video"]).resolve()
            digest = fingerprint(video)
            if digest != clip["sha256"] or digest in seen_videos:
                raise ValueError(f"Changed or duplicate video: {video}")
            seen_videos.add(digest)
            seen_indices = set()
            capture = cv2.VideoCapture(str(video))
            try:
                for label in clip["frames"]:
                    idx, state = label["index"], label["state"]
                    if type(idx) is not int or idx < 0 or idx in seen_indices:
                        raise ValueError(f"Invalid or duplicate frame: {idx}")
                    seen_indices.add(idx)
                    if state == "uncertain":
                        continue
                    center = label.get("center")
                    if state in {"visible", "partial"}:
                        if not isinstance(center, list) or len(center) != 2 or not all(
                            type(v) in (float, int) and 0 <= v < 1 for v in center
                        ):
                            raise ValueError(f"Invalid normalized pad center at {idx}")
                    elif state != "absent" or center is not None:
                        raise ValueError(f"Invalid pad state at {idx}")
                    capture.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {video} frame {idx}")
                    rows.append((role, name, str(video), idx, state, None, center, frame))
            finally:
                capture.release()
    for role in ("train", "evaluation"):
        if {row[-2] is None for row in rows if row[0] == role} != {True, False}:
            raise ValueError(f"{role} needs both visible and absent reviewed labels")
    return rows


def evaluate_2d(detector, rows, threshold):
    """Score visibility, 2D center error, bearing error, false positives, and latency."""
    sessions = {}
    for _, session, video, frame_index, state, _box, center, image in rows:
        started = time.perf_counter()
        confidence, x, y = detector.locate(image)
        latency_ms = (time.perf_counter() - started) * 1000
        detected = confidence >= threshold
        visible = center is not None
        if visible:
            dx = abs(x - center[0]) * IMAGE_SIZE[0]
            dy = abs(y - center[1]) * IMAGE_SIZE[1]
            error_2d = (dx * dx + dy * dy) ** 0.5
        else:
            dx = error_2d = None
        sessions.setdefault(session, []).append({
            "video": video,
            "frame": frame_index,
            "state": state,
            "visible": visible,
            "detected": detected,
            "confidence": round(float(confidence), 4),
            "predicted_center_input_px": [
                round(x * IMAGE_SIZE[0], 2), round(y * IMAGE_SIZE[1], 2)
            ],
            "ground_truth_center_input_px": None if center is None else [
                round(center[0] * IMAGE_SIZE[0], 2),
                round(center[1] * IMAGE_SIZE[1], 2),
            ],
            "bearing_error_x_px": None if not visible or not detected else round(dx, 2),
            "center_error_2d_px": None if not visible or not detected else round(error_2d, 2),
            "latency_ms": round(latency_ms, 2),
        })

    summaries = {}
    for session, frames in sessions.items():
        positive = [row for row in frames if row["visible"]]
        absent = [row for row in frames if not row["visible"]]
        errors = [row["center_error_2d_px"] for row in positive
                  if row["center_error_2d_px"] is not None]
        bearings = [row["bearing_error_x_px"] for row in positive
                    if row["bearing_error_x_px"] is not None]
        summaries[session] = {
            "visible": len(positive),
            "detected_visible": sum(row["detected"] for row in positive),
            "within_16px_2d": sum(error <= 16 for error in errors),
            "median_center_error_2d_px": statistics.median(errors) if errors else None,
            "median_bearing_error_x_px": statistics.median(bearings) if bearings else None,
            "absent": len(absent),
            "false_positives": sum(row["detected"] for row in absent),
            "median_latency_ms": statistics.median(row["latency_ms"] for row in frames),
        }
    return {"summary": summaries, "frames": sessions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--checkpoint", type=Path,
                        help="Evaluate this existing checkpoint without training")
    args = parser.parse_args()
    if args.checkpoint is None and not 1 <= args.steps <= 300:
        parser.error("--steps must be between 1 and 300")
    train, evaluation = [], []
    for row in load_reviewed_frames(args.annotations):
        (train if row[0] == "train" else evaluation).append(row)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = CubeHeatmap()
    checkpoint = None
    if args.checkpoint is None:
        fit(model, train, args.steps)
    else:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
    model.eval()
    threshold = 0.5
    report = {
        "input_resolution_px": list(IMAGE_SIZE),
        "threshold": threshold,
        "annotations_sha256": fingerprint(args.annotations),
        "checkpoint": None if args.checkpoint is None else str(args.checkpoint),
        "checkpoint_sha256": None if args.checkpoint is None else fingerprint(args.checkpoint),
        "checkpoint_training_annotations_sha256": None if checkpoint is None else
            checkpoint.get("annotation_sha256"),
        "models": {},
    }
    for name, detector in (("learned", model), ("color", ColorBaseline())):
        report["models"][name] = evaluate_2d(detector, evaluation, threshold)
    args.output.mkdir()
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.checkpoint is None:
        torch.save({"model": model.state_dict(), "threshold": threshold, "target": "floor_button",
                    "annotation_sha256": fingerprint(args.annotations)}, args.output / "pilot.pt")


if __name__ == "__main__":
    main()
