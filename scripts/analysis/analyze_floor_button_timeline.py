"""Screen every frame of reviewed cube-button clips for red floor-button candidates.

This is a candidate-density audit, not a labeled detector benchmark. It never
changes the deployed cue, training data, or source recordings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_counts(frame: np.ndarray) -> tuple[int, list[tuple[int, int, int, int, int]]]:
    image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(image.astype(np.int16))
    mask = ((r >= 12) & (r - g >= 8) & (r - b >= 8)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    components = [
        (int(x), int(y), int(width), int(height), int(area))
        for x, y, width, height, area in stats[1:count]
        if area >= 20 and width >= 6
    ]
    return len(components), [
        item for item in components if item[2] >= 2 * item[3]
    ]


def review_tile(frame: np.ndarray, label: str,
                boxes: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    image = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    for x, y, width, height, _area in boxes:
        cv2.rectangle(
            image, (round(x / 2), round(y / 2)),
            (round((x + width) / 2), round((y + height) / 2)),
            (0, 255, 0), 1,
        )
    tile = np.full((205, 320, 3), 25, dtype=np.uint8)
    tile[25:] = image
    cv2.putText(tile, label, (4, 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def write_contact_sheets(tiles: list[np.ndarray], output_dir: Path,
                         episode_id: str) -> list[str]:
    if not tiles:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for page in range((len(tiles) + 11) // 12):
        sheet = np.full((820, 960, 3), 15, dtype=np.uint8)
        for index, tile in enumerate(tiles[page * 12:(page + 1) * 12]):
            row, column = divmod(index, 3)
            sheet[row * 205:(row + 1) * 205,
                  column * 320:(column + 1) * 320] = tile
        path = output_dir / f"{episode_id}_multi_candidates_{page + 1:02}.jpg"
        if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise RuntimeError(f"Could not write contact sheet: {path}")
        paths.append(path.name)
    return paths


def analyze_episode(root: Path, episode: dict,
                    contact_sheet_dir: Path | None = None) -> dict:
    episode_dir = root / episode["relative_path"]
    video_path = episode_dir / "video.mp4"
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    declared_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    raw_counts: list[int] = []
    shaped_counts: list[int] = []
    shaped_areas: list[int] = []
    multiple_candidate_frames: list[int] = []
    contact_tiles: list[np.ndarray] = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        raw, shaped_boxes = candidate_counts(frame)
        shaped = len(shaped_boxes)
        raw_counts.append(raw)
        shaped_counts.append(shaped)
        shaped_areas.extend(item[4] for item in shaped_boxes)
        if shaped >= 2:
            multiple_candidate_frames.append(frame_index)
            if contact_sheet_dir is not None:
                contact_tiles.append(review_tile(
                    frame, f"{episode['map']} frame {frame_index} shaped={shaped}",
                    shaped_boxes,
                ))
        frame_index += 1
    capture.release()
    if frame_index != declared_frames:
        raise ValueError(
            f"{episode['episode_id']}: decoded {frame_index} frames, "
            f"container declares {declared_frames}"
        )

    def count_frames(values: list[int], predicate) -> int:
        return sum(1 for value in values if predicate(value))

    contact_sheets = write_contact_sheets(
        contact_tiles, contact_sheet_dir, episode["episode_id"]
    ) if contact_sheet_dir is not None else []
    return {
        "map": episode["map"],
        "episode_id": episode["episode_id"],
        "video": str(video_path.relative_to(root)),
        "video_sha256": sha256_file(video_path),
        "frame_count": frame_index,
        "fps": fps,
        "raw_component_candidate_frames": {
            "zero": count_frames(raw_counts, lambda n: n == 0),
            "one": count_frames(raw_counts, lambda n: n == 1),
            "multiple": count_frames(raw_counts, lambda n: n > 1),
            "max_per_frame": max(raw_counts, default=0),
        },
        "after_width_at_least_2x_height": {
            "zero": count_frames(shaped_counts, lambda n: n == 0),
            "one": count_frames(shaped_counts, lambda n: n == 1),
            "multiple": count_frames(shaped_counts, lambda n: n > 1),
            "max_per_frame": max(shaped_counts, default=0),
            "total_candidates": sum(shaped_counts),
            "candidate_area_pixels": {
                "min": min(shaped_areas) if shaped_areas else None,
                "median": float(np.median(shaped_areas)) if shaped_areas else None,
                "max": max(shaped_areas) if shaped_areas else None,
            },
        },
        "multiple_candidate_frame_indices": multiple_candidate_frames,
        "contact_sheets": contact_sheets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-json", type=Path,
        default=Path("docs/reviews/human_layout_validation_v1_audit.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--contact-sheet-dir", type=Path,
        help="Optionally write labeled contact sheets for frames with multiple shape-filtered candidates.",
    )
    args = parser.parse_args()
    root = Path.cwd()
    audit_path = args.audit_json.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    episodes = audit.get("goal_reached_episodes", [])
    if not episodes:
        parser.error("audit JSON has no goal_reached_episodes")
    reports = [analyze_episode(root, episode, args.contact_sheet_dir) for episode in episodes]
    report = {
        "schema": "shionn_floor_button_full_timeline_screen_v1",
        "purpose": "Offline candidate-density screen across every decoded frame; not a labeled precision/recall benchmark.",
        "source": str(audit_path.relative_to(root)) if audit_path.is_relative_to(root) else str(audit_path),
        "source_audit_sha256": sha256_file(audit_path),
        "method": {
            "resize": [640, 360],
            "base_mask": "r >= 12 and r-g >= 8 and r-b >= 8",
            "base_component_filter": "area >= 20 and width >= 6",
            "shape_filter": "width >= 2 * height",
            "training": False,
            "live_gameplay": False,
            "deployed_detector_modified": False,
        },
        "episodes": reports,
        "totals": {
            "frames": sum(item["frame_count"] for item in reports),
            "raw_candidate_frames_with_multiple": sum(
                item["raw_component_candidate_frames"]["multiple"] for item in reports
            ),
            "shape_filtered_frames_with_multiple": sum(
                item["after_width_at_least_2x_height"]["multiple"] for item in reports
            ),
        },
        "limitations": [
            "Same four standard-spawn episodes only; frames are correlated and not an independent evaluation set.",
            "Candidate counts do not identify the pressure button and cannot be interpreted as precision or recall.",
            "Human visual labels are required before using this cue for control.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "frames": report["totals"]["frames"],
        "episodes": len(reports),
        "raw_multi_candidate_frames": report["totals"]["raw_candidate_frames_with_multiple"],
        "shape_filtered_multi_candidate_frames": report["totals"]["shape_filtered_frames_with_multiple"],
    }, indent=2))


if __name__ == "__main__":
    main()
