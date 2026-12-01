"""Make a contact sheet of logged carry-target centers over their exact frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np


def load_attempt(log_path: Path) -> tuple[dict, list[dict], dict]:
    records = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    metadata = next((row for row in records if row.get("type") == "metadata"), None)
    warmup = next((row for row in records if row.get("type") == "approach_warmup"), None)
    ticks = [row for row in records if row.get("type") == "tick"]
    if metadata is None or metadata.get("policy_kind") != "cube_approach":
        raise ValueError("Expected a cube_approach attempt log with metadata")
    if warmup is None or not ticks:
        raise ValueError("Expected one approach warmup frame followed by tick records")
    if sum(row.get("type") == "approach_warmup" for row in records) != 1:
        raise ValueError("Expected exactly one approach warmup frame")

    previous_tick = 0
    previous_frame_id = None
    for row in ticks:
        tick = row.get("tick")
        frame_id = row.get("frame_timing", {}).get("frame_id")
        if tick != previous_tick + 1:
            raise ValueError("Tick records must be contiguous and begin at tick 1")
        if not isinstance(frame_id, int):
            raise ValueError(f"Tick {tick} has no integer inference frame_id")
        if previous_frame_id is not None and frame_id <= previous_frame_id:
            raise ValueError("Inference frame IDs must increase strictly")
        previous_tick = tick
        previous_frame_id = frame_id
    return metadata, ticks, warmup


def candidate_for(row: dict) -> dict | None:
    return row.get("policy", {}).get("carry", {}).get("button")


def candidates_for(row: dict) -> tuple[list[dict] | None, int | None]:
    carry = row.get("policy", {}).get("carry", {})
    candidates = carry.get("button_candidates")
    selected = carry.get("button_selected_index")
    if candidates is None:
        return None, None
    if not isinstance(candidates, list):
        raise ValueError("button_candidates must be a list")
    if selected is not None and (
        not isinstance(selected, int) or selected < 0 or selected >= len(candidates)
    ):
        raise ValueError("button_selected_index is outside button_candidates")
    return candidates, selected


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_contact_sheet(
    log_path: Path,
    video_path: Path,
    output_path: Path,
    *,
    start_tick: int,
    end_tick: int | None,
    stride: int,
    columns: int,
    tile_width: int,
) -> dict:
    metadata, ticks, _warmup = load_attempt(log_path)
    if start_tick < 1 or stride < 1 or columns < 1 or tile_width < 240:
        raise ValueError("start tick/stride/columns must be positive and tile width at least 240")
    last_tick = len(ticks)
    end_tick = last_tick if end_tick is None else end_tick
    if end_tick < start_tick or end_tick > last_tick:
        raise ValueError(f"Tick range must be within 1..{last_tick}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        capture.release()
        raise ValueError("Video has no valid frame rate")
    expected_frames = len(ticks) + 1  # warmup frame, then one captured inference frame per tick
    if frame_count != expected_frames:
        capture.release()
        raise ValueError(
            f"Video has {frame_count} frames; expected warmup + ticks = {expected_frames}. "
            "Refusing an ambiguous overlay."
        )
    ok, _warmup_frame = capture.read()
    if not ok:
        capture.release()
        raise ValueError("Video ended before its warmup frame")

    selected_ticks = list(range(start_tick, end_tick + 1, stride))
    if selected_ticks[-1] != end_tick:
        selected_ticks.append(end_tick)
    selected_indices = {tick: tick for tick in selected_ticks}
    tile_height = round(tile_width * 9 / 16)
    thumbnails: list[np.ndarray] = []
    for tick in range(1, last_tick + 1):
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Video ended before inference frame for tick {tick}")
        if tick not in selected_indices:
            continue
        row = ticks[tick - 1]
        candidate = candidate_for(row)
        components, selected_component = candidates_for(row)
        height, width = frame.shape[:2]
        if components is not None:
            order = list(range(len(components)))
            if selected_component is not None:
                order.remove(selected_component)
                order.append(selected_component)
            for index in order:
                component = components[index]
                x_norm = float(component["x"])
                y_norm = float(component["y"])
                if not (0 <= x_norm <= 1 and 0 <= y_norm <= 1):
                    capture.release()
                    raise ValueError(
                        f"Tick {tick} component {index} is outside normalized frame bounds"
                    )
                x, y = round(x_norm * width), round(y_norm * height)
                color = (0, 0, 255) if index == selected_component else (0, 255, 255)
                cv2.drawMarker(frame, (x, y), color, cv2.MARKER_CROSS,
                               max(24, round(height * 0.05)), 4, cv2.LINE_AA)
                cv2.circle(frame, (x, y), max(12, round(height * 0.025)), color, 2,
                           cv2.LINE_AA)
            if candidate is not None:
                label = (
                    f"tick {tick}  frame {row['frame_timing']['frame_id']}  "
                    f"selected x={candidate['x']:.3f} y={candidate['y']:.3f} "
                    f"area={candidate.get('area', '?')}  components={len(components)}"
                )
            else:
                label = (
                    f"tick {tick}  frame {row['frame_timing']['frame_id']}  "
                    f"no trusted candidate  components={len(components)}"
                )
        elif candidate is not None:
            x_norm = float(candidate["x"])
            y_norm = float(candidate["y"])
            if not (0 <= x_norm <= 1 and 0 <= y_norm <= 1):
                capture.release()
                raise ValueError(f"Tick {tick} candidate center is outside normalized frame bounds")
            x, y = round(x_norm * width), round(y_norm * height)
            cv2.drawMarker(frame, (x, y), (0, 0, 255), cv2.MARKER_CROSS,
                           max(24, round(height * 0.05)), 4, cv2.LINE_AA)
            cv2.circle(frame, (x, y), max(12, round(height * 0.025)), (0, 0, 255), 2,
                       cv2.LINE_AA)
            label = (
                f"tick {tick}  frame {row['frame_timing']['frame_id']}  "
                f"x={x_norm:.3f} y={y_norm:.3f} area={candidate.get('area', '?')}"
            )
        else:
            label = f"tick {tick}  frame {row['frame_timing']['frame_id']}  no candidate"
        tile = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (tile_width, 34), (0, 0, 0), -1)
        cv2.putText(tile, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (255, 255, 255), 1, cv2.LINE_AA)
        thumbnails.append(tile)
    capture.release()

    rows = math.ceil(len(thumbnails) / columns)
    sheet = np.full((rows * tile_height, columns * tile_width, 3), 32, dtype=np.uint8)
    for index, tile in enumerate(thumbnails):
        top = (index // columns) * tile_height
        left = (index % columns) * tile_width
        sheet[top:top + tile_height, left:left + tile_width] = tile
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Could not write contact sheet: {output_path}")
    return {
        "log": str(log_path),
        "video": str(video_path),
        "video_sha256": sha256_file(video_path),
        "output": str(output_path),
        "video_frames": frame_count,
        "tick_records": len(ticks),
        "warmup_frames": 1,
        "fps": fps,
        "sampled_ticks": selected_ticks,
        "candidate_frames": sum(candidate_for(ticks[tick - 1]) is not None for tick in selected_ticks),
        "component_frames": sum(candidates_for(ticks[tick - 1])[0] is not None for tick in selected_ticks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path, help="run_imitation JSONL attempt log")
    parser.add_argument("--video", type=Path, help="MP4 path; defaults to metadata.video")
    parser.add_argument("--output", type=Path, required=True, help="Output contact-sheet JPEG")
    parser.add_argument("--start-tick", type=int, default=1)
    parser.add_argument("--end-tick", type=int)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--tile-width", type=int, default=640)
    args = parser.parse_args()
    try:
        metadata, _ticks, _warmup = load_attempt(args.log)
        video = args.video or Path(metadata["video"])
        result = make_contact_sheet(
            args.log, video, args.output,
            start_tick=args.start_tick, end_tick=args.end_tick,
            stride=args.stride, columns=args.columns, tile_width=args.tile_width,
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(1, f"Candidate overlay failed: {error}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
