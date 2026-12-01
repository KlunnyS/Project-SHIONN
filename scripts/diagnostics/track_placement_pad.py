"""Project a pre-release button center into the release frame of a recorded attempt."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_frame(video, seconds):
    video.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = video.read()
    if not ok:
        raise ValueError(f"No video frame at {seconds:.2f}s")
    return cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)


def project_pad(video, start, end, center):
    # Track the static room above the held cube, arm and floor button.
    previous = cv2.cvtColor(read_frame(video, start), cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(previous)
    mask[20:145, 20:620] = 255
    point = np.float32([[center]])
    minimum_inliers = 1.0
    for time in np.linspace(start, end, int(np.ceil((end - start) * 8)) + 1)[1:]:
        current = cv2.cvtColor(read_frame(video, time), cv2.COLOR_BGR2GRAY)
        features = cv2.goodFeaturesToTrack(previous, 160, 0.01, 8, mask=mask)
        if features is None or len(features) < 12:
            raise ValueError(f"Too few room features at {time:.2f}s")
        moved, found, _ = cv2.calcOpticalFlowPyrLK(previous, current, features, None)
        if moved is None:
            raise ValueError(f"Room tracking failed at {time:.2f}s")
        back, returned, _ = cv2.calcOpticalFlowPyrLK(current, previous, moved, None)
        if back is None:
            raise ValueError(f"Reverse room tracking failed at {time:.2f}s")
        good = (found.ravel() != 0) & (returned.ravel() != 0)
        good &= np.linalg.norm((features - back).reshape(-1, 2), axis=1) < 1.5
        if good.sum() < 12:
            raise ValueError(f"Too few consistent room tracks at {time:.2f}s")
        transform, inliers = cv2.findHomography(features[good], moved[good], cv2.RANSAC, 2)
        if transform is None or inliers.sum() < 10 or inliers.mean() < 0.65:
            raise ValueError(f"Unreliable room transform at {time:.2f}s")
        minimum_inliers = min(minimum_inliers, float(inliers.mean()))
        point = cv2.perspectiveTransform(point, transform)
        if not np.isfinite(point).all() or np.max(np.abs(point)) > 1500:
            raise ValueError(f"Unstable pad projection at {time:.2f}s")
        previous = current
    return point[0, 0].tolist(), minimum_inliers


def analyze(folder, anchor, offset, overlay):
    logs = [json.loads(line) for line in (folder / "attempt.jsonl").read_text().splitlines()]
    ticks = [
        (row, (row.get("policy") or {}).get("carry"))
        for row in logs if row["type"] == "tick"
    ]
    release, carry = next(
        ((row, carry) for row, carry in ticks
         if carry and carry["release_age"] == 0 and row.get("action", {}).get("use")),
        (None, None),
    )
    if release is None:
        raise ValueError("No logged release action")
    end = release["elapsed_seconds"]
    if anchor is None:
        # A large, non-clipped logged component is a candidate for manual
        # review. Its centroid can still be biased by partial occlusion.
        candidates = [
            (row["elapsed_seconds"], carry["button"])
            for row, carry in ticks
            if end - 3 <= row["elapsed_seconds"] < end
            and carry and carry["button"]
            and carry["button"]["area"] >= 900 and carry["button"]["y"] <= 0.82
        ]
        if not candidates:
            raise ValueError("No candidate anchor. Supply --anchor SECONDS X Y.")
        start, button = candidates[-1]
        center = [button["x"] * 640, button["y"] * 360]
    else:
        start, *center = anchor
    if not 0 <= start < end or not (0 <= center[0] < 640 and 0 <= center[1] < 360):
        raise ValueError("Anchor must precede release and be inside the 640x360 frame")
    videos = sorted(folder.glob("*.mp4"))
    if len(videos) != 1:
        raise ValueError("Expected one attempt video")
    video = cv2.VideoCapture(str(videos[0]))
    try:
        projected, inliers = project_pad(video, start + offset, end + offset, center)
        if overlay is not None:
            anchor_frame = read_frame(video, start + offset)
            release_frame = read_frame(video, end + offset)
            for frame, point in ((anchor_frame, center), (release_frame, projected)):
                cv2.drawMarker(frame, tuple(map(round, point)), (0, 255, 255),
                               cv2.MARKER_CROSS, 24, 2)
            if not cv2.imwrite(str(overlay), np.hstack((anchor_frame, release_frame))):
                raise ValueError(f"Could not write {overlay}")
    finally:
        video.release()
    events = [
        [round(row["elapsed_seconds"] - end, 3), row["milestone"]]
        for row in logs
        if row["type"] == "puzzle_progress" and row["elapsed_seconds"] >= end - 0.5
        and row["milestone"] in ("button_activated", "button_released")
    ]
    return {
        "anchor_source": "manual" if anchor else "unverified_detector_centroid",
        "anchor_seconds": round(start, 3),
        "anchor_px": center,
        "release_seconds": round(end, 3),
        "projected_pad_px": [round(value, 1) for value in projected],
        "minimum_room_inlier_fraction": round(inliers, 3),
        "release_button": carry["button"],
        "button_events_relative_to_release": events,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path, nargs="+")
    parser.add_argument("--anchor", type=float, nargs=3, metavar=("SECONDS", "X", "Y"),
                        help="Manually reviewed anchor in 640x360 pixels, for one attempt")
    parser.add_argument("--video-offset", type=float, default=0,
                        help="Seconds to add to log timestamps when seeking video")
    parser.add_argument("--overlay", type=Path, help="Save anchor and release frames side by side")
    args = parser.parse_args()
    if (args.anchor is not None or args.overlay is not None) and len(args.attempts) != 1:
        parser.error("--anchor and --overlay require one attempt")
    for folder in args.attempts:
        try:
            result = analyze(folder, args.anchor, args.video_offset, args.overlay)
        except (ValueError, OSError, cv2.error) as error:
            result = {"error": str(error)}
        print(json.dumps({"attempt": str(folder), **result}))


if __name__ == "__main__":
    main()
