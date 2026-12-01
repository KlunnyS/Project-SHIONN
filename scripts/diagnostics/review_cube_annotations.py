"""Render existing cube center annotations for offline visual review."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from scripts.diagnostics.train_cube_heatmap import load_frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    sessions = defaultdict(list)
    for role, session, clip, index, kind, box, center, image in load_frames(args.annotations):
        tile = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        if box is not None:
            x1, y1, x2, y2 = [round(v * n) for v, n in zip(box, (320, 180, 320, 180))]
            cv2.rectangle(tile, (x1, y1), (x2, y2), (255, 200, 0), 1)
        if center is not None:
            point = round(center[0] * 320), round(center[1] * 180)
            cv2.drawMarker(tile, point, (0, 255, 255), markerSize=11)
        cv2.putText(tile, f"{clip[:13]} {index} {kind}", (5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        sessions[session].append(tile)
    for session, tiles in sessions.items():
        blank = np.zeros_like(tiles[0])
        tiles.extend([blank] * (-len(tiles) % 4))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        if not cv2.imwrite(str(args.output / f"{session}.jpg"), grid):
            raise OSError(f"Could not save review sheet for {session}")


if __name__ == "__main__":
    main()
