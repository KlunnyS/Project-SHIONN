"""Screen the cube template baseline using existing puzzle recordings."""

from pathlib import Path

import cv2

from models.imitation.cube_localizer import CubeLocalizer, FRAME_SIZE


def read_frame(path, index):
    capture = cv2.VideoCapture(str(path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, screenshot = capture.read()
        if not ok:
            raise ValueError(f"Could not decode frame {index} from {path}")
        return cv2.resize(screenshot, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    finally:
        capture.release()


def main():
    recordings = Path("model_attempts")
    train = sorted(recordings.glob("puzzle_demo.qYSsnu/goal_reached/*/video.mp4"))
    validation = sorted(recordings.glob("puzzle_demo.BV2kYV/goal_reached/*/video.mp4"))
    examples = [
        (130, (139, 75, 176, 113)),
        (138, (137, 69, 178, 112)),
        (106, (96, 96, 139, 133)),
    ]
    crops = []
    for path, (index, (x1, y1, x2, y2)) in zip(train, examples, strict=True):
        crops.append(read_frame(path, index)[y1:y2, x1:x2])
    localizer = CubeLocalizer(crops, threshold=0.75)
    # Cube bearing in pixels, hand-marked on the resized validation frames.
    visible = [
        [(48, 131), (100, 167), (136, 155)],
        [(48, 131), (70, 129), (90, 141), (110, 145)],
        [(48, 131), (70, 125), (90, 150), (110, 161)],
    ]
    checks = list(zip(validation, visible, strict=True))
    for path in sorted(recordings.glob("puzzle_live.*/attempt*.mp4")):
        checks.append((path, [(192, None), (480, None), (720, None)]))

    hits = positives = false_positives = negatives = 0
    for path, examples in checks:
        for index, expected_x in examples:
            result = localizer.detect(read_frame(path, index))
            if expected_x is None:
                negatives += 1
                false_positives += result is not None
            else:
                positives += 1
                hits += result is not None and abs(result.x - expected_x) <= 10
            predicted = None if result is None else round(result.x, 1)
            print(path.parent.name, index, expected_x, predicted)
    print(f"Correct bearing within 10 px: {hits}/{positives}")
    print(f"False positive on absent frames: {false_positives}/{negatives}")


if __name__ == "__main__":
    main()
