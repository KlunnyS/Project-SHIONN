"""Screenshot-only weighted cube localization for the chamber baseline."""

from dataclasses import dataclass

import cv2


FRAME_SIZE = (320, 180)
SCALES = (0.24, 0.32, 0.42, 0.56, 0.75, 1.0, 1.25, 1.5)


@dataclass(frozen=True)
class CubeDetection:
    x: float
    y: float
    width: int
    height: int
    score: float


def cube_features(frame):
    """Use luminance and blue-versus-green contrast to distinguish the cube."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype("float32")
    blue = frame[:, :, 0].astype("float32")
    green = frame[:, :, 1].astype("float32")
    return cv2.merge((gray, (blue - green) * 3))


class CubeLocalizer:
    def __init__(self, exemplar_crops, threshold):
        self.threshold = threshold
        self.templates = []
        for crop in exemplar_crops:
            height, width = crop.shape[:2]
            for scale in SCALES:
                size = max(4, round(width * scale)), max(4, round(height * scale))
                resized = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
                self.templates.append(cube_features(resized))
        if not self.templates:
            raise ValueError("At least one cube crop is required")

    def best_match(self, screenshot):
        frame = cv2.resize(screenshot, FRAME_SIZE, interpolation=cv2.INTER_AREA)
        scene = cube_features(frame)
        best = CubeDetection(0, 0, 0, 0, -1)
        for template in self.templates:
            scores = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score > best.score:
                height, width = template.shape[:2]
                best = CubeDetection(x + width / 2, y + height / 2, width, height, score)
        return best

    def detect(self, screenshot):
        detection = self.best_match(screenshot)
        return detection if detection.score >= self.threshold else None
