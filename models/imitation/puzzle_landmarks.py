"""Chamber-specific floor-button cue for offline carry and placement experiments."""

from typing import NamedTuple

import cv2


class FloorButton(NamedTuple):
    x: float
    y: float
    width: float
    area: int
    confidence: float


def observe_floor_button_candidates(frame, *, include_high=False):
    """Return all accepted red-component candidates in connected-component order."""
    image = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    # Restrict candidates to the playable floor and keep the HUD out.
    top = 28 if include_high else 65
    b, g, r = cv2.split(image[top:].astype("int16"))
    yellow = (r >= 140) & (g >= 92) & (g - b > 35)
    red = ((r >= 20) & (r - g >= 16) & (r - b >= 16) & ~yellow).astype("uint8")
    _, _, regions, centers = cv2.connectedComponentsWithStats(red)
    candidates = [
        FloorButton(float(center[0]) / 320, (top + float(center[1])) / 180,
                    float(w) / 320, int(area), min(1.0, float(area) / 150))
        for (_, _, w, h, area), center in zip(regions[1:], centers[1:], strict=True)
        if area >= 35 and w >= h and w >= 8
    ]
    return candidates


def observe_floor_button(frame, *, include_high=False):
    """Return the largest accepted candidate, or None."""
    candidates = observe_floor_button_candidates(frame, include_high=include_high)
    return max(candidates, key=lambda candidate: candidate.area) if candidates else None


def locate_red_floor_button(frame):
    detection = observe_floor_button(frame)
    return (detection.x, detection.area) if detection is not None else None


def activated_cube_observation(frame):
    """Return yellow-orange pixel count and normalized horizontal center."""
    b, g, r = cv2.split(
        cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)[70:177, 55:265].astype("int16")
    )
    mask = (r >= 140) & (g >= 92) & (r - g >= 8) & (g - b >= 35)
    count = int(mask.sum())
    center = float((mask.sum(axis=0) @ range(mask.shape[1])) / count + 55) / 320 if count else None
    return count, center


def activated_cube_pixels(frame):
    return activated_cube_observation(frame)[0]


class ExitAperture:
    """Offline prototype for open versus closed exit and horizontal bearing."""

    def __init__(self, open_crops, closed_crops):
        self.templates = []
        for state, crops in ((True, open_crops), (False, closed_crops)):
            for crop in crops:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                height, width = gray.shape
                if min(height, width) < 8 or gray.std() < 1.0:
                    raise ValueError("Exit crops must show a nonuniform aperture")
                for scale in (0.50, 0.67, 0.84, 1.0, 1.22, 1.45, 1.75):
                    size = round(width * scale), round(height * scale)
                    if size[0] > 320 or size[1] > 180:
                        continue
                    template = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
                    self.templates.append((state, template))
        if len({state for state, _ in self.templates}) < 2:
            raise ValueError("Provide both open and closed exit examples")

    def observe(self, frame, *, prior_x=None):
        """Return open bearing and score, otherwise abstain."""
        image = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        sample = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scores = {True: (-1.0, 0.0), False: (-1.0, 0.0)}
        for state, template in self.templates:
            match = cv2.matchTemplate(sample, template, cv2.TM_CCOEFF_NORMED)
            offset = 0
            if state:
                half_width = template.shape[1] / 2
                right = match.shape[1]
                if prior_x is not None:
                    offset = max(0, int((prior_x - 0.14) * 320 - half_width))
                    right = min(right, int((prior_x + 0.14) * 320 - half_width) + 1)
                top = max(0, int(0.30 * 180 - template.shape[0] / 2))
                if offset >= right or top >= match.shape[0]:
                    continue
                match = match[top:, offset:right]
            _, score, _, (left, _) = cv2.minMaxLoc(match)
            if score > scores[state][0]:
                scores[state] = score, (offset + left + template.shape[1] / 2) / 320
        score, x = scores[True]
        minimum, margin = (0.64, 0.015) if prior_x is None else (0.64, 0.03)
        if score < minimum or score - scores[False][0] < margin:
            return None
        if prior_x is None:
            # A gray wall can match the aperture outline. On acquisition,
            # also require the teal exit lighting near the candidate.
            center = round(x * 320)
            patch = image[52:142, max(0, center - 38):center + 39].astype("int16")
            b, g, r = cv2.split(patch)
            if ((g - r >= 18) & (b - r >= 18) & (g >= 55)).sum() < 48:
                return None
        return x, score
