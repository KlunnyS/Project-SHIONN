"""Opt-in autonomous pickup using a bounded, screenshot-only interaction."""

import cv2

from .cube_approach import SustainedCubeApproach


def pickup_visual_observation(frame):
    """Measure the local blue cube face, its bearing, and carry glow."""
    small = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    b, g, r = cv2.split(small[112:272, 230:411].astype("int16"))
    blue = ((b - g >= 16) & (g - r >= 20) & (b >= 115)).astype("uint8")
    _, _, components, centers = cv2.connectedComponentsWithStats(blue)
    largest = max(range(1, len(components)), key=lambda index: components[index, 4], default=None)
    near_area = int(components[largest, 4]) if largest is not None else 0
    ring = (
        (float(centers[largest, 0]) + 230) / 640,
        (float(centers[largest, 1]) + 112) / 360,
    ) if largest is not None else None

    # A downward pickup view can place the tether along the bottom edge.
    b, g, r = cv2.split(small[250:360, 300:590].astype("int16"))
    beam = ((g > 195) & (r > 140) & (b > 155) & (g - b > 3) & (g - r > 6))
    return near_area, int(beam.sum()), ring


def pickup_visual_features(frame):
    return pickup_visual_observation(frame)[:2]


class CubePickup(SustainedCubeApproach):
    """Use once after a grounded close view, then report visual evidence."""

    minimum_pickup_area = 900
    pickup_local_aim_min_area = 40
    pickup_local_aim_max_step = 0.08

    def reset(self):
        super().reset()
        self.near_frames = 0
        self.pickup_wait = None
        self.beam_before = 0
        self.beam_frames = 0
        self.area_before_use = 0
        self.lift_frames = 0
        self.lift_seen = False
        self.held_ring = None
        self.pickup_local_aim_enabled = False
        self.pickup_local_aim_area = 0
        self.pickup_local_aim_point = None
        self.pickup_local_aim_previous = None
        self.pickup_local_aim_consistent_frames = 0
        self.pickup_local_aim_active = False

    def _update_local_aim(self, area, ring):
        self.pickup_local_aim_area = area
        if ring is None or area < self.pickup_local_aim_min_area:
            self.pickup_local_aim_previous = None
            self.pickup_local_aim_point = None
            self.pickup_local_aim_consistent_frames = 0
            return
        if (
            self.pickup_local_aim_previous is not None
            and abs(ring[0] - self.pickup_local_aim_previous[0]) <= self.pickup_local_aim_max_step
            and abs(ring[1] - self.pickup_local_aim_previous[1]) <= self.pickup_local_aim_max_step
        ):
            self.pickup_local_aim_consistent_frames += 1
        else:
            self.pickup_local_aim_consistent_frames = 1
        self.pickup_local_aim_previous = ring
        self.pickup_local_aim_point = (
            ring if self.pickup_local_aim_consistent_frames >= 2 else None
        )

    def _aim_for_pickup(self, confidence, x, y):
        point = self.pickup_local_aim_point
        use_local = (
            self.pickup_local_aim_enabled
            and confidence >= 0.50
            and point is not None
            and abs(x - point[0]) <= 0.12
            and abs(y - point[1]) >= 0.08
        )
        if use_local:
            # The detector still supplies a confidence and horizontally
            # associated target. Use the stable local color centroid only for
            # the axis where its heatmap peak has drifted substantially.
            if not self.pickup_local_aim_active:
                self.aim_last = (x, point[1])
            self.pickup_local_aim_active = True
            y = point[1]
        else:
            self.pickup_local_aim_active = False
        return super()._aim_for_pickup(confidence, x, y)

    def predict_with_diagnostics(self, frame):
        near_area, beam, ring = pickup_visual_observation(frame)
        self._update_local_aim(near_area, ring)
        if self.pickup_wait is None:
            completed_close = self.close_ticks
            action, diagnostics = ({}, {}) if self.near_frames else super().predict_with_diagnostics(frame)
            if completed_close >= 4 and near_area >= self.minimum_pickup_area and self.stop in (
                None, "pickup_probe_ready", "pickup_aim_lost_target", "pickup_aim_budget",
            ):
                # The center crop can still see the cube when the global peak
                # jumps to a different face. Freeze camera and movement here.
                self.stop = None
                self.close_ticks = completed_close
                self.near_frames += 1
                action = {}
                if self.near_frames >= 4:
                    self.pickup_wait = 0
                    self.beam_before = beam
                    self.area_before_use = near_area
                    action = {"use": 1}
            elif self.near_frames:
                action = self._stop("pickup_close_view_lost")
        else:
            action = {}
            diagnostics = {}
            self.pickup_wait += 1
            candidate = beam >= max(48, self.beam_before + 36)
            self.beam_frames = self.beam_frames + 1 if candidate else 0
            lift = (
                ring is not None and 0.42 <= ring[0] <= 0.56 and 0.56 <= ring[1] <= 0.73
                and near_area >= 1.30 * self.area_before_use
                and self.area_before_use >= self.minimum_pickup_area
            )
            self.lift_frames = self.lift_frames + 1 if lift else 0
            self.lift_seen = self.lift_seen or self.lift_frames >= 3
            settled_ring = (
                ring is not None and near_area >= 400
                and 0.42 <= ring[0] <= 0.56 and 0.56 <= ring[1] <= 0.73
            )
            if self.beam_frames >= 3 or (self.pickup_wait >= 12 and self.lift_seen and settled_ring):
                self.held_ring = ring
                self._stop("pickup_visual_confirmation")
            elif self.pickup_wait >= 30:
                self._stop("pickup_visual_uncertain")
        diagnostics.update(
            approach_stop=self.stop,
            pickup_local_aim={
                "enabled": self.pickup_local_aim_enabled,
                "active": self.pickup_local_aim_active,
                "area": self.pickup_local_aim_area,
                "consistent_frames": self.pickup_local_aim_consistent_frames,
                "point": self.pickup_local_aim_point,
            },
            pickup={
                "near_blue_area": near_area, "carry_glow_pixels": beam,
                "stationary_frames": self.near_frames,
                "observation_frames_after_use": self.pickup_wait,
                "confirmation_frames": self.beam_frames,
                "lift_frames": self.lift_frames,
                "lift_seen": self.lift_seen,
                "ring": ring,
            },
        )
        return action, diagnostics
