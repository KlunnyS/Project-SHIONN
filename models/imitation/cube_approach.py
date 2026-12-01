"""Bounded screenshot feedback controller for the chamber approach baseline."""

import math
from pathlib import Path

import torch

from .cube_heatmap import ExtentCubeHeatmap


class CubeApproach:
    mouse_bins = None

    def __init__(self, checkpoint, *, guarded_pulse=False):
        torch.set_num_threads(2)
        self.device = torch.device("cpu")
        payload = torch.load(Path(checkpoint), map_location=self.device, weights_only=True)
        if payload.get("extent") is not True or payload.get("threshold") != 0.5:
            raise ValueError("Expected a cube extent pilot checkpoint with the fixed threshold")
        self.detector = ExtentCubeHeatmap()
        self.detector.load_state_dict(payload["model"])
        self.detector.eval()
        self.guarded_pulse = guarded_pulse
        self.reset()

    def reset(self):
        self.stable = 0
        self.last_x = None
        self.scan_ticks = 0
        self.forward_ticks = 0
        self.acquired = False
        self.target_turn = False
        self.stop = None

    def reset_memory(self):
        self.stop = "focus_interrupted"

    def predict_with_diagnostics(self, frame):
        confidence, x, y, extent = self.detector.observe(frame)
        action = self.decide(confidence, x, extent)
        return action, {
            "cube": {"confidence": confidence, "x": x, "y": y, "width": extent},
            "approach_stop": self.stop,
        }

    def decide(self, confidence, x, extent):
        if self.stop:
            return {}
        if self.forward_ticks >= (12 if self.guarded_pulse else 96):
            self.stop = "forward_budget"
            return {}
        if not all(math.isfinite(v) for v in (confidence, x, extent)):
            self.stop = "invalid_detection"
            return {}
        # Guarded search should not lock onto a borderline first detection.
        # Keep the detector's offline threshold and acquired-target loss gate.
        acquire_threshold = 0.55 if self.guarded_pulse and not self.acquired else 0.5
        if confidence < acquire_threshold:
            self.stable = 0
            self.last_x = None
            if self.acquired or self.scan_ticks >= 104:
                self.stop = "lost_target" if self.acquired else "scan_budget"
                return {}
            self.scan_ticks += 1
            return {"mouse_dx": -55}
        consistent = self.last_x is not None and abs(x - self.last_x) <= 0.09
        if self.acquired and not consistent:
            self.stop = "unstable_bearing"
            return {}
        self.stable = self.stable + 1 if consistent else 1
        self.last_x = x
        if self.stable < 3:
            return {}
        self.acquired = True
        error = x - 0.5
        if abs(error) > 0.055:
            if self.guarded_pulse and self.forward_ticks:
                self.stop = "bearing_changed_during_pulse"
                return {}
            self.target_turn = True
            return {"mouse_dx": max(-48, min(48, round(error * 240)))}
        if self.guarded_pulse and not self.target_turn:
            self.stop = "no_target_guided_turn"
            return {}
        if not self.guarded_pulse and extent >= 0.13:
            self.stop = "uncalibrated_close_cue"
            return {}
        self.forward_ticks += 1
        return {"move_w": 1}


def cube_ring_area(frame, x, y):
    """Measure a blue component near the detected cube in a 640-wide image."""
    import cv2

    image = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
    px, py = min(639, round(640 * x)), min(359, round(360 * y))
    patch = image[max(0, py - 36):py + 37, max(0, px - 44):px + 45]
    b, g, r = cv2.split(patch.astype("int16"))
    mask = ((b - g >= 16) & (g - r >= 20) & (b >= 115)).astype("uint8")
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
    height, width = mask.shape
    return max((
        int(area) for left, top, w, h, area in boxes[1:]
        if 0.5 <= w / h <= 1.8
        and left > 0 and top > 0 and left + w < width and top + h < height
    ), default=0)


class SustainedCubeApproach(CubeApproach):
    """Repeat short visual approach pulses with a bounded search and stop cue."""

    pickup_aim = False
    close_in = False
    spawn_floor_search = False
    early_floor_tracking = False
    pickup_aim_vertical_deadband = 0.035

    def reset(self):
        super().reset()
        self.pulse = 0
        self.settle = 0
        self.recoveries = 0
        self.recovery_turn = 0
        self.readiness = 0
        self.previous_patch = None
        self.pulse_patch = None
        self.stalled_pulses = 0
        self.turn_reference = None
        self.turn_patch = None
        self.turn_updates = 0
        self.aim_last = None
        self.aim_frames = 0
        self.aim_stable = 0
        self.close_ticks = 0
        self.close_settle = 0

    def predict_with_diagnostics(self, frame):
        import cv2

        if self.early_floor_tracking and self.forward_ticks < 16 and self.aim_last is None:
            confidence, x, y, extent = self.detector.observe(frame, min_y=0.20, max_y=0.86)
        elif self.spawn_floor_search and not self.forward_ticks:
            confidence, x, y, extent = self.detector.observe(frame, min_y=0.20)
        else:
            confidence, x, y, extent = self.detector.observe(frame)
        image = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        self.previous_patch = cv2.cvtColor(image[30:68, 30:105], cv2.COLOR_BGR2GRAY)
        valid_center = all(math.isfinite(v) and 0 <= v <= 1 for v in (x, y))
        area = cube_ring_area(frame, x, y) if confidence >= 0.50 and valid_center else 0
        action = self.decide_sustained(confidence, x, y, area)
        return action, {
            "cube": {"confidence": confidence, "x": x, "y": y, "width": extent, "ring_area": area},
            "approach_stop": self.stop, "recovery_count": self.recoveries,
            "forward_ticks": self.forward_ticks, "stalled_pulses": self.stalled_pulses,
            "pickup_aim_active": self.aim_last is not None,
            "close_forward_ticks": self.close_ticks,
        }

    def decide_sustained(self, confidence, x, y, ring_area):
        if self.stop:
            return {}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (confidence, x, y)):
            return self._stop("invalid_detection")
        if self.aim_last is not None:
            return self._aim_for_pickup(confidence, x, y)
        if self.forward_ticks >= 144:
            return self._stop("forward_budget")
        if self.stalled_pulses >= 2:
            return self._stop("visual_stall")
        threshold = 0.50 if self.acquired else 0.55
        missing = confidence < threshold
        jumped = self.acquired and abs(x - self.last_x) > 0.09
        if missing or jumped:
            self.readiness = self.stable = self.pulse = self.settle = 0
            self.turn_reference = None
            self.turn_patch = None
            self.turn_updates = 0
            self.pulse_patch = None
            if self.acquired:
                self.recoveries += 1
                self.recovery_turn = -36 if self.last_x < 0.5 else 36
                self.last_x = None
                self.acquired = False
                return {} if self.recoveries <= 2 else self._stop("recovery_budget")
            limit = 8 if self.recoveries else 104
            if self.scan_ticks >= limit:
                return self._stop("recovery_target_lost" if self.recoveries else "scan_budget")
            self.scan_ticks += 1
            return {"mouse_dx": self.recovery_turn or -55}
        consistent = self.last_x is not None and abs(x - self.last_x) <= 0.09
        self.stable = self.stable + 1 if consistent else 1
        self.last_x = x
        if self.stable < 3:
            return {}
        self.acquired = True
        self.scan_ticks = 0
        if self.settle:
            self.settle -= 1
            if self.settle == 0 and self.previous_patch is not None and self.pulse_patch is not None:
                change = abs(self.previous_patch.astype("int16") - self.pulse_patch).mean()
                self.stalled_pulses = self.stalled_pulses + 1 if change < 1.0 else 0
                self.pulse_patch = None
            return {}
        error = x - 0.5
        # Release forward while the target is near the crosshair. Stationary
        # aiming can correct modest remaining yaw and pitch errors together.
        readiness_band = 0.10 if self.pickup_aim else 0.055
        if abs(error) <= readiness_band and ring_area >= 400:
            self.readiness += 1
            self.pulse = 0
            self.pulse_patch = None
            if self.readiness >= 3:
                if not self.pickup_aim:
                    return self._stop("pickup_alignment_candidate")
                self.aim_last = (x, y)
            return {}
        self.readiness = 0
        if abs(error) > 0.055:
            self.pulse = 0
            self.pulse_patch = None
            scene_changed = (
                self.previous_patch is not None and self.turn_patch is not None
                and abs(self.previous_patch.astype("int16") - self.turn_patch).mean() >= 2.0
            )
            if (self.turn_reference is None or abs(x - self.turn_reference) >= 0.0125
                    or scene_changed):
                self.turn_reference = x
                self.turn_patch = self.previous_patch
                self.turn_updates = 0
            if self.turn_updates >= 12:
                return self._stop("visual_turn_stall")
            self.turn_updates += 1
            self.target_turn = True
            return {"mouse_dx": max(-48, min(48, round(error * 240)))}
        self.turn_reference = None
        self.turn_patch = None
        self.turn_updates = 0
        if not self.target_turn:
            return self._stop("no_target_guided_turn")
        if self.pulse == 0:
            self.pulse_patch = self.previous_patch
        self.pulse += 1
        self.forward_ticks += 1
        if self.pulse == 8:
            self.pulse = 0
            self.settle = 3
        return {"move_w": 1}

    def _aim_for_pickup(self, confidence, x, y):
        self.aim_frames += 1
        if confidence < 0.50 or math.dist(self.aim_last, (x, y)) > 0.12:
            return self._stop("pickup_aim_lost_target")
        if self.aim_frames > (84 if self.close_in else 36):
            return self._stop("pickup_aim_budget")
        self.aim_last = (x, y)
        # Give motion from the last forward pulse time to settle.
        if self.aim_frames <= 3:
            return {}
        if self.close_settle:
            self.close_settle -= 1
            self.aim_stable = 0
            return {}
        dx, dy = x - 0.5, y - 0.5
        if abs(dx) <= 0.025 and abs(dy) <= self.pickup_aim_vertical_deadband:
            self.aim_stable += 1
            if self.aim_stable < 3:
                return {}
            if not self.close_in or self.close_ticks >= 18:
                return self._stop("pickup_probe_ready")
            self.close_ticks += 1
            if self.close_ticks % 6 == 0:
                self.close_settle = 3
            return {"move_w": 1}
        self.aim_stable = 0
        mouse_dx = max(-40, min(40, round(dx * 200)))
        mouse_dy = (
            0 if (
                self.pickup_aim_vertical_deadband > 0.035
                and abs(dy) <= self.pickup_aim_vertical_deadband
            )
            else max(-40, min(40, round(dy * 200)))
        )
        return {
            "mouse_dx": mouse_dx,
            "mouse_dy": mouse_dy,
        }

    def _stop(self, reason):
        self.stop = reason
        return {}
