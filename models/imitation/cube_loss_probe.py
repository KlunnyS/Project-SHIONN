"""Controlled screenshot-only cube loss for carry-memory evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CubeProbeStep:
    action: dict | None
    diagnostics: dict


class CubeTargetLossProbe:
    """Turn away from a tracked grounded cube, then score controller recovery.

    This is an evaluation intervention. It only reads the existing screenshot
    detector result and policy-local pickup state. It never moves forward,
    presses use, or supplies a target bearing to the policy.
    """

    def __init__(
        self,
        *,
        acquire_frames: int = 4,
        settle_updates: int = 6,
        calibration_observations: int = 6,
        miss_frames: int = 3,
        max_turn_updates: int = 64,
        mouse_step: int = 32,
        minimum_confidence: float = 0.5,
        reacquisition_min_confidence: float = 0.55,
        reacquisition_min_ring_area: int = 12,
        reacquisition_confirm_frames: int = 3,
        max_wait_updates: int = 240,
        reacquisition_wait_updates: int = 60,
    ) -> None:
        if min(
            acquire_frames, settle_updates, calibration_observations,
            miss_frames, max_turn_updates, mouse_step,
            reacquisition_min_ring_area, reacquisition_confirm_frames,
            max_wait_updates, reacquisition_wait_updates,
        ) < 1:
            raise ValueError("probe limits must be positive")
        if not math.isfinite(minimum_confidence) or not 0 <= minimum_confidence <= 1:
            raise ValueError("minimum_confidence must be in [0, 1]")
        if (not math.isfinite(reacquisition_min_confidence)
                or not minimum_confidence <= reacquisition_min_confidence <= 1):
            raise ValueError("reacquisition_min_confidence must be between the tracking threshold and 1")
        self.acquire_frames = acquire_frames
        self.settle_updates = settle_updates
        self.calibration_observations = calibration_observations
        self.miss_frames = miss_frames
        self.max_turn_updates = max_turn_updates
        self.mouse_step = mouse_step
        self.minimum_confidence = minimum_confidence
        self.reacquisition_min_confidence = reacquisition_min_confidence
        self.reacquisition_min_ring_area = reacquisition_min_ring_area
        self.reacquisition_confirm_frames = reacquisition_confirm_frames
        self.max_wait_updates = max_wait_updates
        self.reacquisition_wait_updates = reacquisition_wait_updates
        self.reset()

    def reset(self) -> None:
        self.phase = "waiting_for_tracked_cube"
        self.wait_updates = 0
        self.visible_updates = 0
        self.settle_count = 0
        self.calibration_offsets: list[float] = []
        self.calibration_direction_support: dict | None = None
        self.turn_updates = 0
        self.missing_updates = 0
        self.reacquisition_waited = 0
        self.reacquisition_visible_updates = 0
        self.initial_offset: float | None = None
        self.turn_direction: int | None = None
        self.controller_search_started = False
        self.stop_reason: str | None = None

    def configuration(self) -> dict:
        return {
            "acquire_frames": self.acquire_frames,
            "settle_updates": self.settle_updates,
            "calibration_observations": self.calibration_observations,
            "miss_frames": self.miss_frames,
            "max_turn_updates": self.max_turn_updates,
            "mouse_step": self.mouse_step,
            "minimum_confidence": self.minimum_confidence,
            "reacquisition_min_confidence": self.reacquisition_min_confidence,
            "reacquisition_min_ring_area": self.reacquisition_min_ring_area,
            "reacquisition_confirm_frames": self.reacquisition_confirm_frames,
            "max_wait_updates": self.max_wait_updates,
            "reacquisition_wait_updates": self.reacquisition_wait_updates,
        }

    def step(
        self,
        candidate: dict | None,
        *,
        acquired: bool,
        carrying: bool,
        pickup_window_active: bool,
        controller_stopped: bool,
        controller_searching: bool,
    ) -> CubeProbeStep:
        """Return camera-only intervention while inducing loss; then observe."""
        if self.phase in ("reacquired", "complete", "not_triggered"):
            return CubeProbeStep(None, self._diagnostics(candidate))

        visible = self._trusted_candidate(candidate)
        if self.phase == "waiting_for_tracked_cube":
            self.wait_updates += 1
            eligible = acquired and not carrying and not pickup_window_active and not controller_stopped
            self.visible_updates = self.visible_updates + 1 if eligible and visible else 0
            if self.visible_updates >= self.acquire_frames:
                self.phase = "settling"
                self.settle_count = 0
                return CubeProbeStep({}, self._diagnostics(candidate, {}))
            if self.wait_updates >= self.max_wait_updates:
                self.phase = "not_triggered"
                self.stop_reason = "tracked_cube_not_acquired_before_wait_limit"
            return CubeProbeStep(None, self._diagnostics(candidate))

        if carrying or pickup_window_active:
            self.phase = "complete"
            self.stop_reason = "controller_state_changed_before_cube_loss"
            return CubeProbeStep(None, self._diagnostics(candidate))

        if controller_stopped and self.phase != "waiting_for_reacquisition":
            self.phase = "complete"
            self.stop_reason = "controller_stopped_before_cube_loss"
            return CubeProbeStep(None, self._diagnostics(candidate))

        if self.phase == "settling":
            if not visible:
                self.phase = "complete"
                self.stop_reason = "cube_lost_while_settling"
                return CubeProbeStep(None, self._diagnostics(candidate))
            self.settle_count += 1
            if self.settle_count >= self.settle_updates:
                self.initial_offset = abs(float(candidate["x"]) - 0.5)
                self.phase = "calibrating_direction"
                self.calibration_offsets = []
                action = {"mouse_dx": self.mouse_step}
                return CubeProbeStep(action, self._diagnostics(candidate, action))
            return CubeProbeStep({}, self._diagnostics(candidate, {}))

        if self.phase == "calibrating_direction":
            if not visible:
                self.missing_updates += 1
                if self.missing_updates >= self.miss_frames:
                    self.phase = "waiting_for_reacquisition"
                    self.stop_reason = "cube_absent_during_direction_calibration"
                    return CubeProbeStep(None, self._diagnostics(candidate))
                return CubeProbeStep({}, self._diagnostics(candidate, {}))
            self.missing_updates = 0
            self.calibration_offsets.append(abs(float(candidate["x"]) - 0.5))
            if len(self.calibration_offsets) < self.calibration_observations:
                return CubeProbeStep({}, self._diagnostics(candidate, {}))
            initial_offset = self.initial_offset or 0.0
            positive = sum(
                offset >= initial_offset + 0.002
                for offset in self.calibration_offsets
            )
            negative = sum(
                offset <= initial_offset - 0.002
                for offset in self.calibration_offsets
            )
            required_support = max(2, (2 * self.calibration_observations + 2) // 3)
            self.calibration_direction_support = {
                "positive": positive,
                "negative": negative,
                "required": required_support,
            }
            if positive >= required_support:
                self.turn_direction = 1
            elif negative >= required_support:
                self.turn_direction = -1
            else:
                self.phase = "complete"
                self.stop_reason = "cube_turn_direction_unresolved"
                return CubeProbeStep({}, self._diagnostics(candidate, {}))
            self.phase = "turning_away"
            self.turn_updates = 1
            action = {"mouse_dx": self.mouse_step * self.turn_direction}
            return CubeProbeStep(action, self._diagnostics(candidate, action))

        if self.phase == "turning_away":
            if visible:
                self.missing_updates = 0
            else:
                self.missing_updates += 1
            if self.missing_updates >= self.miss_frames:
                self.phase = "waiting_for_reacquisition"
                self.stop_reason = "cube_absent_for_required_frames"
                return CubeProbeStep(None, self._diagnostics(candidate))
            if self.turn_updates >= self.max_turn_updates:
                self.phase = "complete"
                self.stop_reason = (
                    "turn_bound_reached_before_cube_loss"
                    if visible else "turn_bound_reached_with_cube_missing"
                )
                return CubeProbeStep(None, self._diagnostics(candidate))
            self.turn_updates += 1
            action = {"mouse_dx": self.mouse_step * (self.turn_direction or 1)}
            return CubeProbeStep(action, self._diagnostics(candidate, action))

        if self.phase == "waiting_for_reacquisition":
            self.reacquisition_waited += 1
            self.controller_search_started |= bool(controller_searching)
            reacquisition_candidate = self._trusted_reacquisition_candidate(candidate)
            self.reacquisition_visible_updates = (
                self.reacquisition_visible_updates + 1
                if reacquisition_candidate and self.controller_search_started else 0
            )
            if self.reacquisition_visible_updates >= self.reacquisition_confirm_frames:
                self.phase = "reacquired"
                self.stop_reason = "cube_reacquired_after_loss"
            elif controller_stopped:
                self.phase = "complete"
                self.stop_reason = "controller_stopped_before_cube_reacquisition"
            elif self.reacquisition_waited >= self.reacquisition_wait_updates:
                self.phase = "complete"
                self.stop_reason = "cube_reacquisition_wait_budget"
            return CubeProbeStep(None, self._diagnostics(candidate))

        return CubeProbeStep(None, self._diagnostics(candidate))

    def _trusted_candidate(self, candidate: dict | None) -> bool:
        if not isinstance(candidate, dict):
            return False
        try:
            x = float(candidate["x"])
            confidence = float(candidate["confidence"])
        except (KeyError, TypeError, ValueError):
            return False
        return (
            math.isfinite(x) and 0 <= x <= 1
            and math.isfinite(confidence)
            and self.minimum_confidence <= confidence <= 1
        )

    def _trusted_reacquisition_candidate(self, candidate: dict | None) -> bool:
        if not self._trusted_candidate(candidate):
            return False
        try:
            confidence = float(candidate["confidence"])
            ring_area = float(candidate["ring_area"])
        except (KeyError, TypeError, ValueError):
            return False
        return (
            math.isfinite(ring_area)
            and confidence >= self.reacquisition_min_confidence
            and ring_area >= self.reacquisition_min_ring_area
        )

    def _diagnostics(
        self, candidate: dict | None, action: dict | None = None,
    ) -> dict:
        return {
            "phase": self.phase,
            "cube_candidate_visible": self._trusted_candidate(candidate),
            "cube_candidate": candidate,
            "acquire_frames": self.acquire_frames,
            "visible_updates": self.visible_updates,
            "settle_count": self.settle_count,
            "calibration_offsets": list(self.calibration_offsets),
            "calibration_direction_support": self.calibration_direction_support,
            "turn_updates": self.turn_updates,
            "missing_updates": self.missing_updates,
            "turn_direction": self.turn_direction,
            "mouse_step": self.mouse_step,
            "action_override": action,
            "controller_search_started": self.controller_search_started,
            "reacquisition_waited": self.reacquisition_waited,
            "reacquisition_visible_updates": self.reacquisition_visible_updates,
            "reacquisition_candidate_trusted": self._trusted_reacquisition_candidate(candidate),
            "stop_reason": self.stop_reason,
            "reacquired_after_loss": self.phase == "reacquired",
        }
