"""Controlled screenshot-only button loss probe for matched carry evaluations."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ProbeStep:
    action: dict | None
    diagnostics: dict


class ButtonTargetLossProbe:
    """Turn away from a screenshot-tracked button, then release the policy.

    The probe is an evaluation intervention, not a deployed control rule. It
    uses only the carry controller's screenshot-derived button candidate and
    local pickup/release state. It never translates or presses use.
    """

    def __init__(
        self,
        *,
        acquire_frames: int = 12,
        miss_frames: int = 3,
        max_turn_updates: int = 16,
        mouse_step: int = 32,
        minimum_confidence: float = 0.6,
        max_wait_updates: int = 180,
    ) -> None:
        if min(acquire_frames, miss_frames, max_turn_updates, mouse_step, max_wait_updates) < 1:
            raise ValueError("probe limits must be positive")
        if not math.isfinite(minimum_confidence) or not 0 <= minimum_confidence <= 1:
            raise ValueError("minimum confidence must be in [0, 1]")
        self.acquire_frames = acquire_frames
        self.miss_frames = miss_frames
        self.max_turn_updates = max_turn_updates
        self.mouse_step = mouse_step
        self.minimum_confidence = minimum_confidence
        self.max_wait_updates = max_wait_updates
        self.reset()

    def reset(self) -> None:
        self.phase = "waiting_for_tracked_button"
        self.wait_updates = 0
        self.visible_updates = 0
        self.turn_updates = 0
        self.missing_updates = 0
        self.initial_offset: float | None = None
        self.calibration_x: float | None = None
        self.turn_direction: int | None = None
        self.stop_reason: str | None = None

    def configuration(self) -> dict:
        return {
            "acquire_frames": self.acquire_frames,
            "miss_frames": self.miss_frames,
            "max_turn_updates": self.max_turn_updates,
            "mouse_step": self.mouse_step,
            "minimum_confidence": self.minimum_confidence,
            "max_wait_updates": self.max_wait_updates,
        }

    def step(
        self,
        candidate: dict | None,
        *,
        carrying: bool,
        release_pending: bool,
        controller_stopped: bool,
    ) -> ProbeStep:
        """Return a mouse-only override while inducing a bounded target loss."""
        if self.phase in ("complete", "not_triggered"):
            return ProbeStep(None, self._diagnostics(candidate))

        if not carrying or release_pending or controller_stopped:
            if self.phase == "waiting_for_tracked_button":
                return ProbeStep(None, self._diagnostics(candidate))
            self.phase = "complete"
            self.stop_reason = "controller_state_changed_before_target_loss"
            return ProbeStep(None, self._diagnostics(candidate))

        self.wait_updates += 1
        visible = self._trusted_candidate(candidate)

        if self.phase == "waiting_for_tracked_button":
            self.visible_updates = self.visible_updates + 1 if visible else 0
            if self.visible_updates >= self.acquire_frames:
                self.phase = "calibrating_turn_direction"
                self.initial_offset = abs(float(candidate["x"]) - 0.5)
                self.calibration_x = float(candidate["x"])
                self.turn_updates = 1
                action = {"mouse_dx": self.mouse_step}
                return ProbeStep(action, self._diagnostics(candidate, action))
            if self.wait_updates >= self.max_wait_updates:
                self.phase = "not_triggered"
                self.stop_reason = "tracked_button_not_acquired_before_wait_limit"
            return ProbeStep(None, self._diagnostics(candidate))

        if self.phase == "calibrating_turn_direction":
            if visible:
                current_offset = abs(float(candidate["x"]) - 0.5)
                self.turn_direction = (
                    1 if current_offset >= (self.initial_offset or 0.0) + 0.002
                    else -1
                )
                self.phase = "turning_away"
                self.turn_updates += 1
                action = {"mouse_dx": self.mouse_step * self.turn_direction}
                return ProbeStep(action, self._diagnostics(candidate, action))
            self.phase = "turning_away"
            self.turn_direction = 1

        if self.phase == "turning_away":
            if visible:
                self.missing_updates = 0
            else:
                self.missing_updates += 1
            if self.missing_updates >= self.miss_frames:
                self.phase = "complete"
                self.stop_reason = "button_absent_for_required_frames"
                return ProbeStep(None, self._diagnostics(candidate))
            if self.turn_updates >= self.max_turn_updates:
                self.phase = "complete"
                self.stop_reason = (
                    "turn_bound_reached_before_target_loss"
                    if visible else "turn_bound_reached_with_target_missing"
                )
                return ProbeStep(None, self._diagnostics(candidate))
            self.turn_updates += 1
            action = {"mouse_dx": self.mouse_step * (self.turn_direction or 1)}
            return ProbeStep(action, self._diagnostics(candidate, action))

        return ProbeStep(None, self._diagnostics(candidate))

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

    def _diagnostics(self, candidate: dict | None, action: dict | None = None) -> dict:
        return {
            "phase": self.phase,
            "button_candidate_visible": self._trusted_candidate(candidate),
            "button_candidate": candidate,
            "acquire_frames": self.acquire_frames,
            "visible_updates": self.visible_updates,
            "turn_updates": self.turn_updates,
            "missing_updates": self.missing_updates,
            "turn_direction": self.turn_direction,
            "mouse_step": self.mouse_step,
            "action_override": action,
            "stop_reason": self.stop_reason,
        }
