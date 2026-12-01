"""Offline-testable controller for the chamber-specific interaction baseline."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PuzzleView:
    """Visual perception outputs for one fresh screenshot.

    Bearing is normalized to image width. Readiness describes alignment and
    practical interaction range as inferred visually. Motion describes visible
    progress toward the current target during the preceding forward action.
    Unknown values use None and cannot authorize motion or use.
    """

    cube_x: float | None = None
    button_x: float | None = None
    pickup_ready: bool | None = None
    placement_ready: bool | None = None
    holding: bool | None = None
    activation_visible: bool | None = None
    approach_progress: bool | None = None
    exit_x: float | None = None
    exit_open: bool | None = None


class PuzzleSkills:
    """Hand-designed stage transitions using only visual observations."""

    def __init__(self):
        self.stage = "approach"
        self.stop_reason = None
        self.forward_ticks = 0
        self.no_progress = 0
        self.was_forward = False
        self.confirmation_ticks = 0
        self.stable = 0
        self.uses = 0
        self.ticks = 0

    def step(self, view: PuzzleView):
        if self.stop_reason:
            return {}
        self.ticks += 1
        if self.ticks > 360:
            return self._stop("time_budget")
        if self.stage in ("verify_pickup", "verify_placement"):
            return self._verify(view)
        if self.stage == "ready_for_exit":
            if view.exit_open is not True or view.holding is not False:
                return {}
            self.stage = "exit"
        if self.stage == "exit":
            if view.exit_open is not True or view.holding is not False:
                return self._stop("exit_uncertain")
            return self._navigate(view.exit_x, False, view.approach_progress, carrying=False)
        carrying = self.stage == "carry"
        if (carrying and view.holding is not True) or (
            not carrying and view.holding is not False
        ):
            return self._stop("holding_uncertain")
        x = view.button_x if carrying else view.cube_x
        ready = view.placement_ready if carrying else view.pickup_ready
        return self._navigate(x, ready, view.approach_progress, carrying=carrying)

    def _navigate(self, x, ready, progress, *, carrying):
        if x is None or not math.isfinite(x) or not 0 <= x <= 1:
            return self._stop("target_lost")
        if self.was_forward:
            self.no_progress = 0 if progress is True else self.no_progress + 1
        self.was_forward = False
        if self.no_progress >= 8 or self.forward_ticks >= 96:
            return self._stop("stalled_or_forward_budget")
        error = x - 0.5
        if abs(error) > 0.055:
            self.stable = 0
            return {"mouse_dx": max(-48, min(48, round(error * 240)))}
        if ready is None:
            self.stable = 0
            return {}
        if ready:
            self.stable += 1
            if self.stable < 3:
                return {}
            self.stage = "verify_placement" if carrying else "verify_pickup"
            self.confirmation_ticks = self.stable = 0
            self.uses += 1
            return {"use": 1}
        self.stable = 0
        self.forward_ticks += 1
        self.was_forward = True
        return {"move_w": 1}

    def _verify(self, view):
        self.confirmation_ticks += 1
        placing = self.stage == "verify_placement"
        confirmed = (
            view.holding is False and view.activation_visible is True
            if placing else view.holding is True
        )
        self.stable = self.stable + 1 if confirmed else 0
        if self.stable >= 3:
            self.stage = "ready_for_exit" if placing else "carry"
            self.forward_ticks = self.no_progress = self.uses = self.stable = 0
        elif self.confirmation_ticks >= 12:
            if not placing and self.uses < 2 and view.holding is False and view.cube_x is not None:
                self.stage = "approach"
                self.stable = 0
            else:
                return self._stop("placement_unconfirmed" if placing else "pickup_unconfirmed")
        return {}

    def _stop(self, reason):
        self.stop_reason = reason
        return {}
