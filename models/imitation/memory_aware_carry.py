"""Experimental screenshot-only carry variant with bounded target reacquisition."""

import math

from .cube_carry import CubeCarry
from .puzzle_landmarks import observe_floor_button
from .visual_memory import BoundedVisualReacquirer, VisualObjectMemory


class MemoryAwareCubeCarry(CubeCarry):
    """Replace the legacy blind button sweep with uncertainty-aware reacquisition.

    This variant remembers only screenshot-derived relative bearing and visually
    inferred state. Without calibrated camera gain, any yaw action invalidates
    that bearing and the reacquirer performs a bounded stationary sweep.
    """

    memory_search_updates = 48
    memory_mouse_step = 32
    minimum_button_confidence = 0.6
    cube_memory_search_updates = 48
    cube_memory_mouse_step = 32

    def reset(self):
        super().reset()
        self.visual_memory = VisualObjectMemory()
        self.button_reacquirer = BoundedVisualReacquirer(
            max_updates=self.memory_search_updates,
            mouse_step=self.memory_mouse_step,
        )
        self.cube_reacquirer = BoundedVisualReacquirer(
            max_updates=self.cube_memory_search_updates,
            mouse_step=self.cube_memory_mouse_step,
        )
        self.cube_memory_tracking = False
        self.cube_recovery_budget_resumes = 0
        self.last_policy_action = {}

    def reset_memory(self):
        super().reset_memory()
        self.visual_memory = VisualObjectMemory()
        self.button_reacquirer = BoundedVisualReacquirer(
            max_updates=self.memory_search_updates,
            mouse_step=self.memory_mouse_step,
        )
        self.cube_reacquirer = BoundedVisualReacquirer(
            max_updates=self.cube_memory_search_updates,
            mouse_step=self.cube_memory_mouse_step,
        )
        self.cube_memory_tracking = False
        self.cube_recovery_budget_resumes = 0
        self.last_policy_action = {}

    def predict_with_diagnostics(self, frame):
        self.visual_memory.advance(self.last_policy_action)
        self.last_policy_action = {}

        carrying_without_exit_search = self.carrying and not self.exit_check
        button = None if self.exit_check else observe_floor_button(
            frame, include_high=not self.near_button
        )
        trusted_button = (
            button is not None
            and button.confidence >= self.minimum_button_confidence
        )
        if trusted_button:
            self.visual_memory.observe(
                "pressure_button",
                button.x - 0.5,
                button.confidence,
                category="pressure_button",
                state="visually_detected",
            )
            self.button_reacquirer.step(self.visual_memory, "pressure_button")

        action, diagnostics = super().predict_with_diagnostics(frame)
        cube = diagnostics.get("cube")
        cube_confidence = cube.get("confidence") if cube is not None else None
        cube_x = cube.get("x") if cube is not None else None
        cube_visible = (
            isinstance(cube_confidence, (int, float))
            and isinstance(cube_x, (int, float))
            and math.isfinite(cube_confidence)
            and math.isfinite(cube_x)
            and 0.0 <= cube_confidence <= 1.0
            and 0.0 <= cube_x <= 1.0
            and cube_confidence >= 0.5
        )
        tracked_cube_before = self.cube_memory_tracking
        self.cube_memory_tracking = self.cube_memory_tracking or self.acquired
        cube_reacquisition_active = False
        pickup_window_active = not self.carrying and (
            self.near_frames > 0 or self.pickup_wait is not None
        )

        if cube_visible:
            self.visual_memory.observe(
                "cube", cube_x - 0.5, cube_confidence,
                category="cube",
                state="held" if self.carrying else "grounded",
            )
            if (
                self.stop == "recovery_budget"
                and not self.carrying
                and tracked_cube_before
                and self.cube_recovery_budget_resumes < 1
            ):
                # The base approach can exhaust its loss-recovery allowance
                # on the same observation that the cube becomes visible again.
                # Let one stable reacquisition attempt consume that screenshot;
                # keep the base recovery counter and all later stop budgets.
                self.stop = None
                self.cube_recovery_budget_resumes += 1
            # A visible detector result ends the bounded search, even if the
            # normal approach rule chooses a new steering action this tick.
            self.cube_reacquirer.step(self.visual_memory, "cube")
        elif tracked_cube_before and not self.carrying and not pickup_window_active and self.stop in (
            None, "recovery_budget", "recovery_target_lost",
        ):
            # The base approach recovery can exhaust after a few missing
            # frames. Once this variant has tracked a cube, give screenshot
            # memory a bounded stationary sweep before declaring it lost.
            if self.stop in ("recovery_budget", "recovery_target_lost"):
                self.stop = None
            cube_reacquisition_active = True
            search_action = self.cube_reacquirer.step(
                self.visual_memory, "cube"
            )
            if search_action is not None:
                action = search_action
                if self.cube_reacquirer.stop_reason == "target_lost":
                    self._stop("cube_memory_reacquisition_exhausted")
                    action = {}

        # Preserve the base controller's close-placement reveal behavior, but
        # do not let its blind far-button sweep spend the full miss budget
        # before memory searches back toward the last trusted view.
        base_button_search_exhausted = self.stop in (
            "button_occlusion_budget", "button_search_budget",
            "button_occluded_near_placement",
            "carry_correction_repeated_occlusion",
        )
        base_button_search_started = (
            self.button_missing >= 3
            and self.button_side is not None
            and not self.near_button
        )
        button_reacquisition_active = (
            carrying_without_exit_search
            and not trusted_button
            and (
                base_button_search_started
                or (
                    base_button_search_exhausted
                    and (not self.near_button or self.stop == "button_occluded_near_placement")
                )
            )
        )
        if button_reacquisition_active:
            # Let memory take over only after an explicit base-search or
            # near-placement occlusion stop; preserve every unrelated stop.
            if self.stop in (
                "button_occlusion_budget", "button_search_budget",
                "button_occluded_near_placement",
                "carry_correction_repeated_occlusion",
            ):
                self.stop = None
            search_action = self.button_reacquirer.step(
                self.visual_memory, "pressure_button"
            )
            if search_action is not None:
                action = search_action
                if self.button_reacquirer.stop_reason == "target_lost":
                    self._stop("memory_reacquisition_exhausted")
                    action = {}

        self.last_policy_action = action
        carry = diagnostics.get("carry", {})
        if self.carrying and carry.get("held_ring_supported"):
            ring = carry.get("held_ring")
            if ring is not None:
                # This is an internal trust weight for a visually supported
                # ring, not a calibrated probability.
                self.visual_memory.observe(
                    "cube", ring[0] - 0.5, 0.8,
                    category="cube", state="held",
                )
        if diagnostics.get("carry_transition") == "pickup_confirmed":
            self.visual_memory.update_state("cube", "held")
        if diagnostics.get("carry", {}).get("placement_confirmed"):
            self.visual_memory.update_state("cube", "placement_confirmed")

        record = self.visual_memory.get("pressure_button")
        diagnostics["visual_memory"] = {
            "button_candidate_visible": button is not None,
            "button_candidate": button._asdict() if button is not None else None,
            "button_visible": trusted_button,
            "minimum_button_confidence": self.minimum_button_confidence,
            "bearing": record.bearing if record is not None else None,
            "search_direction": record.search_direction if record is not None else None,
            "confidence": record.confidence if record is not None else None,
            "uncertainty": record.uncertainty if record is not None else None,
            "reacquisition_updates": self.button_reacquirer.updates,
            "reacquisition_active": button_reacquisition_active,
            "reacquisition_max_updates": self.button_reacquirer.max_updates,
            "reacquisition_mouse_step": self.button_reacquirer.mouse_step,
            "reacquisition_scan_origin_direction": (
                self.button_reacquirer.scan_origin_direction
            ),
            "reacquisition_stop": self.button_reacquirer.stop_reason,
            "reacquisition_deferred_for_base_controller": (
                carrying_without_exit_search
                and not trusted_button
                and not button_reacquisition_active
                and self.stop is None
            ),
            "cube_reacquisition_updates": self.cube_reacquirer.updates,
            "cube_reacquisition_active": cube_reacquisition_active,
            "cube_reacquisition_max_updates": self.cube_reacquirer.max_updates,
            "cube_reacquisition_mouse_step": self.cube_reacquirer.mouse_step,
            "cube_reacquisition_scan_origin_direction": (
                self.cube_reacquirer.scan_origin_direction
            ),
            "cube_reacquisition_stop": self.cube_reacquirer.stop_reason,
            "cube_recovery_budget_resumes": self.cube_recovery_budget_resumes,
            "cube_reacquisition_suppressed_for_pickup": pickup_window_active,
            "cube": self._object_memory_diagnostics("cube"),
        }
        # The base policy may have emitted a stop before memory handled it.
        # Keep the runner-facing stop diagnostic synchronized with final state.
        diagnostics["approach_stop"] = self.stop
        return action, diagnostics

    def _object_memory_diagnostics(self, name):
        record = self.visual_memory.get(name)
        return {
            "visible": record.visible if record is not None else False,
            "bearing": record.bearing if record is not None else None,
            "confidence": record.confidence if record is not None else None,
            "uncertainty": record.uncertainty if record is not None else None,
            "last_seen_tick": record.last_seen_tick if record is not None else None,
            "state": record.state if record is not None else None,
            "needs_reacquisition": self.visual_memory.needs_reacquisition(name),
        }
