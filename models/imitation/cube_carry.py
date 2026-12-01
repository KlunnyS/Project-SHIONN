"""Bounded carry and placement pilot for the cube-button chamber."""

import cv2

from .cube_pickup import CubePickup, pickup_visual_observation
from .puzzle_landmarks import (
    activated_cube_observation,
    observe_floor_button_candidates,
)


class CubeCarry(CubePickup):
    place_cube = False
    minimum_button_confidence = 0.0
    early_carry_correction = False
    carry_side_offset = 0.14
    coordinated_carry_start = False
    contact_only = False
    reject_edge_contact = False
    direct_placement = False
    exit_detector = None
    traverse_exit = False

    def reset(self):
        super().reset()
        self.carrying = False
        self.coordinated_start_used = False
        self.held_missing = 0
        self.last_button = None
        self.button_missing = 0
        self.button_side = None
        self.button_stable = 0
        self.search_updates = 0
        self.carry_forward = 0
        self.carry_correction_pending = False
        self.carry_correction_occlusions = 0
        self.carry_correction_turn = 0
        self.carry_correction_step = None
        self.settle_updates = 0
        self.placement_stable = 0
        self.near_button = False
        self.near_reveal_updates = 0
        self.placement_probe_age = None
        self.placement_probe_steps = 0
        self.placement_reveal_turns = 0
        self.placement_reveal_pitches = 0
        self.placement_probe_settle = 0
        self.release_age = None
        self.activation_stable = 0
        self.held_contact_stable = 0
        self.staged_glow_missed = False
        self.motion_kind = None
        self.motion_reference = None
        self.motion_button = None
        self.motion_updates = 0
        self.exit_check = False
        self.exit_updates = 0
        self.exit_stable = 0
        self.last_exit_x = None
        self.exit_track_x = None
        self.exit_open = False
        self.exit_missing = 0
        self.exit_recovery_updates = 0
        self.exit_forward = 0
        self.exit_settle = 0

    def predict_with_diagnostics(self, frame):
        if self.exit_check:
            candidate = self.exit_detector.observe(frame, prior_x=self.exit_track_x)
            action = self.exit_check_step(candidate)
            if action:
                action = self._check_visual_motion(frame, action)
            return action, {
                "approach_stop": self.stop,
                "exit_check": {"open_candidate": candidate, "stable": self.exit_stable,
                               "search_updates": self.exit_updates,
                               "open_confirmed": self.exit_open,
                               "recovery_updates": self.exit_recovery_updates,
                               "forward_updates": self.exit_forward},
            }
        if not self.carrying:
            action, info = super().predict_with_diagnostics(frame)
            if self.stop == "pickup_visual_confirmation":
                self.stop = None
                self.carrying = True
                info.update(approach_stop=None, carry_transition="pickup_confirmed")
            return action, info

        area, glow, ring = pickup_visual_observation(frame)
        button_candidates = observe_floor_button_candidates(
            frame, include_high=not self.near_button
        )
        button_selected_index = (
            max(range(len(button_candidates)), key=lambda index: button_candidates[index].area)
            if button_candidates else None
        )
        seen = (
            button_candidates[button_selected_index]
            if button_selected_index is not None else None
        )
        if seen is not None and seen.confidence < self.minimum_button_confidence:
            seen = None
        activation, activation_x = activated_cube_observation(frame) if self.place_cube else (0, None)
        weak_hold = (
            self.held_ring is not None and ring is not None and area >= 400
            and abs(ring[0] - self.held_ring[0]) <= 0.065
            and abs(ring[1] - self.held_ring[1]) <= 0.09
        )
        if glow >= 48 and ring is not None and area >= 400:
            self.held_ring = ring
        action = self.carry_step(seen, glow, activation, weak_hold=weak_hold, activation_x=activation_x)
        placement_confirmed = self.stop == "placement_visual_confirmation"
        if placement_confirmed and self.exit_detector is not None:
            self.stop = None
            self.exit_check = True
        if action.get("mouse_dx") or action.get("mouse_dy") or any(action.get(key) for key in ("move_w", "move_a", "move_d")):
            action = self._check_visual_motion(frame, action, seen)
        return action, {
            "approach_stop": self.stop,
            "carry": {
                "button": seen._asdict() if seen is not None else None,
                "button_candidates": [candidate._asdict() for candidate in button_candidates],
                "button_selected_index": button_selected_index,
                "held_glow_pixels": glow, "held_ring_supported": weak_hold,
                "held_ring": ring,
                "forward_updates": self.carry_forward,
                "coordinated_start_used": self.coordinated_start_used,
                "approach_correction_turn": self.carry_correction_turn,
                "approach_correction_step": self.carry_correction_step,
                "approach_correction_pending": self.carry_correction_pending,
                "approach_correction_occlusions": self.carry_correction_occlusions,
                "search_updates": self.search_updates, "release_age": self.release_age,
                "activation_pixels": activation, "activation_stable": self.activation_stable,
                "activation_center_x": activation_x,
                "placement_confirmed": placement_confirmed,
                "held_contact_stable": self.held_contact_stable,
                "placement_probe_age": self.placement_probe_age,
                "placement_probe_steps": self.placement_probe_steps,
                "placement_reveal_turns": self.placement_reveal_turns,
            },
        }

    def exit_check_step(self, candidate):
        """Look for the open threshold without moving after release."""
        if self.stop:
            return {}
        if candidate is not None:
            self.exit_missing = 0
            x, _score = candidate
            consistent = self.last_exit_x is not None and abs(x - self.last_exit_x) <= 0.10
            self.exit_stable = self.exit_stable + 1 if consistent else 1
            self.last_exit_x = x
            if self.exit_stable < 3:
                return {}
            self.exit_open = True
            self.exit_track_x = x
            if not self.traverse_exit:
                return self._stop("open_exit_visual_confirmation")
            if self.exit_settle:
                self.exit_settle -= 1
                return {}
            error = x - 0.5
            if abs(error) > 0.06:
                return {"mouse_dx": max(-38, min(38, round(error * 180)))}
            if self.exit_forward >= 96:
                return self._stop("exit_forward_budget")
            self.exit_forward += 1
            if self.exit_forward % 8 == 0:
                self.exit_settle = 3
            return {"move_w": 1}
        self.exit_stable = 0
        self.last_exit_x = None
        if self.exit_open:
            self.exit_missing += 1
            if (
                self.traverse_exit and self.exit_track_x is not None
                and abs(self.exit_track_x - 0.5) > 0.16
            ):
                if self.exit_missing < 3:
                    return {}
                if self.exit_recovery_updates < 18:
                    self.exit_recovery_updates += 1
                    return {"mouse_dx": -24 if self.exit_track_x < 0.5 else 24}
            return self._stop("exit_view_lost") if self.exit_missing >= 6 else {}
        if self.exit_updates >= 120:
            return self._stop("open_exit_unconfirmed")
        self.exit_updates += 1
        return {"mouse_dx": -42}

    def _check_visual_motion(self, frame, action, button=None):
        """Stop when successive commands produce no change away from the held cube."""
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        patch = cv2.cvtColor(small[14:58, 12:65], cv2.COLOR_BGR2GRAY)
        if action.get("mouse_dx") or action.get("mouse_dy"):
            kind = "turn"
        elif action.get("move_a") or action.get("move_d"):
            kind = "strafe"
        else:
            kind = "forward"
        bearing_changed = (
            kind == "turn" and button is not None and self.motion_button is not None
            and (abs(button.x - self.motion_button.x) >= 0.008
                 or abs(button.y - self.motion_button.y) >= 0.008)
        )
        if (self.motion_kind != kind
                or abs(patch.astype("int16") - self.motion_reference).mean() >= 1.5
                or bearing_changed):
            self.motion_kind = kind
            self.motion_reference = patch
            self.motion_button = button
            self.motion_updates = 0
        if self.motion_updates >= 12:
            return self._stop(f"carry_visual_{kind}_stall")
        self.motion_updates += 1
        return action

    def carry_step(self, button, glow, activation, *, weak_hold=False, activation_x=None):
        if self.stop:
            return {}
        if self.release_age is not None:
            self.release_age += 1
            matched = activation >= 120 and glow < 48
            self.activation_stable = self.activation_stable + 1 if matched else 0
            if self.release_age >= 18 and self.activation_stable >= 9:
                return self._stop("placement_visual_confirmation")
            if self.release_age >= 36:
                return self._stop("placement_visual_uncertain")
            return {}
        edge_contact = (
            self.reject_edge_contact and button is not None
            and activation_x is not None and activation >= 400
            and abs(button.x - activation_x) > 0.12
        )
        if self.place_cube and self.near_button and glow >= 48 and activation >= 400 and not edge_contact:
            # The held cube can press the pad while hiding it. Let that
            # contact settle before use instead of steering through it.
            self.staged_glow_missed = False
            self.held_contact_stable += 1
            if self.held_contact_stable >= 16:
                self.release_age = 0
                return {"use": 1}
            return {}
        if self.contact_only:
            if activation >= 400 and self.held_contact_stable and not self.staged_glow_missed:
                self.staged_glow_missed = True
                self.held_contact_stable += 1
                return {}
            return self._stop("staged_contact_lost")
        self.held_contact_stable = 0
        if self.placement_probe_age is not None:
            self.placement_probe_age += 1
            if self.placement_probe_age > 36:
                # Finish only a stationary release check. Never extend the
                # camera or movement budget once the deadline has passed.
                candidate = (
                    self.placement_probe_age <= 43 and glow >= 48 and button is not None
                    and button.y >= 0.95 and button.area >= 220
                    and abs(button.x - 0.45) <= 0.04
                )
                if not candidate:
                    return self._stop("placement_reposition_budget")
            if self.placement_probe_settle:
                self.placement_probe_settle -= 1
                return {}
        if glow < 48:
            self.held_missing += 1
            self.button_stable = self.placement_stable = 0
            if weak_hold and self.held_missing < 72 and not self.carry_correction_pending:
                # Turning can recover the glow from a brighter background.
                # Reserve both walking and release for the stronger cue.
                if button is None:
                    return {"mouse_dx": 24 if self.button_side != -1 else -24}
                return {}
            return self._stop("carry_state_lost") if self.held_missing >= 8 else {}
        self.held_missing = 0
        if self.settle_updates:
            self.settle_updates -= 1
            return {}
        if button is None:
            self.button_missing += 1
            self.placement_stable = self.button_stable = 0
            if self.carry_correction_pending:
                if self.button_missing >= 4:
                    return self._stop("carry_correction_pad_lost")
                return {}
            if self.near_button or (self.last_button is not None and self.last_button.y >= 0.88):
                if self.button_missing < 4:
                    return {}
                if self.near_reveal_updates >= 16:
                    return self._stop("button_occluded_near_placement")
                self.near_reveal_updates += 1
                return {"mouse_dy": 16}
            if self.button_side is not None:
                if self.carry_correction_turn and self.button_missing == 3:
                    self.carry_correction_occlusions += 1
                    if self.carry_correction_occlusions >= 3:
                        return self._stop("carry_correction_repeated_occlusion")
                if self.button_missing <= 2:
                    return {}
                if self.button_missing > 16:
                    return self._stop("button_occlusion_budget")
                # Shift the expected pad away from the held cube in the image.
                return {"mouse_dx": -24 * self.button_side}
            if self.search_updates >= 100:
                return self._stop("button_search_budget")
            self.search_updates += 1
            return {"mouse_dx": 32 if self.last_button is None or self.last_button.x > 0.5 else -32}
        self.button_missing = 0
        if self.last_button is None or abs(button.x - self.last_button.x) > 0.15:
            self.button_stable = self.placement_stable = 0
        self.last_button = button
        self.button_stable += 1
        if self.button_stable < 3:
            return {}
        if self.button_side is None:
            self.button_side = 1 if button.x >= 0.5 else -1
        if (
            self.coordinated_carry_start and not self.coordinated_start_used
            and not self.near_button and self.carry_forward <= 4
            and 0.75 <= button.x <= 0.94 and 0.53 <= button.y <= 0.72
            and button.width >= 0.12 and button.area >= 350
        ):
            # Reacquire before walking again. This is one simultaneous
            # right turn and rightward pulse, with no forward command.
            self.coordinated_start_used = True
            self.settle_updates = 4
            self.button_stable = 0
            return {"mouse_dx": 32, "move_d": 1}
        if self.place_cube and self.early_carry_correction and not self.near_button:
            correction = self._correct_carry_approach(button)
            if correction is not None:
                return correction
        # Pickup pitches the camera down. Bring a far pad that appears high
        # in the frame back into the floor view before advancing.
        if button.y < 0.53:
            self.placement_stable = 0
            return {"mouse_dy": max(-28, round((button.y - 0.60) * 140))}
        near_strip = button.y >= 0.75 and button.area >= 750
        full_placement_view = button.y >= 0.92 and button.area >= 220
        self.near_button = self.near_button or near_strip or full_placement_view
        # A strip under a held cube is useful only after a prior close-pad
        # observation. Otherwise a small red component cannot authorize use.
        occluded_placement_view = (
            self.near_button and button.y >= 0.95 and button.area >= 65
            and abs(button.x - 0.45) <= 0.04
        )
        # Keep revealing once a partial strip starts the probe. A small
        # downward adjustment can move the strip above the entry band while
        # it is still too clipped to guide a step.
        needs_reveal = occluded_placement_view or (
            self.placement_probe_age is not None and button.y > 0.86
        )
        if self.place_cube and needs_reveal and not full_placement_view and not self.direct_placement:
            if self.placement_probe_age is None:
                self.placement_probe_age = 0
            self.placement_stable = 0
            self.placement_probe_settle = 2
            if self.placement_reveal_pitches >= 2 and self.placement_reveal_turns < 4:
                # Pitch can move a clipped strip vertically without exposing
                # its center. Shift it sideways from behind the held cube.
                self.placement_reveal_turns += 1
                return {"mouse_dx": -24 if button.x >= 0.45 else 24}
            self.placement_reveal_pitches += 1
            return {"mouse_dy": 16}
        if (
            not self.direct_placement and self.placement_probe_age is not None
            and self.placement_probe_steps < 2
            and 0.72 <= button.y <= 0.86 and button.area >= 900
            and button.confidence >= 0.9
        ):
            error = button.x - 0.50
            if abs(error) > 0.07:
                self.placement_probe_settle = 2
                return {"mouse_dx": max(-24, min(24, round(error * 120)))}
            self.placement_probe_steps += 1
            self.carry_forward += 1
            self.placement_stable = self.button_stable = 0
            self.placement_probe_settle = 4
            return {"move_w": 1}
        if self.near_button and button.y < 0.91:
            self.placement_stable = 0
            action = {"mouse_dy": max(-18, round((button.y - 0.94) * 125))}
            if abs(button.x - 0.45) > 0.16:
                action["mouse_dx"] = max(-35, min(35, round((button.x - 0.45) * 125)))
            return action
        placement_view = self.near_button or button.y >= 0.85
        side_offset = 0.14
        if self.carry_correction_turn and self.carry_correction_step is None:
            side_offset = 0.07
        elif button.y >= 0.63 and button.area >= 750 and button.width >= 0.12:
            # Keep the pad in view during early carry. Narrow the approach
            # angle only once the pad is clearly exposed.
            side_offset = self.carry_side_offset
        target_x = 0.45 if placement_view else 0.5 + side_offset * self.button_side
        error = button.x - target_x
        if abs(error) > (0.04 if placement_view else 0.055):
            self.placement_stable = 0
            return {"mouse_dx": max(-38, min(38, round(error * 165)))}
        if self.place_cube and full_placement_view and button.y < 0.95:
            # A low, aligned pad sighting can still be a poor release pose.
            # Keep the cube held and check again after a small pitch change.
            if self.placement_probe_age is None:
                self.placement_probe_age = 0
            self.placement_stable = 0
            self.placement_probe_settle = 2
            return {"mouse_dy": -6}
        if full_placement_view or occluded_placement_view:
            self.placement_stable += 1
            if self.placement_stable < 4:
                return {}
            if not self.place_cube:
                return self._stop("placement_pose_candidate")
            self.release_age = 0
            return {"use": 1}
        self.placement_stable = 0
        if self.near_button or button.y >= 0.92:
            # Red pixels can shrink behind the cube once the close view is
            # acquired. Never close the gap further on that partial cue.
            return {}
        if self.carry_forward >= 72:
            return self._stop("carry_forward_budget")
        self.carry_forward += 1
        if self.carry_forward % 6 == 0:
            self.settle_updates = 3
        return {"move_w": 1}

    def _correct_carry_approach(self, button):
        """Try one turn and, with fresh evidence, at most one lateral pulse."""
        error = button.x - 0.5
        clear = (
            0.63 <= button.y <= 0.72 and button.area >= 750
            and button.width >= 0.12 and button.confidence >= 0.9
        )
        if self.carry_correction_pending:
            self.carry_correction_pending = False
            if (
                self.carry_correction_step is None and clear and abs(error) >= 0.12
                and error * self.carry_correction_turn > 0
            ):
                self.carry_correction_step = "move_d" if error > 0 else "move_a"
                self.carry_correction_pending = True
                self.settle_updates = 4
                self.button_stable = 0
                return {self.carry_correction_step: 1}
        elif not self.carry_correction_turn and clear and abs(error) >= 0.14:
            self.carry_correction_turn = 28 if error > 0 else -28
            self.carry_correction_pending = True
            self.settle_updates = 3
            self.button_stable = 0
            return {"mouse_dx": self.carry_correction_turn}
        return None
