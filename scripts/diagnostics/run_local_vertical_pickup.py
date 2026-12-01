"""Run the normal cube policy with an opt-in local pitch cue during pickup."""

import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.imitation.cube_approach import SustainedCubeApproach
from models.imitation.cube_carry import CubeCarry
from models.imitation.cube_pickup import CubePickup, pickup_visual_observation
from models.imitation.puzzle_landmarks import observe_floor_button


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def install_local_vertical_aim():
    original_aim = SustainedCubeApproach._aim_for_pickup
    original_predict = CubePickup.predict_with_diagnostics

    def local_aim(self, confidence, x, y):
        ring = getattr(self, "_pickup_aim_ring", None)
        previous = self.aim_last
        self._pickup_vertical_cue = "detector"
        if (ring is None or abs(ring[0] - x) > 0.09 or confidence < 0.50
                or math.dist(previous, (x, y)) > 0.12):
            return original_aim(self, confidence, x, y)

        self._pickup_vertical_cue = "local_ring"
        local_reference = (previous[0], ring[1])
        self.aim_last = local_reference
        try:
            return original_aim(self, confidence, x, ring[1])
        finally:
            self.aim_last = previous if self.aim_last is local_reference else (x, y)

    def predict_with_local_ring(self, frame):
        self._pickup_aim_ring = pickup_visual_observation(frame)[2]
        self._pickup_vertical_cue = None
        action, diagnostics = original_predict(self, frame)
        cue = self._pickup_vertical_cue
        if cue is not None and diagnostics and "pickup" in diagnostics:
            diagnostics["pickup"]["vertical_aim_cue"] = cue
        return action, diagnostics

    SustainedCubeApproach._aim_for_pickup = local_aim
    CubePickup.predict_with_diagnostics = predict_with_local_ring


def install_left_recovery_probe(max_updates):
    """Create a held-cube left view, then label a short bearing-rule correction."""
    original_predict = CubeCarry.predict_with_diagnostics

    def predict_with_probe(self, frame):
        state = getattr(self, "_left_recovery_probe_state", None)
        active_states = {"armed", "turning_to_left", "lateral_probe"}
        if self.carrying and state in active_states:
            area, glow, ring = pickup_visual_observation(frame)
            button = observe_floor_button(frame, include_high=True)
            held_visible = (
                self.held_ring is not None and ring is not None and area >= 400
                and abs(ring[0] - self.held_ring[0]) <= 0.065
                and abs(ring[1] - self.held_ring[1]) <= 0.09
            )
            if glow >= 48 and area >= 400 and ring is not None:
                self.held_ring = ring
            button_visible = button is not None and button.area >= 80 and button.width >= 0.07 and button.confidence >= 0.55
            clear_button = button is not None and button.area >= 150 and button.width >= 0.07 and button.confidence >= 0.8
            if not held_visible:
                self._left_recovery_probe_state = "aborted_hold_lost"
            elif state == "armed":
                if not button_visible or not 0.30 <= button.y <= 0.82:
                    action, diagnostics = original_predict(self, frame)
                    diagnostics["carry_left_recovery_probe"] = {
                        "state": "waiting_for_pad", "updates": getattr(self, "_left_recovery_probe_updates", 0),
                    }
                    return action, diagnostics
                previous_x = getattr(self, "_left_recovery_probe_last_x", None)
                stable = getattr(self, "_left_recovery_probe_stable", 0) + 1 if previous_x is not None and abs(button.x - previous_x) <= 0.08 else 1
                self._left_recovery_probe_stable = stable
                self._left_recovery_probe_last_x = button.x
                if stable < 2:
                    return {}, {
                        "approach_stop": self.stop,
                        "carry_left_recovery_probe": {
                            "state": "settling_visible_pad", "updates": 0,
                            "button_x": button.x, "button_y": button.y,
                        },
                    }
                self._left_recovery_probe_state = "turning_to_left"
                state = "turning_to_left"
            if state == "turning_to_left":
                if not button_visible:
                    self._left_recovery_probe_state = "aborted_pad_lost"
                elif button.x <= 0.64:
                    self._left_recovery_probe_state = "lateral_probe"
                    self._left_recovery_probe_strafe_updates = 0
                    self._left_recovery_probe_last_x = button.x
                    state = "lateral_probe"
                else:
                    updates = getattr(self, "_left_recovery_probe_updates", 0)
                    if updates >= max_updates:
                        self._left_recovery_probe_state = "aborted_yaw_budget"
                    else:
                        self._left_recovery_probe_updates = updates + 1
                        return {"mouse_dx": 38}, {
                            "approach_stop": self.stop,
                            "carry_left_recovery_probe": {
                                "state": "intervention_yaw",
                                "updates": self._left_recovery_probe_updates,
                                "button_x": button.x, "button_y": button.y,
                            },
                        }
            if state == "lateral_probe":
                if not button_visible:
                    self._left_recovery_probe_state = "aborted_pad_lost"
                elif clear_button and button.x <= 0.585:
                    # The held cube can mask the pad center while color remains
                    # detectable. Preserve this view for review; do not label it.
                    self._left_recovery_probe_state = "aborted_center_untrusted"
                else:
                    self._left_recovery_probe_clear_stable = 0
                    updates = getattr(self, "_left_recovery_probe_strafe_updates", 0)
                    if updates >= 4:
                        self._left_recovery_probe_state = "aborted_strafe_budget"
                    else:
                        previous_x = getattr(self, "_left_recovery_probe_last_x", button.x)
                        direction = getattr(self, "_left_recovery_probe_strafe_direction", "move_d")
                        if button.x - previous_x > 0.004:
                            direction = "move_a" if direction == "move_d" else "move_d"
                        self._left_recovery_probe_strafe_direction = direction
                        self._left_recovery_probe_last_x = button.x
                        self._left_recovery_probe_strafe_updates = updates + 1
                        return {direction: 1}, {
                            "approach_stop": self.stop,
                            "carry_left_recovery_probe": {
                                "state": "intervention_lateral_step",
                                "updates": self._left_recovery_probe_updates,
                                "strafe_updates": self._left_recovery_probe_strafe_updates,
                                "direction": direction,
                                "button_x": button.x, "button_y": button.y,
                            },
                        }
        action, diagnostics = original_predict(self, frame)
        if diagnostics and diagnostics.get("carry_transition") == "pickup_confirmed":
            self._left_recovery_probe_state = "armed"
            self._left_recovery_probe_updates = 0
            self._left_recovery_probe_stable = 0
        state = getattr(self, "_left_recovery_probe_state", None)
        if diagnostics and state is not None and not state.startswith("aborted_"):
            diagnostics["carry_left_recovery_probe"] = {
                "state": state,
                "updates": getattr(self, "_left_recovery_probe_updates", 0),
            }
        return action, diagnostics

    CubeCarry.predict_with_diagnostics = predict_with_probe


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    flag = "--cube-pickup-local-vertical-aim"
    probe_flag = "--cube-carry-left-recovery-probe"
    probe_budget_flag = "--cube-carry-left-probe-max-updates"
    probe_enabled = args.count(probe_flag) == 1
    if probe_flag in args:
        args.remove(probe_flag)
    probe_budget = 72
    if probe_budget_flag in args:
        index = args.index(probe_budget_flag)
        try:
            probe_budget = int(args[index + 1])
        except (IndexError, ValueError):
            raise SystemExit(f"{probe_budget_flag} requires a positive integer")
        del args[index:index + 2]
        if probe_budget <= 0:
            raise SystemExit(f"{probe_budget_flag} requires a positive integer")
    if "-h" in args or "--help" in args:
        print(f"Diagnostic launcher; include {flag} to enable local vertical pickup aim.")
        print(f"Include {probe_flag} to collect bounded, visually gated carry recovery labels.")
        print(f"{probe_budget_flag} defaults to 72 mouse updates.")
        args = [item for item in args if item != flag]
        import run_imitation
        run_imitation.main(argv=args)
        return
    if args.count(flag) != 1:
        raise SystemExit(f"Pass {flag} exactly once to enable this diagnostic mode")
    args.remove(flag)

    import run_imitation

    parsed = run_imitation.parse_args(args)
    if not parsed.cube_autonomous_pickup or parsed.cube_approach is None:
        raise SystemExit(f"{flag} requires --cube-autonomous-pickup and --cube-approach")
    if parsed.recording_dir is None:
        raise SystemExit(f"{flag} requires --recording-dir for experiment provenance")
    if probe_enabled and (not parsed.cube_carry or not parsed.cube_place):
        raise SystemExit(f"{probe_flag} requires --cube-carry and --cube-place")
    install_local_vertical_aim()
    if probe_enabled:
        install_left_recovery_probe(probe_budget)
    parsed.recording_dir.mkdir(parents=True, exist_ok=True)
    source_paths = [
        Path(__file__), Path(run_imitation.__file__),
        Path("models/imitation/cube_pickup.py"),
        Path("models/imitation/cube_approach.py"),
        Path("models/imitation/cube_carry.py"),
        parsed.cube_approach,
    ]
    if parsed.cube_verify_exit is not None:
        source_paths.append(parsed.cube_verify_exit)
    metadata = {
        "mode": "local_vertical_pickup_aim",
        "flag": flag,
        "arguments": args,
        "sha256": {str(path): fingerprint(path) for path in source_paths},
        "preserved_gates": [
            "global yaw and continuity checks",
            "existing vertical aim band",
            "existing movement caps",
            "single-use behavior and screenshot confirmation",
        ],
    }
    if probe_enabled:
        metadata["carry_left_recovery_probe"] = {
            "mouse_dx_per_update": 38,
            "max_updates": probe_budget,
            "yaw_end_condition": "pad x <= 0.64",
            "lateral_probe": "at most 4 single-tick strafes, feedback-switch direction to reduce pad x",
            "center_trust_gate": "abort without labels at x <= 0.585 because the held cube may occlude the pad center",
            "requires_visible_held_cube_and_pad": True,
            "yaw_and_lateral_intervention_actions_are_not_teacher_labels": True,
            "generates_teacher_labels": False,
        }
    (parsed.recording_dir / "local_vertical_experiment.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    run_imitation.main(argv=args)


if __name__ == "__main__":
    main()
