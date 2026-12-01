"""Uncertainty-aware memory for screenshot-derived puzzle landmarks.

Bearings are relative to the current camera, not world coordinates. A camera
motion can be integrated only when an empirically calibrated conversion is
provided; otherwise the old bearing is invalidated and reacquisition is
required. Object identity and visually inferred state remain in memory.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ObjectRecord:
    category: str
    bearing: float | None
    confidence: float
    uncertainty: float
    last_seen_tick: int
    visible: bool
    state: str | None
    search_direction: int | None = None


class VisualObjectMemory:
    """Track visual evidence and a coarse look-back direction when yaw is unknown."""

    def __init__(
        self, *, mouse_dx_to_bearing: float | None = None,
        confidence_decay: float = 0.97, max_age: int = 48,
        max_uncertainty: float = 0.18,
    ):
        if mouse_dx_to_bearing is not None and (
            not math.isfinite(mouse_dx_to_bearing) or mouse_dx_to_bearing <= 0
        ):
            raise ValueError("mouse_dx_to_bearing must be finite and positive")
        if not 0 < confidence_decay <= 1:
            raise ValueError("confidence_decay must be in (0, 1]")
        if max_age < 1 or not 0 < max_uncertainty <= 1:
            raise ValueError("invalid memory limits")
        self.mouse_dx_to_bearing = mouse_dx_to_bearing
        self.confidence_decay = confidence_decay
        self.max_age = max_age
        self.max_uncertainty = max_uncertainty
        self.tick = 0
        self.records: dict[str, ObjectRecord] = {}

    def advance(self, action: dict | None = None) -> None:
        """Advance memory one control tick using the action just applied."""
        action = action or {}
        self.tick += 1
        dx = action.get("mouse_dx", 0) or 0
        translating = any(action.get(key, 0) for key in ("move_w", "move_a", "move_s", "move_d"))
        updated = {}
        for name, record in self.records.items():
            bearing = record.bearing
            uncertainty = record.uncertainty
            search_direction = record.search_direction
            if dx:
                if self.mouse_dx_to_bearing is None or bearing is None:
                    if bearing is not None:
                        # Preserve only the direction needed to turn back
                        # toward the last observed view; discard its stale angle.
                        search_direction = -1 if dx > 0 else 1
                    bearing = None
                    uncertainty = 1.0
                else:
                    bearing -= dx * self.mouse_dx_to_bearing
                    uncertainty = min(1.0, uncertainty + abs(dx) * self.mouse_dx_to_bearing * 0.05)
            if translating and bearing is not None:
                # Translation changes relative bearing by parallax; without a
                # depth estimate, represent that uncertainty conservatively.
                uncertainty = min(1.0, uncertainty + 0.015)
            confidence = record.confidence * self.confidence_decay
            age = self.tick - record.last_seen_tick
            if age > self.max_age or confidence < 0.15:
                bearing = None
                uncertainty = 1.0
            updated[name] = ObjectRecord(
                record.category, bearing, confidence, uncertainty,
                record.last_seen_tick, False, record.state, search_direction,
            )
        self.records = updated

    def observe(
        self, name: str, bearing: float, confidence: float, *,
        category: str | None = None, state: str | None = None,
    ) -> ObjectRecord:
        """Store a fresh screenshot bearing (screen center is zero)."""
        if not name or not math.isfinite(bearing):
            raise ValueError("object name and finite bearing are required")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("confidence must be finite and in [0, 1]")
        record = ObjectRecord(
            category or name, bearing, confidence, 0.02, self.tick, True, state,
            (1 if bearing > 0 else -1 if bearing < 0 else None),
        )
        self.records[name] = record
        return record

    def get(self, name: str) -> ObjectRecord | None:
        return self.records.get(name)

    def update_state(self, name: str, state: str | None) -> ObjectRecord | None:
        """Update visually confirmed object state without refreshing its bearing."""
        record = self.records.get(name)
        if record is None:
            return None
        updated = ObjectRecord(
            record.category, record.bearing, record.confidence,
            record.uncertainty, record.last_seen_tick, record.visible, state,
            record.search_direction,
        )
        self.records[name] = updated
        return updated

    def actionable_bearing(self, name: str) -> float | None:
        """Return a predicted bearing only while age and uncertainty permit."""
        record = self.records.get(name)
        if record is None:
            return None
        age = self.tick - record.last_seen_tick
        if (
            record.visible or record.bearing is None or age > self.max_age
            or record.confidence < 0.35 or record.uncertainty > self.max_uncertainty
        ):
            return None
        return record.bearing

    def needs_reacquisition(self, name: str) -> bool:
        record = self.records.get(name)
        return record is None or (not record.visible and self.actionable_bearing(name) is None)


class BoundedVisualReacquirer:
    """Stationary camera search that never treats a stale bearing as truth."""

    def __init__(self, *, max_updates: int = 24, mouse_step: int = 32):
        if max_updates < 1 or mouse_step < 1:
            raise ValueError("reacquisition limits must be positive")
        self.max_updates = max_updates
        self.mouse_step = mouse_step
        self.updates = 0
        self.stop_reason = None
        self.scan_origin_direction: int | None = None

    def step(self, memory: VisualObjectMemory, name: str) -> dict | None:
        """Return a bounded search action, None if visible, or {} if exhausted."""
        record = memory.get(name)
        if record is not None and record.visible:
            self.updates = 0
            self.stop_reason = None
            self.scan_origin_direction = None
            return None
        if self.updates >= self.max_updates:
            self.stop_reason = "target_lost"
            return {}
        if self.scan_origin_direction is None:
            bearing = memory.actionable_bearing(name)
            if bearing is not None and abs(bearing) > 0.055:
                self.scan_origin_direction = 1 if bearing > 0 else -1
            elif record is not None and record.search_direction is not None:
                self.scan_origin_direction = record.search_direction
            else:
                self.scan_origin_direction = -1

        # Latch the initial direction. Memory.advance() invalidates an
        # uncalibrated bearing and records the direction back toward the prior
        # view; consulting that changing hint every tick would reverse a scan
        # after each mouse update. This four-phase sweep starts toward the
        # remembered view, then covers the opposite side while remaining still.
        phase = (self.updates // 6) % 4
        phase_direction = (1, -1, -1, 1)[phase]
        direction = self.scan_origin_direction * phase_direction
        self.updates += 1
        return {"mouse_dx": self.mouse_step * direction}
