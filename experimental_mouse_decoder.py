"""Experimental reconstruction only. Production MouseBins/inference stay unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from models.imitation.visual_targets import sha256

SCHEMA = "shionn_experimental_mouse_decoder_v1"


def encode(values, bins):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite [N,2] mouse counts")
    result = np.zeros(values.shape, dtype=np.int64)
    for axis, name in enumerate(("dx", "dy")):
        edges = np.asarray(bins[name]["magnitude_edges"], dtype=np.float32)
        n = len(edges) + 1
        magnitude = np.searchsorted(edges, np.abs(values[:, axis]), side="left")
        result[:, axis] = np.where(
            values[:, axis] < 0, n - 1 - magnitude, n + 1 + magnitude
        )
        result[values[:, axis] == 0, axis] = n
    return result


class ExperimentalMouseDecoder:
    """Class-only decoding; fractional rounding carry is reset on stop/reversal.

    No raw oracle count enters step(). It cannot recover lost within-bin magnitude.
    """

    def __init__(self, bins, representatives, *, mode="stateless"):
        if mode not in ("stateless", "fractional_carry"):
            raise ValueError("Unknown experimental decoding mode")
        self.zero = [len(bins[name]["magnitude_edges"]) + 1 for name in ("dx", "dy")]
        self.tables = []
        for axis, name in enumerate(("dx", "dy")):
            table = np.asarray(representatives[name], dtype=np.float64)
            baseline = np.asarray(bins[name]["representatives"], dtype=np.float64)
            if (
                table.shape != baseline.shape
                or not np.isfinite(table).all()
                or table[self.zero[axis]] != 0
                or np.any(np.diff(table) < 0)
                or np.any(table[: self.zero[axis]] > 0)
                or np.any(table[self.zero[axis] + 1 :] < 0)
                or np.any((baseline != 0) & (np.abs(table) < 1))
            ):
                raise ValueError(
                    "Representative table changes class/zero/sign contract"
                )
            if np.any(np.abs(table) > 10000):
                raise ValueError("Representative bound exceeded")
            self.tables.append(table)
        self.mode = mode
        self.reset()

    def reset(self):
        self.residual = [0.0, 0.0]
        self.previous_sign = [0, 0]
        self.discarded_residual = 0.0

    def step(self, classes):
        if len(classes) != 2:
            raise ValueError("Two classes required")
        output = []
        for axis, index in enumerate(classes):
            if (
                isinstance(index, (bool, np.bool_))
                or not isinstance(index, (int, np.integer))
                or not 0 <= index < len(self.tables[axis])
            ):
                raise ValueError("Invalid class index")
            value = float(self.tables[axis][index])
            sign = int(np.sign(value))
            if index == self.zero[axis] or sign != self.previous_sign[axis]:
                self.discarded_residual += abs(self.residual[axis])
                self.residual[axis] = 0.0
            if index == self.zero[axis]:
                emitted = 0
            else:
                proposed = value + (
                    self.residual[axis] if self.mode == "fractional_carry" else 0.0
                )
                emitted = int(np.rint(proposed))
                if emitted == 0 and sign:
                    emitted = sign  # Preserve nonzero-class motion at half-count ties.
                if emitted * sign < 0:
                    raise ValueError("Residual reversed movement")
                self.residual[axis] = (
                    proposed - emitted if self.mode == "fractional_carry" else 0.0
                )
                if abs(self.residual[axis]) > 0.50000001:
                    raise AssertionError("Rounding carry outside half count")
            self.previous_sign[axis] = sign
            output.append(emitted)
        return output

    def sequence(self, classes):
        self.reset()
        classes = np.asarray(classes)
        if (
            classes.ndim != 2
            or classes.shape[1] != 2
            or not np.issubdtype(classes.dtype, np.integer)
        ):
            raise ValueError("Expected integer [N,2] classes")
        if any(
            np.any(
                (classes[:, axis] < 0) | (classes[:, axis] >= len(self.tables[axis]))
            )
            for axis in range(2)
        ):
            raise ValueError("Invalid class index")
        if self.mode == "stateless":
            result = np.column_stack(
                [np.rint(self.tables[axis][classes[:, axis]]) for axis in range(2)]
            ).astype(np.int64)
        else:
            result = np.asarray(
                [self.step(row) for row in classes], dtype=np.int64
            ).reshape(-1, 2)
        pending = list(self.residual)
        discarded = self.discarded_residual
        self.reset()  # End/termination never emits a compensating pulse.
        return result, dict(
            pending_discarded_at_end=pending, discarded_at_stops_or_reversals=discarded
        )


def load_candidate(path, candidate_id, source):
    path = Path(path)
    if path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("Decoder manifest exceeds bound")
    manifest = json.loads(path.read_text())
    oracle = source["metadata"]["oracle"]
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("reference_checkpoint_sha256") != oracle["checkpoint_sha256"]
        or manifest.get("reference_sidecar_sha256") != oracle["sidecar_sha256"]
        or manifest.get("reference_mouse_bins") != oracle["mouse_bins"]
    ):
        raise ValueError("Experimental decoder reference mismatch")
    if (
        manifest.get("training_approved") is not False
        or manifest.get("fit_scope") != "original_checkpoint_TRAIN_only"
    ):
        raise ValueError("Invalid experimental provenance")
    candidates = manifest.get("candidates", {})
    if candidate_id not in candidates:
        raise ValueError("Unknown decoder candidate")
    candidate = candidates[candidate_id]
    if candidate.get("live_replay_eligible") is not True:
        raise ValueError("Candidate is offline-only; live replay not eligible")
    for name in ("dx", "dy"):
        current = np.asarray(oracle["mouse_bins"][name]["representatives"], dtype=float)
        proposed = np.asarray(candidate["representatives"][name], dtype=float)
        if proposed.shape != current.shape or np.any(
            np.abs(proposed - current) > np.abs(current) * 0.25 + 1e-9
        ):
            raise ValueError("Live representative exceeds25percent change bound")

    decoder = ExperimentalMouseDecoder(
        oracle["mouse_bins"], candidate["representatives"], mode=candidate["mode"]
    )
    return decoder, {
        "manifest": str(path.resolve()),
        "manifest_sha256": sha256(path),
        "candidate_id": candidate_id,
        "mode": candidate["mode"],
        "production_decoder_changed": False,
    }


class ExperimentalPolicyDecoder:
    """Explicit opt-in wrapper; unchanged network heads/weights and binary actions."""

    def __init__(self, policy, checkpoint, manifest, candidate_id):
        if policy.mouse_bins is None:
            raise ValueError("Experimental class decoder requires binned heads")
        checkpoint = Path(checkpoint)
        source = {
            "metadata": {
                "oracle": {
                    "checkpoint_sha256": sha256(checkpoint),
                    "sidecar_sha256": sha256(checkpoint.with_suffix(".json")),
                    "mouse_bins": policy.mouse_bins.config,
                }
            }
        }
        self.policy = policy
        self.decoder, self.identity = load_candidate(manifest, candidate_id, source)

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self):
        self.policy.reset()
        self.decoder.reset()

    def reset_memory(self):
        self.policy.reset_memory()
        self.decoder.reset()

    def decode(self, result):
        action, diagnostics = result
        probabilities = diagnostics.get("mouse_bin_probabilities")
        if probabilities is None:
            raise ValueError("Missing original class probabilities")
        classes = []
        for axis_index, axis in enumerate(("dx", "dy")):
            p = np.asarray(probabilities[axis], dtype=float)
            if (
                p.shape != (len(self.decoder.tables[axis_index]),)
                or not np.isfinite(p).all()
                or np.any(p < 0)
                or not np.isclose(p.sum(), 1, atol=1e-5)
            ):
                raise ValueError("Invalid class probability vector")
            classes.append(int(np.argmax(p)))
        counts = self.decoder.step(classes)
        action = dict(action)
        action["mouse_dx"], action["mouse_dy"] = counts
        diagnostics = dict(diagnostics)
        diagnostics["experimental_mouse_decoder"] = dict(self.identity, classes=classes)
        return action, diagnostics

    def predict_with_diagnostics(self, frame=None):
        return self.decode(self.policy.predict_with_diagnostics(frame))

    def predict_stacked_tensor(self, *args, **kwargs):
        return self.decode(self.policy.predict_stacked_tensor(*args, **kwargs))

    def predict(self, frame=None):
        return self.predict_with_diagnostics(frame)[0]

    def apply(self, controller, frame=None):
        """Apply the wrapped, experimentally decoded prediction to a controller."""
        action = self.predict(frame)
        controller.apply_action(action)
        return action
