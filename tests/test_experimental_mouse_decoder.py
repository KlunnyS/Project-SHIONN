import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.analysis.analyze_mouse_quantization import axis_metrics
from experimental_mouse_decoder import (
    SCHEMA,
    ExperimentalMouseDecoder,
    ExperimentalPolicyDecoder,
    encode,
    load_candidate,
)
from models.imitation.mouse_bins import MouseBins
from models.imitation.visual_targets import sha256

BINS = {
    axis: {
        "magnitude_edges": [2.0, 5.0],
        "representatives": [-9.0, -4.0, -1.0, 0.0, 1.0, 4.0, 9.0],
    }
    for axis in ("dx", "dy")
}


def manifest(root):
    checkpoint = root / "model.pt"
    checkpoint.write_bytes(b"unchanged model")
    sidecar = checkpoint.with_suffix(".json")
    sidecar.write_text("{}")
    candidate = {
        "mode": "fractional_carry",
        "live_replay_eligible": True,
        "representatives": {a: [-9.0, -4.0, -1.25, 0.0, 1.25, 4.0, 9.0] for a in BINS},
    }
    obj = {
        "schema": SCHEMA,
        "reference_checkpoint_sha256": sha256(checkpoint),
        "reference_sidecar_sha256": sha256(sidecar),
        "reference_mouse_bins": BINS,
        "fit_scope": "original_checkpoint_TRAIN_only",
        "training_approved": False,
        "candidates": {"carry": candidate},
    }
    path = root / "decoder.json"
    path.write_text(json.dumps(obj))
    source = {
        "metadata": {
            "oracle": {
                "checkpoint_sha256": sha256(checkpoint),
                "sidecar_sha256": sha256(sidecar),
                "mouse_bins": BINS,
            }
        }
    }
    return path, source, checkpoint


class DecoderTests(unittest.TestCase):
    def test_numpy_encoding_matches_production_boundary_and_zero_semantics(self):
        values = np.asarray(
            [[x, y] for x in (-10, -5, -2, -1, 0, 1, 2, 5, 10) for y in (-5, 0, 5)],
            dtype=float,
        )
        original = MouseBins(BINS).encode(torch.tensor(values, dtype=torch.float32))
        np.testing.assert_array_equal(
            encode(values, BINS), np.column_stack([v.numpy() for v in original])
        )

    def test_current_table_sequence_exactly_matches_production(self):
        values = np.asarray([[i, -i] for i in range(-12, 13)], dtype=float)
        classes = encode(values, BINS)
        decoded, _ = ExperimentalMouseDecoder(
            BINS, {a: BINS[a]["representatives"] for a in BINS}
        ).sequence(classes)
        baseline = MouseBins(BINS)
        expected = [
            [baseline.decode(a, int(row[a])) for a in (0, 1)] for row in classes
        ]
        np.testing.assert_array_equal(decoded, expected)

    def test_carry_is_class_only_bounded_and_has_no_release_tail(self):
        reps = {a: [-9.0, -4.0, -1.25, 0.0, 1.25, 4.0, 9.0] for a in BINS}
        decoder = ExperimentalMouseDecoder(BINS, reps, mode="fractional_carry")
        counts, _ = decoder.sequence(np.asarray([[4, 3]] * 8 + [[3, 3]] * 4))
        self.assertEqual(counts[:8, 0].sum(), 10)
        self.assertTrue((counts[8:] == 0).all())
        self.assertEqual(decoder.residual, [0.0, 0.0])
        self.assertEqual(decoder.step([2, 3]), [-1, 0])
        self.assertEqual(decoder.step([4, 3]), [1, 0])
        decoder.reset()
        self.assertEqual(decoder.step([4, 3]), [1, 0])

    def test_fractional_carry_with_integer_baseline_changes_nothing(self):
        classes = encode(np.asarray([[i, 0] for i in range(-10, 11)]), BINS)
        a, _ = ExperimentalMouseDecoder(
            BINS, {x: BINS[x]["representatives"] for x in BINS}
        ).sequence(classes)
        b, _ = ExperimentalMouseDecoder(
            BINS, {x: BINS[x]["representatives"] for x in BINS}, mode="fractional_carry"
        ).sequence(classes)
        np.testing.assert_array_equal(a, b)

    def test_invalid_config_classes_and_nonfinite_input_rejected(self):
        reps = {a: BINS[a]["representatives"][:] for a in BINS}
        reps["dx"][3] = 1
        with self.assertRaises(ValueError):
            ExperimentalMouseDecoder(BINS, reps)
        with self.assertRaises(ValueError):
            encode([[float("nan"), 0]], BINS)
        decoder = ExperimentalMouseDecoder(
            BINS, {a: BINS[a]["representatives"] for a in BINS}
        )
        with self.assertRaises(ValueError):
            decoder.step([-1, 3])
        with self.assertRaises(ValueError):
            decoder.step([True, 3])
        with self.assertRaises(ValueError):
            decoder.sequence(np.asarray([[1.5, 3]]))

    def test_empty_sequence_preserves_shape_and_reset(self):
        decoder = ExperimentalMouseDecoder(
            BINS, {a: BINS[a]["representatives"] for a in BINS}
        )
        self.assertEqual(decoder.sequence(np.empty((0, 2), dtype=int))[0].shape, (0, 2))

    def test_manifest_reference_and_candidate_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, source, _ = manifest(Path(tmp))
            decoder, identity = load_candidate(path, "carry", source)
            self.assertEqual(identity["manifest_sha256"], sha256(path))
            self.assertEqual(decoder.mode, "fractional_carry")
            source["metadata"]["oracle"]["checkpoint_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "reference"):
                load_candidate(path, "carry", source)

    def test_policy_wrapper_preserves_binary_actions_goals_and_resets(self):
        class Policy:
            mouse_bins = MouseBins(BINS)

            def predict_with_diagnostics(self, frame=None):
                return {"move_w": 1, "mouse_dx": 1, "mouse_dy": 0}, {
                    "mouse_bin_probabilities": {
                        "dx": [0, 0, 0, 0, 1, 0, 0],
                        "dy": [0, 0, 0, 1, 0, 0, 0],
                    }
                }

            def reset(self):
                self.cleared = True

            def reset_memory(self):
                self.memory_cleared = True

            def set_goal(self, goal):
                self.goal = goal

        with tempfile.TemporaryDirectory() as tmp:
            path, _, checkpoint = manifest(Path(tmp))
            base = Policy()
            wrapped = ExperimentalPolicyDecoder(base, checkpoint, path, "carry")
            outputs = [wrapped.predict_with_diagnostics()[0] for _ in range(4)]
            self.assertTrue(
                all(a["move_w"] == 1 and a["mouse_dy"] == 0 for a in outputs)
            )
            self.assertEqual(sum(a["mouse_dx"] for a in outputs), 5)

            class Controller:
                def apply_action(self, action):
                    self.action = action

            controller = Controller()
            applied = wrapped.apply(controller)
            self.assertEqual(controller.action, applied)
            self.assertGreater(applied["mouse_dx"], 0)
            wrapped.set_goal("persistent")
            wrapped.reset_memory()
            self.assertEqual(base.goal, "persistent")
            self.assertEqual(wrapped.decoder.residual, [0.0, 0.0])
            wrapped.reset()
            self.assertTrue(base.cleared)

    def test_subset_cumulative_metric_counts_only_selected_rows(self):
        result = axis_metrics(
            np.zeros(3), np.asarray([10, -8, 2]), np.asarray([False, True, True])
        )
        self.assertEqual(result["signed_sum_error"], -6)
        self.assertEqual(result["maximum_absolute_cumulative_error"], 8)

    def test_live_candidate_cannot_exceed_bound_or_be_offline_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, source, _ = manifest(Path(tmp))
            obj = json.loads(path.read_text())
            obj["candidates"]["carry"]["live_replay_eligible"] = False
            path.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "offline-only"):
                load_candidate(path, "carry", source)
            obj["candidates"]["carry"]["live_replay_eligible"] = True
            obj["candidates"]["carry"]["representatives"]["dx"][-1] = 1000
            path.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError, "25percent"):
                load_candidate(path, "carry", source)

    def test_policy_wrapper_rejects_probability_class_count_mismatch(self):
        class Policy:
            mouse_bins = MouseBins(BINS)

        with tempfile.TemporaryDirectory() as tmp:
            path, _, checkpoint = manifest(Path(tmp))
            wrapped = ExperimentalPolicyDecoder(Policy(), checkpoint, path, "carry")
            with self.assertRaisesRegex(ValueError, "probability"):
                wrapped.decode(
                    (
                        {},
                        {
                            "mouse_bin_probabilities": {
                                "dx": [0.0, 1.0],
                                "dy": [0.0, 1.0],
                            }
                        },
                    )
                )

    def test_lost_within_bin_information_cannot_be_recovered_by_class_only_carry(self):
        # Distinct expert counts map to identical class streams; a class-only
        # decoder must emit the same commands for both, even with carry enabled.
        a = np.array([[6.0, 0.0]] * 5)
        b = np.array([[8.0, 0.0]] * 5)
        np.testing.assert_array_equal(encode(a, BINS), encode(b, BINS))
        decoder = ExperimentalMouseDecoder(
            BINS,
            {axis: BINS[axis]["representatives"] for axis in BINS},
            mode="fractional_carry",
        )
        first, _ = decoder.sequence(encode(a, BINS))
        second, _ = decoder.sequence(encode(b, BINS))
        np.testing.assert_array_equal(first, second)
        self.assertNotEqual(float(a[:, 0].sum()), float(b[:, 0].sum()))

    def test_half_count_carry_cannot_erase_a_nonzero_class(self):
        reps = {axis: [-9.0, -3.5, -1.0, 0.0, 1.0, 3.5, 9.0] for axis in BINS}
        decoder = ExperimentalMouseDecoder(BINS, reps, mode="fractional_carry")
        self.assertEqual(decoder.step([5, 3]), [4, 0])
        self.assertEqual(decoder.residual[0], -0.5)
        self.assertEqual(decoder.step([4, 3]), [1, 0])
        self.assertEqual(decoder.step([3, 3]), [0, 0])
        self.assertEqual(decoder.residual, [0.0, 0.0])

    def test_degenerate_zero_only_reference_remains_analyzable(self):
        from scripts.analysis.analyze_mouse_quantization import reconstruction

        bins = {
            axis: {"magnitude_edges": [], "representatives": [0.0, 0.0, 0.0]}
            for axis in ("dx", "dy")
        }
        candidates = {
            "current": {
                "mode": "stateless",
                "representatives": {axis: [0.0, 0.0, 0.0] for axis in bins},
            }
        }
        metrics, _, _ = reconstruction(
            np.array([[0.0, 0.0], [1.0, 0.0]]), bins, candidates
        )
        self.assertEqual(
            metrics["current"]["axes"]["dx"]["overall"]["introduced_zero_count"], 1
        )
