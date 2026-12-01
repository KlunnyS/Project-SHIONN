from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from models.imitation.checkpoint import save_checkpoint
from models.imitation.inference import PolicyInference
from models.imitation.preprocess import PREPROCESSING_CONFIG
from models.imitation.puzzle_progress import (
    PUZZLE_PHASES,
    PUZZLE_PROGRESS_ARCHITECTURE,
    PuzzleProgressPolicy,
    reviewed_phase_boundaries,
)


class PuzzleProgressPolicyTests(unittest.TestCase):
    def test_reviewed_boundaries_allow_action_only_episodes_and_validate_pairs(self):
        from types import SimpleNamespace
        manifests = [SimpleNamespace(name='labeled', frame_count=5), SimpleNamespace(name='unlabeled', frame_count=5)]
        self.assertEqual(reviewed_phase_boundaries(manifests, {'labeled': [1, 3], 'unlabeled': None}), [(1, 3), None])
        with self.assertRaisesRegex(ValueError, 'invalid reviewed'):
            reviewed_phase_boundaries(manifests, {'labeled': [3, 1], 'unlabeled': None})

    def test_checkpoint_uses_only_frames_and_recurrent_memory(self):
        bins = {
            axis: {"magnitude_edges": [], "representatives": [-3, 0, 3]}
            for axis in ("dx", "dy")
        }
        with TemporaryDirectory() as directory:
            path = Path(directory) / "puzzle.pt"
            model = PuzzleProgressPolicy(3, 3, hidden_size=7)
            save_checkpoint(
                path,
                model=model,
                optimizer=torch.optim.AdamW(model.parameters()),
                epoch=0,
                global_step=0,
                best_val_loss=1.0,
                config={
                    "architecture": PUZZLE_PROGRESS_ARCHITECTURE,
                    "preprocessing": PREPROCESSING_CONFIG,
                    "target_processing": {"mouse_bins": bins},
                    "memory": {"type": "gru", "hidden_size": 7, "feature_gate": False},
                },
            )
            policy = PolicyInference(path, "cpu")
            frame = np.zeros((180, 320, 3), np.uint8)
            action, first = policy.predict_with_diagnostics(frame)
            hidden = policy.hidden.clone()
            _, second = policy.predict_with_diagnostics(frame)
            phases = first["puzzle_phase_probabilities"]
            self.assertEqual(tuple(phases), PUZZLE_PHASES)
            self.assertAlmostEqual(sum(phases.values()), 1.0, places=6)
            self.assertFalse(torch.equal(hidden, policy.hidden))
            self.assertNotEqual(phases, second["puzzle_phase_probabilities"])
            self.assertIn("use", action)
            policy.reset()
            self.assertIsNone(policy.hidden)
            self.assertEqual(policy.predict_with_diagnostics(frame), (action, first))

    def test_trainer_outputs_loadable_checkpoint_from_reviewed_labels(self):
        import json
        import subprocess
        import sys

        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            cache.mkdir()
            labels = {}
            episodes = []
            for index in range(2):
                name = f"episode_{index}"
                np.save(cache / f"{name}.npy", np.zeros((3, 180, 320, 3), np.uint8))
                actions = np.zeros((3, 10), np.float32)
                actions[:, 0] = 1
                actions[:, 8] = [-3, 0, 3]
                np.save(cache / f"{name}.actions.npy", actions)
                (cache / f"{name}.json").write_text(json.dumps({
                    "episode": name, "frame_count": 3, "map": "synthetic",
                    "cached_actions": f"{name}.actions.npy",
                }))
                labels[name] = [1, 2] if index == 0 else None
                episodes.append({
                    "id": name, "map": "synthetic", "cache_group": "base",
                    "role": ("train", "validation")[index],
                    "session_id": f"session_{index}", "recorded_at": "2026-11-21",
                })
            split = root / "split.json"
            split.write_text(json.dumps({
                "version": 2, "split_id": "test", "map_roles": {}, "episodes": episodes,
            }))
            labels_path = root / "labels.json"
            labels_path.write_text(json.dumps(labels))
            output = root / "checkpoint"
            result = subprocess.run([
                sys.executable, "-m", "models.imitation.train_bc",
                "--cache-dir", str(cache), "--split-manifest", str(split),
                "--checkpoint-dir", str(output), "--temporal-memory", "gru",
                "--puzzle-phase-labels", str(labels_path), "--sampling", "uniform",
                "--gru-hidden-size", "7", "--sequence-length", "2", "--burn-in", "1",
                "--mouse-bins", "3", "--batch-size", "1", "--validation-batch-size", "1",
                "--epochs", "1", "--device", "cpu",
            ], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            policy = PolicyInference(output / "last.pt", "cpu")
            self.assertEqual(policy.config["puzzle_phase_labels"], labels)
            self.assertIsInstance(policy.policy, PuzzleProgressPolicy)
            self.assertEqual(policy.config["training"]["training_episodes"], ["episode_0"])
            self.assertEqual(policy.config["training"]["validation_episodes"], ["episode_1"])
            labels_path.write_text(json.dumps({name: None for name in labels}))
            rejected = subprocess.run([
                sys.executable, "-m", "models.imitation.train_bc",
                "--cache-dir", str(cache), "--split-manifest", str(split),
                "--checkpoint-dir", str(root / "all_null"), "--temporal-memory", "gru",
                "--puzzle-phase-labels", str(labels_path), "--sampling", "uniform",
                "--gru-hidden-size", "7", "--sequence-length", "2", "--burn-in", "1",
                "--mouse-bins", "3", "--batch-size", "1", "--validation-batch-size", "1",
                "--epochs", "1", "--device", "cpu",
            ], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("At least one training episode needs reviewed phase boundaries", rejected.stderr)
            from models.imitation.frozen_split import load_frozen_split

            episodes[1]["session_id"] = episodes[0]["session_id"]
            split.write_text(json.dumps({
                "version": 2, "split_id": "test", "map_roles": {}, "episodes": episodes,
            }))
            with self.assertRaisesRegex(ValueError, "crosses roles"):
                load_frozen_split(split)
