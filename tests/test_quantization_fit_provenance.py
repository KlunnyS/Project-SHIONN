import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.analysis.analyze_mouse_quantization import cohort, fit_tables
from models.imitation.visual_targets import sha256
from tests.test_experimental_mouse_decoder import BINS


class FitProvenanceTests(unittest.TestCase):
    def setup_cohort(self, root):
        cache = root / "cache"
        cache.mkdir()
        split = root / "split.json"
        split.write_text(
            json.dumps(
                {
                    "map_roles": {
                        "dataset_test1": "train",
                        "dataset_test11": "validation",
                    },
                    "episodes": [
                        {"id": "train_ep", "map": "dataset_test1", "role": "train"},
                        {"id": "val_ep", "map": "dataset_test11", "role": "validation"},
                    ],
                }
            )
        )
        for name, map_name, mouse in (
            ("train_ep", "dataset_test1", 3),
            ("val_ep", "dataset_test11", 99),
        ):
            values = np.zeros((3, 10), dtype=np.float32)
            values[1:, 0] = 1
            values[1:, 8] = mouse
            np.save(cache / (name + ".actions.npy"), values)
            (cache / (name + ".npy")).touch()  # Images are deliberately not loaded.
            (cache / (name + ".json")).write_text(
                json.dumps(
                    {
                        "episode": name,
                        "map": map_name,
                        "frame_count": 3,
                        "cached_actions": name + ".actions.npy",
                    }
                )
            )
        sidecar = {
            "config": {
                "training": {
                    "training_episodes": ["train_ep"],
                    "validation_episodes": ["val_ep"],
                    "split_manifest": str(split),
                    "split_sha256": sha256(split),
                }
            }
        }
        return cache, sidecar

    def test_fit_reads_only_frozen_train_actions_and_preserves_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, sidecar = self.setup_cohort(Path(tmp))
            before = sha256(cache / "train_ep.actions.npy")
            train, provenance = cohort(sidecar, [cache])
            self.assertEqual(provenance["leading_idle_trimmed"], 1)
            self.assertEqual([n for n, _, _ in train], ["train_ep"])
            candidates, counts = fit_tables(train, BINS)
            self.assertEqual(candidates["train_mean"]["representatives"]["dx"][5], 3.0)
            self.assertFalse(candidates["train_mean"]["live_replay_eligible"])
            self.assertEqual(sha256(cache / "train_ep.actions.npy"), before)
            self.assertEqual(sum(counts["dx"]), 2)

    def test_split_hash_and_holdout_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache, sidecar = self.setup_cohort(Path(tmp))
            sidecar["config"]["training"]["training_episodes"] = ["val_ep"]
            sidecar["config"]["training"]["validation_episodes"] = []
            with self.assertRaisesRegex(ValueError, "Partition"):
                cohort(sidecar, [cache])
            sidecar["config"]["training"]["split_sha256"] = "wrong"
            with self.assertRaisesRegex(ValueError, "split changed"):
                cohort(sidecar, [cache])
