import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import scripts.preparation.prepare_neural_decoder_comparison as preparation


class NeuralDecoderPreparationTests(unittest.TestCase):
    def test_prepares_bounded_counterbalanced_commands_without_execution(self):
        source = {
            "directory": "/source/episode",
            "manifest_sha256": "source-hash",
            "metadata": {
                "map": "dataset_test1",
                "oracle": {
                    "checkpoint": "/model/best.pt",
                    "checkpoint_sha256": "checkpoint-hash",
                    "port": 8020,
                    "capture": {"width": 1920, "height": 1080, "output": "DP-1"},
                },
            },
            "actions": [{}] * 320,
        }
        candidate = {
            "manifest": "/manifest.json",
            "manifest_sha256": "decoder-hash",
            "candidate_id": "balanced_magnitude_median",
            "mode": "stateless",
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan.json"
            with (
                patch.object(preparation, "load_source", return_value=source),
                patch.object(
                    preparation, "load_candidate", return_value=(object(), candidate)
                ),
                patch.object(
                    preparation, "environment_versions", return_value={"python": "test"}
                ),
                patch.object(
                    preparation,
                    "event_script_fingerprints",
                    return_value={"script": "hash"},
                ),
                patch.object(preparation, "sha256", return_value="code-hash"),
                patch(
                    "sys.argv",
                    [
                        "prepare",
                        "--episode",
                        "/source",
                        "--decoder-manifest",
                        "/manifest.json",
                        "--decoder-id",
                        candidate["candidate_id"],
                        "--output",
                        str(out),
                    ],
                ),
            ):
                self.assertEqual(preparation.main(), 0)
            result = json.loads(out.read_text())
            self.assertEqual(
                result["status"], "not_armed_pending_oracle_decoder_review"
            )
            self.assertEqual(len(result["commands"]), 4)
            self.assertEqual(
                [item["condition"] for item in result["commands"]],
                ["baseline", "candidate", "candidate", "baseline"],
            )
            for item in result["commands"]:
                command = item["command"]
                self.assertIn("--no-launch", command)
                self.assertIn("--input-ownership-guard", command)
                self.assertIn("--verify-start-source", command)
                self.assertIn("--max-seconds", command)
                self.assertEqual(command[command.index("--max-seconds") + 1], "60")
                self.assertNotIn("--execute", command)
            self.assertFalse(result["network_weights_changed"])


if __name__ == "__main__":
    unittest.main()
