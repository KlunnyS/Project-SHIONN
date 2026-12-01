import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.preparation.convert_teacher_puzzle_episodes import convert_proposal


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ConvertTeacherEpisodesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index_path = self.root / "teacher-index.jsonl"
        self.proposal_path = self.root / "proposal.json"
        self.output_root = self.root / "derived" / "teacher"
        self.entries = []
        index_rows = []
        for number in range(20):
            episode_id = f"teacher_{number:02d}"
            source = self.root / episode_id
            source.mkdir()
            video = source / "attempt.mp4"
            video.write_bytes(f"video-{number}".encode())
            log = source / "attempt.jsonl"
            rows = [
                {"type": "metadata", "map": "shionn_cube_button_v1",
                 "policy_kind": "cube_approach", "dry_run": False},
                {"type": "approach_warmup", "video_preroll_frames": 1},
                {"type": "tick", "tick": 1, "action_applied": True,
                 "frame_timing": {"age_at_action_seconds": 0.02, "reused": False},
                 "action": {"move_w": 1}},
                {"type": "tick", "tick": 2, "action_applied": True,
                 "frame_timing": {"age_at_action_seconds": 0.03, "reused": False},
                 "action": {"use": 1, "mouse_dx": 3}},
                {"type": "summary", "ticks": 2},
            ]
            log.write_text("".join(json.dumps(row) + "\n" for row in rows))
            entry = {
                "id": episode_id, "source": str(source), "map": "shionn_cube_button_v1",
                "session_id": f"session_{number}",
                "proposed_role": "validation" if number == 0 else "train",
                "outcome": "placement_only", "review_status": "review_ready",
                "configuration_sha256": None, "video": str(video),
                "video_sha256": digest(video), "attempt_log": str(log),
                "attempt_log_sha256": digest(log), "video_frame_count": 3,
                "action_tick_count": 2,
            }
            self.entries.append(entry)
            index_rows.append({
                "source": str(source), "session": entry["session_id"],
                "status": "review_ready", "outcome": "placement_only",
                "video": video.name, "video_sha256": entry["video_sha256"],
                "log_sha256": entry["attempt_log_sha256"],
                "configuration_sha256": None, "video_frame_count": 3,
            })
        self.index_path.write_text("".join(json.dumps(row) + "\n" for row in index_rows))
        self.proposal = {
            "status": "approved_for_development_only",
            "user_approval": {
                "approved": True,
                "cohorts": ["nov24_teacher_index_review_ready"],
            },
            "proposed_split": {"teacher_cohort": {
                "source_index": str(self.index_path),
                "source_index_sha256": digest(self.index_path),
                "episodes": self.entries,
            }},
        }
        self.write_proposal()

    def write_proposal(self):
        self.proposal_path.write_text(json.dumps(self.proposal, indent=2))

    def test_converts_only_hash_pinned_episodes_and_preserves_preroll_alignment(self):
        results = convert_proposal(self.proposal_path, self.output_root)
        self.assertEqual(len(results), 20)
        self.assertEqual(len(list(self.output_root.iterdir())), 20)
        episode = results[0]
        with (episode / "actions.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["frame_idx"] for row in rows], ["0", "1", "2"])
        self.assertEqual(rows[0]["move_w"], "0.0")
        self.assertEqual(rows[1]["move_w"], "1.0")
        self.assertEqual(rows[2]["use"], "1.0")
        self.assertEqual(rows[2]["mouse_dx"], "3.0")
        metadata = json.loads((episode / "metadata.json").read_text())
        self.assertFalse(metadata["training_approved"])
        self.assertEqual(metadata["proposed_split_role"], "validation")
        self.assertEqual(metadata["frame_action_alignment"]["source_tick_count"], 2)
        self.assertEqual(digest(episode / "video.mp4"), self.entries[0]["video_sha256"])

    def test_refuses_conversion_without_explicit_user_approval(self):
        self.proposal["status"] = "pending_user_approval"
        self.write_proposal()
        with self.assertRaises(PermissionError):
            convert_proposal(self.proposal_path, self.output_root)
        self.assertFalse(self.output_root.exists())

    def test_changed_video_hash_aborts_without_publishing_partial_output(self):
        Path(self.entries[8]["video"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "source video hash changed"):
            convert_proposal(self.proposal_path, self.output_root)
        self.assertFalse(self.output_root.exists())
        self.assertEqual(list(self.output_root.parent.glob(".teacher.*")), [])

    def test_unverified_tick_alignment_aborts_without_publishing(self):
        log = Path(self.entries[5]["attempt_log"])
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        rows[3]["frame_timing"]["reused"] = True
        log.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.entries[5]["attempt_log_sha256"] = digest(log)
        index_rows = [json.loads(line) for line in self.index_path.read_text().splitlines()]
        for row in index_rows:
            if Path(row["source"]).name == self.entries[5]["id"]:
                row["log_sha256"] = self.entries[5]["attempt_log_sha256"]
        self.index_path.write_text("".join(json.dumps(row) + "\n" for row in index_rows))
        self.proposal["proposed_split"]["teacher_cohort"]["source_index_sha256"] = digest(self.index_path)
        self.write_proposal()
        with self.assertRaisesRegex(ValueError, "frame/action timing is not verified"):
            convert_proposal(self.proposal_path, self.output_root)
        self.assertFalse(self.output_root.exists())


if __name__ == "__main__":
    unittest.main()
