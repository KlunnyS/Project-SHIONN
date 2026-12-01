"""Convert approved teacher attempt logs into derived, frame-aligned episodes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

from models.imitation.dataset import ACTION_COLUMNS, BINARY_ACTION_COLUMNS


ACTION_KEYS = frozenset(ACTION_COLUMNS)
PROPOSAL_STATUS = "approved_for_development_only"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected JSON objects")
    return rows


def _verified_action(row: dict, expected_tick: int) -> dict[str, float]:
    if row.get("type") != "tick" or row.get("tick") != expected_tick:
        raise ValueError(f"expected action-bearing tick {expected_tick}")
    if row.get("action_applied") is not True:
        raise ValueError(f"tick {expected_tick}: action was not confirmed applied")
    timing = row.get("frame_timing") or {}
    age = timing.get("age_at_action_seconds")
    if timing.get("reused") is True or not isinstance(age, (int, float)) or not 0 <= age <= 0.10:
        raise ValueError(f"tick {expected_tick}: frame/action timing is not verified")
    action = row.get("action")
    if not isinstance(action, dict) or not action.keys() <= ACTION_KEYS:
        raise ValueError(f"tick {expected_tick}: unsupported action fields")
    normalized = {name: 0.0 for name in ACTION_COLUMNS}
    for name, value in action.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"tick {expected_tick}: invalid action value for {name}")
        if name in BINARY_ACTION_COLUMNS and value not in (0, 1):
            raise ValueError(f"tick {expected_tick}: binary action {name} is not 0/1")
        normalized[name] = float(value)
    return normalized


def _validate_source(
    entry: dict, index_hash: str, indexed: dict[str, dict],
) -> tuple[Path, Path, list[dict], list[dict]]:
    source = Path(entry["source"])
    video = Path(entry["video"])
    log = Path(entry["attempt_log"])
    if not source.is_dir() or not video.is_file() or not log.is_file():
        raise ValueError(f"{entry['id']}: source folder, video, or attempt log is missing")
    if video.parent.resolve() != source.resolve() or log.parent.resolve() != source.resolve():
        raise ValueError(f"{entry['id']}: source paths escape the indexed attempt folder")
    if sha256(video) != entry["video_sha256"]:
        raise ValueError(f"{entry['id']}: source video hash changed")
    if sha256(log) != entry["attempt_log_sha256"]:
        raise ValueError(f"{entry['id']}: source log hash changed")
    if len(index_hash) != 64:
        raise ValueError("invalid teacher-index hash")
    index_entry = indexed.get(entry["id"])
    if not index_entry or index_entry.get("status") != "review_ready":
        raise ValueError(f"{entry['id']}: source is not in the approved review-ready index")
    checks = {
        "source": str(source.resolve()),
        "session": entry["session_id"],
        "outcome": entry["outcome"],
        "video_sha256": entry["video_sha256"],
        "log_sha256": entry["attempt_log_sha256"],
        "configuration_sha256": entry.get("configuration_sha256"),
        "video_frame_count": entry["video_frame_count"],
    }
    for key, expected in checks.items():
        actual = index_entry.get(key)
        if key == "source" and actual is not None:
            actual = str(Path(actual).resolve())
        if actual != expected:
            raise ValueError(f"{entry['id']}: proposal differs from index field {key}")
    if entry.get("review_status") != "review_ready" or entry.get("proposed_role") not in ("train", "validation"):
        raise ValueError(f"{entry['id']}: missing review or proposed split status")

    rows = _read_jsonl(log)
    metadata = [row for row in rows if row.get("type") == "metadata"]
    ticks = [row for row in rows if row.get("type") == "tick"]
    summaries = [row for row in rows if row.get("type") == "summary"]
    warmups = [row for row in rows if row.get("type") == "approach_warmup"]
    if len(metadata) != 1 or len(summaries) != 1 or len(warmups) != 1:
        raise ValueError(f"{entry['id']}: expected one metadata, warmup, and summary record")
    if metadata[0].get("map") != entry["map"] or metadata[0].get("policy_kind") != "cube_approach":
        raise ValueError(f"{entry['id']}: map or controller identity mismatch")
    if warmups[0].get("video_preroll_frames") != 1:
        raise ValueError(f"{entry['id']}: expected exactly one preroll frame")
    if summaries[0].get("ticks") != len(ticks) or len(ticks) + 1 != entry["video_frame_count"]:
        raise ValueError(f"{entry['id']}: video frame count does not equal warmup plus action ticks")
    if entry["action_tick_count"] != len(ticks):
        raise ValueError(f"{entry['id']}: proposed action count differs from source log")
    if not ticks:
        raise ValueError(f"{entry['id']}: no action-bearing ticks")
    if metadata[0].get("dry_run") is not False:
        raise ValueError(f"{entry['id']}: source was not a live controller run")
    return source, video, rows, ticks


def _write_episode(
    entry: dict, output_root: Path, index_hash: str, indexed: dict[str, dict],
) -> Path:
    source, video, rows, ticks = _validate_source(entry, index_hash, indexed)
    destination = output_root / entry["id"]
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite derived episode {destination}")
    actions = [{name: 0.0 for name in ACTION_COLUMNS}]
    actions.extend(_verified_action(row, index) for index, row in enumerate(ticks, 1))

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix=f".{entry['id']}.", dir=output_root))
    try:
        shutil.copyfile(video, temporary_root / "video.mp4")
        with (temporary_root / "actions.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=("frame_idx", *ACTION_COLUMNS))
            writer.writeheader()
            for frame_index, action in enumerate(actions):
                writer.writerow({"frame_idx": frame_index, **action})
        metadata = {
            "map": entry["map"],
            "outcome": entry["outcome"],
            "capture_valid": True,
            "capture_validity_scope": "review_ready indexed teacher recording; development use pending cache approval",
            "source": "teacher_demonstration",
            "action_owner": "hybrid_teacher",
            "dataset_role": "development_pending_review",
            "training_approved": False,
            "collection_session_id": entry["session_id"],
            "proposed_split_role": entry["proposed_role"],
            "configuration_fingerprint": entry.get("configuration_sha256"),
            "capture_config": {"fps": 24, "camera_sampling": "teacher_tick_with_one_warmup_frame"},
            "teacher_source_id": entry["id"],
            "teacher_attempt_log": str(entry["attempt_log"]),
            "teacher_attempt_log_sha256": entry["attempt_log_sha256"],
            "teacher_source_video_sha256": entry["video_sha256"],
            "teacher_index_path": "docs/local/learned-puzzle-development/teacher-index-provenance-groups-nov24.jsonl",
            "teacher_index_sha256": index_hash,
            "frame_action_alignment": {
                "frame_0": "single neutral preroll before the first action",
                "frames_1_to_n": "frame index n corresponds to applied attempt tick n",
                "source_tick_count": len(ticks),
            },
        }
        if entry.get("configuration_sha256"):
            metadata["configuration_sha256"] = entry["configuration_sha256"]
        (temporary_root / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
        )
        if sha256(temporary_root / "video.mp4") != entry["video_sha256"]:
            raise RuntimeError(f"{entry['id']}: copied video hash changed")
        temporary_root.rename(destination)
        return destination
    finally:
        if temporary_root.exists():
            shutil.rmtree(temporary_root)


def convert_proposal(proposal_path: Path, output_root: Path) -> list[Path]:
    proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
    approval = proposal.get("user_approval") or {}
    if (
        proposal.get("status") != PROPOSAL_STATUS
        or approval.get("approved") is not True
        or "nov24_teacher_index_review_ready" not in approval.get("cohorts", [])
    ):
        raise PermissionError("proposal does not contain user approval for teacher development data")
    teacher = proposal["proposed_split"]["teacher_cohort"]
    index_path = Path(teacher["source_index"])
    index_hash = sha256(index_path)
    if index_hash != teacher["source_index_sha256"]:
        raise ValueError("teacher index changed since approval proposal was prepared")
    index_rows = _read_jsonl(index_path)
    indexed = {
        Path(row["source"]).name: row
        for row in index_rows
        if row.get("status") == "review_ready" and row.get("source")
    }
    if len(indexed) != 20:
        raise ValueError("teacher index no longer contains the approved 20 unique review-ready sources")
    entries = teacher["episodes"]
    if len(entries) != 20 or len({entry["id"] for entry in entries}) != 20:
        raise ValueError("approved proposal must identify the 20 unique teacher recordings")
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite derived episodes at {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.", dir=output_root.parent))
    try:
        for entry in entries:
            _write_episode(entry, staging_root, index_hash, indexed)
        staging_root.rename(output_root)
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)
    return [output_root / entry["id"] for entry in entries]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    for episode in convert_proposal(args.proposal, args.output_root):
        print(f"converted {episode.name}: {episode}")


if __name__ == "__main__":
    main()
