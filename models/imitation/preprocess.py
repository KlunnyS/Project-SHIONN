"""Offline video-to-array preprocessing for SHIONN recordings.

The resulting .npy arrays contain uint8 RGB frames shaped (N, 180, 320, 3).
They are memory-mappable, so training never decodes video or resizes frames.
"""

from __future__ import annotations

# Python standard library: CLI, source labels, metadata, and atomic file writes.
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

# Installed dependencies: OpenCV decodes/resizes frames; NumPy stores arrays.
import cv2
import numpy as np

TARGET_WIDTH = 320
TARGET_HEIGHT = 180
PREPROCESSING_CONFIG = {
    "source_color_order": "BGR",
    "cached_color_order": "RGB",
    "resize": {"width": TARGET_WIDTH, "height": TARGET_HEIGHT, "interpolation": "INTER_AREA"},
    "normalization": "uint8_rgb_divide_255",
    "frame_stack": 4,
}
ACTION_COLUMNS = (
    "move_w", "move_a", "move_s", "move_d", "jump", "use",
    "fire_left", "fire_right", "mouse_dx", "mouse_dy",
)
SOURCE_PROVENANCE_FIELDS = (
    "source", "action_owner", "dataset_role", "training_approved",
    "session_id", "collection_session_id", "recording_mode", "turn_direction",
    "proposed_split_role",
    "map_sha256", "configuration_fingerprint", "start_id",
    "start_config_sha256", "capture_config", "capture_validity_scope",
    "teacher_source_id", "teacher_attempt_log", "teacher_attempt_log_sha256",
    "teacher_source_video_sha256", "teacher_index_path", "teacher_index_sha256",
    "frame_action_alignment",
)


def discover_episodes(recordings_dir: Path) -> list[Path]:
    """Return recording directories, including outcome-grouped episodes."""
    if not recordings_dir.exists():
        return []
    episodes = []
    for actions_path in recordings_dir.rglob("actions.csv"):
        episode_dir = actions_path.parent
        if ".in_progress" in actions_path.relative_to(recordings_dir).parts:
            continue
        if not (episode_dir / "video.mp4").is_file():
            continue
        metadata_path = episode_dir / "metadata.json"
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("capture_valid") is False:
                continue
        episodes.append(episode_dir)
    return sorted(episodes)


def read_actions(actions_path: Path) -> list[dict[str, str]]:
    with actions_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{actions_path} has no action rows")
    missing = set(ACTION_COLUMNS).difference(rows[0])
    if missing:
        raise ValueError(f"{actions_path} is missing columns: {', '.join(sorted(missing))}")
    frame_indices = [int(row["frame_idx"]) for row in rows]
    if frame_indices != list(range(len(rows))):
        raise ValueError(
            f"{actions_path} frame_idx must be contiguous and start at zero; "
            "re-record or normalize it before caching."
        )
    return rows


def action_array(rows: list[dict[str, str]]) -> np.ndarray:
    """Make action labels portable with the frame cache, while retaining the CSV source."""
    return np.asarray([[float(row[column]) for column in ACTION_COLUMNS] for row in rows], dtype=np.float32)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preprocess_bgr_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply exactly the cache color conversion and resize to one captured frame."""
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(f"Expected a BGR HxWx3 frame, received {frame_bgr.shape}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(frame_rgb, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)


def cache_episode(episode_dir: Path, cache_dir: Path, overwrite: bool = False) -> Path:
    """Decode one episode once, resize it, and atomically publish its cache."""
    episode_dir = episode_dir.resolve()
    actions_path = episode_dir / "actions.csv"
    video_path = episode_dir / "video.mp4"
    actions_hash_before_read = sha256_file(actions_path)
    rows = read_actions(actions_path)
    actions_hash = sha256_file(actions_path)
    if actions_hash != actions_hash_before_read:
        raise RuntimeError(f"{episode_dir.name}: actions.csv changed while it was being read")
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = cache_dir / f"{episode_dir.name}.npy"
    cached_actions_path = cache_dir / f"{episode_dir.name}.actions.npy"
    metadata_path = cache_dir / f"{episode_dir.name}.json"
    source_metadata_path = episode_dir / "metadata.json"
    map_name = None
    source_provenance: dict[str, Any] = {
        "source_video_sha256": sha256_file(video_path),
        "source_actions_sha256": actions_hash,
    }
    if source_metadata_path.is_file():
        source_metadata_bytes = source_metadata_path.read_bytes()
        source_metadata = json.loads(source_metadata_bytes)
        if isinstance(source_metadata.get("map"), str) and source_metadata["map"].strip():
            map_name = source_metadata["map"]
        source_provenance.update({
            field: source_metadata[field]
            for field in SOURCE_PROVENANCE_FIELDS
            if field in source_metadata
        })
        source_provenance["source_metadata_sha256"] = hashlib.sha256(
            source_metadata_bytes
        ).hexdigest()
    if "model_attempts" in episode_dir.parts:
        # Experiment artifacts are development-only unless explicitly reviewed.
        # Keep this decision in cache metadata; never rewrite the source capture.
        if source_provenance.get("training_approved") is not True:
            source_provenance["training_approved"] = False
            source_provenance.setdefault("dataset_role", "development_only")
    cached_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists() else None
    )
    has_cached_media_hashes = cached_metadata is not None and all(
        isinstance(cached_metadata.get(key), str)
        for key in ("source_video_sha256", "source_actions_sha256")
    )
    media_changed = has_cached_media_hashes and any(
        cached_metadata.get(key) != source_provenance[key]
        for key in ("source_video_sha256", "source_actions_sha256")
    )
    if output_path.exists() and cached_actions_path.exists() and metadata_path.exists() and not overwrite:
        if not media_changed:
            updates = dict(source_provenance)
            if (
                not has_cached_media_hashes
                or cached_metadata.get("cache_source_hash_status") != "verified"
            ):
                # Do not claim that pre-existing arrays were made from these
                # newly computed hashes; their creation-time inputs are unknown.
                updates["cache_source_hash_status"] = "legacy_unverified"
            if map_name:
                updates["map"] = map_name
            changed = any(cached_metadata.get(key) != value for key, value in updates.items())
            if changed:
                cached_metadata.update(updates)
                temporary_metadata = metadata_path.with_suffix(".tmp.json")
                temporary_metadata.write_text(json.dumps(cached_metadata, indent=2) + "\n", encoding="utf-8")
                os.replace(temporary_metadata, metadata_path)
            return output_path

    if metadata_path.exists():
        # Keep a failed/interrupted refresh out of training. The old metadata
        # must not continue approving arrays while one or both files change.
        cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        previously_pending = cached_metadata.get("training_approved") is False
        cached_metadata["training_approved"] = False
        cached_metadata.pop("review_approval", None)
        cached_metadata["cache_refresh_in_progress"] = True
        temporary_metadata = metadata_path.with_suffix(".tmp.json")
        temporary_metadata.write_text(json.dumps(cached_metadata, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary_metadata, metadata_path)
        if media_changed:
            # A source-level approval cannot carry over to different media.
            source_provenance["training_approved"] = False
        elif previously_pending and source_provenance.get("training_approved") is not True:
            # A refreshed cache is new evidence whenever source metadata does
            # not explicitly approve it. Require a fresh review for pending and
            # legacy sources instead of dropping their prior cache-level gate.
            source_provenance["training_approved"] = False

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    declared_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if declared_count != len(rows):
        capture.release()
        raise ValueError(
            f"{episode_dir.name}: video has {declared_count} frames but actions.csv has {len(rows)} rows. "
            "Refusing to create a misaligned dataset."
        )

    temporary_path = cache_dir / f".{episode_dir.name}.tmp.npy"
    temporary_actions_path = cache_dir / f".{episode_dir.name}.actions.tmp.npy"
    frames = np.lib.format.open_memmap(
        temporary_path, mode="w+", dtype=np.uint8,
        shape=(len(rows), TARGET_HEIGHT, TARGET_WIDTH, 3),
    )
    decoded = 0
    try:
        while decoded < len(rows):
            ok, frame_bgr = capture.read()
            if not ok:
                raise ValueError(f"{episode_dir.name}: video ended at frame {decoded}, expected {len(rows)}")
            frames[decoded] = preprocess_bgr_frame(frame_bgr)
            decoded += 1
        extra, _ = capture.read()
        if extra:
            raise ValueError(f"{episode_dir.name}: video contains extra frames beyond actions.csv")
    finally:
        capture.release()
        del frames

    if (
        sha256_file(video_path) != source_provenance["source_video_sha256"]
        or sha256_file(actions_path) != source_provenance["source_actions_sha256"]
    ):
        raise RuntimeError(
            f"{episode_dir.name}: source video or actions changed during preprocessing"
        )

    source_provenance["cache_source_hash_status"] = "verified"
    os.replace(temporary_path, output_path)
    np.save(temporary_actions_path, action_array(rows))
    os.replace(temporary_actions_path, cached_actions_path)
    metadata: dict[str, Any] = {
        "episode": episode_dir.name,
        "source_video": str(video_path),
        "actions_csv": str(actions_path),
        "cached_actions": cached_actions_path.name,
        "frame_count": decoded,
        "source_size": [source_width, source_height],
        "source_fps": source_fps,
        "preprocessing": PREPROCESSING_CONFIG,
    }
    if map_name:
        metadata["map"] = map_name
    metadata.update(source_provenance)
    temporary_metadata = metadata_path.with_suffix(".tmp.json")
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary_metadata, metadata_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache SHIONN recording frames at 320x180 RGB.")
    parser.add_argument("--recordings-dir", type=Path, default=Path("episodes"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/datasets/cached_frames"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    episodes = discover_episodes(args.recordings_dir)
    if not episodes:
        raise SystemExit(f"No episodes found in {args.recordings_dir}")
    for episode in episodes:
        result = cache_episode(episode, args.cache_dir, args.overwrite)
        print(f"cached {episode.name}: {result}")


if __name__ == "__main__":
    main()
