"""Approved, hash-bound fine phase targets for the puzzle imitation trainer.

Fine phase labels are optional auxiliary targets. This module deliberately
accepts training-role episodes only; evaluation annotations belong to a
separate analysis path and must never be passed to the optimizer.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np


PUZZLE_FINE_PHASE_SCHEMA = "shionn_puzzle_manipulation_events_v1"
PUZZLE_FINE_PHASE_APPROVAL_SCHEMA = "shionn_puzzle_phase_fit_approval_v1"
PUZZLE_FINE_PHASES = (
    "approach_unheld",
    "pickup_interaction",
    "carry_transit",
    "button_alignment",
    "deliberate_release",
    "placement_verification",
    "failed_interaction",
    "recovery",
    "reach_exit",
)
UNKNOWN_PHASE = -100
_HASH_KEYS = ("video_sha256", "actions_sha256", "metadata_sha256")
_CACHE_HASH_KEYS = {
    "video_sha256": "source_video_sha256",
    "actions_sha256": "source_actions_sha256",
    "metadata_sha256": "source_metadata_sha256",
}


def _read_json(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value, raw


def _check_hashes(value: object, where: str) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != set(_HASH_KEYS):
        raise ValueError(f"{where}: source_hashes must contain exactly {_HASH_KEYS}")
    hashes = {key: value[key] for key in _HASH_KEYS}
    if any(not isinstance(item, str) or re.fullmatch(r"[0-9a-f]{64}", item) is None
           for item in hashes.values()):
        raise ValueError(f"{where}: malformed SHA-256 source hash")
    return hashes


def load_approved_training_phase_targets(
    annotation_path: Path,
    approval_path: Path,
    manifests: list,
    frozen_split,
    first_action_frames: dict[str, int],
) -> tuple[dict[str, np.ndarray], dict]:
    """Return masked per-frame labels only for explicitly approved train clips.

    The approval binds the finalized annotation artifact, frozen split digest,
    episode/session role, and exact video/action/metadata hashes. Intervals
    whose ``fit_approval_id`` is null remain analysis-only and are masked.
    """
    if frozen_split is None:
        raise ValueError("Fine phase fitting requires a frozen split manifest")
    annotations, annotation_raw = _read_json(annotation_path)
    approval, approval_raw = _read_json(approval_path)
    if annotations.get("schema") != PUZZLE_FINE_PHASE_SCHEMA:
        raise ValueError("Unsupported fine phase annotation schema")
    if not isinstance(annotations.get("annotation_set_id"), str) or not annotations["annotation_set_id"].strip():
        raise ValueError("Fine phase annotations need a nonempty annotation_set_id")
    if approval.get("schema") != PUZZLE_FINE_PHASE_APPROVAL_SCHEMA:
        raise ValueError("Unsupported fine phase approval schema")
    approval_id = approval.get("approval_id")
    reviewer = approval.get("reviewer")
    approved_at = approval.get("approved_at")
    scope = approval.get("scope")
    if (
        approval.get("decision") != "approved"
        or not isinstance(approval_id, str) or not approval_id.strip()
        or not isinstance(reviewer, str) or not reviewer.strip()
        or not isinstance(approved_at, str) or not approved_at.strip()
        or not isinstance(scope, dict)
        or scope.get("purpose") != "auxiliary_phase_training"
        or scope.get("role") != "train"
        or scope.get("validation") is not False
        or scope.get("independent_evaluation") is not False
        or scope.get("sealed") is not False
        or scope.get("eval01") is not False
        or scope.get("split_id") != frozen_split.split_id
        or scope.get("split_sha256") != frozen_split.digest
        or approval.get("annotation_sha256") != hashlib.sha256(annotation_raw).hexdigest()
    ):
        raise ValueError("Fine phase approval does not authorize this annotation/split for train-only use")

    allowed = {}
    for record in approval.get("episodes", []):
        if not isinstance(record, dict):
            raise ValueError("Malformed approved phase episode record")
        episode_id = record.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id or episode_id in allowed:
            raise ValueError("Duplicate or invalid approved phase episode ID")
        if record.get("role") != "train":
            raise ValueError(f"{episode_id}: phase approval must be train-only")
        hashes = _check_hashes(record.get("source_hashes"), episode_id)
        allowed[episode_id] = (record.get("session_id"), hashes)
    if not allowed:
        raise ValueError("Fine phase approval contains no approved episodes")

    active = {manifest.name: manifest for manifest in manifests}
    split_entries = {
        episode_id: (group, entry)
        for (group, episode_id), entry in frozen_split.episodes.items()
    }
    targets = {
        manifest.name: np.full(manifest.frame_count, UNKNOWN_PHASE, dtype=np.int64)
        for manifest in manifests
    }
    annotated_ids = set()
    labeled_frames = 0
    for episode in annotations.get("episodes", []):
        if not isinstance(episode, dict):
            raise ValueError("Malformed annotated episode")
        episode_id = episode.get("episode_id")
        if episode_id in annotated_ids:
            raise ValueError(f"Duplicate annotation episode: {episode_id}")
        annotated_ids.add(episode_id)
        manifest = active.get(episode_id)
        if manifest is None:
            raise ValueError(f"Annotation episode is not in this active training cohort: {episode_id}")
        if manifest.map_name in {
            "shionn_cube_layout_eval01", "evaluation1", "evaluation2",
        }:
            raise ValueError("Evaluation chamber annotations cannot enter fine phase training")
        group_entry = split_entries.get(episode_id)
        if group_entry is None:
            raise ValueError(f"Annotation episode is absent from the frozen split: {episode_id}")
        group, split_entry = group_entry
        if split_entry.get("role") != "train" or frozen_split.role(manifest, group) != "train":
            raise ValueError(f"Non-training episode in fine phase training annotations: {episode_id}")
        if episode.get("split_id") != frozen_split.split_id or episode.get("role") != "train":
            raise ValueError(f"{episode_id}: annotation split/role does not match the active train split")
        session_id = episode.get("session_id")
        if not isinstance(session_id, str) or session_id != split_entry.get("session_id"):
            raise ValueError(f"{episode_id}: annotation session differs from frozen split")

        source_hashes = _check_hashes(episode.get("source_hashes"), episode_id)
        cache_meta_path = manifest.frames_path.with_suffix(".json")
        cache_meta, _ = _read_json(cache_meta_path)
        cached_hashes = {
            key: cache_meta.get(cache_key)
            for key, cache_key in _CACHE_HASH_KEYS.items()
        }
        if source_hashes != cached_hashes:
            raise ValueError(f"{episode_id}: annotation hashes differ from cache source hashes")
        split_hashes = split_entry.get("source_sha256")
        if split_hashes is not None:
            if not isinstance(split_hashes, dict) or set(split_hashes) != {"video", "actions", "metadata"}:
                raise ValueError(f"{episode_id}: malformed frozen source hashes")
            normalized_split_hashes = {
                "video_sha256": split_hashes["video"],
                "actions_sha256": split_hashes["actions"],
                "metadata_sha256": split_hashes["metadata"],
            }
            if source_hashes != normalized_split_hashes:
                raise ValueError(f"{episode_id}: annotation hashes differ from frozen split hashes")

        approved_record = allowed.get(episode_id)
        intervals = episode.get("phase_intervals", [])
        if not isinstance(intervals, list):
            raise ValueError(f"{episode_id}: phase_intervals must be an array")
        has_authorized_interval = any(
            isinstance(interval, dict) and interval.get("fit_approval_id") == approval_id
            for interval in intervals
        )
        if has_authorized_interval:
            if approved_record != (session_id, source_hashes):
                raise ValueError(f"{episode_id}: interval approval is not bound to this episode/session/hash")
        elif approved_record is not None and approved_record != (session_id, source_hashes):
            raise ValueError(f"{episode_id}: approval record does not match source provenance")

        occupied = np.zeros(manifest.frame_count, dtype=bool)
        for interval in intervals:
            if not isinstance(interval, dict):
                raise ValueError(f"{episode_id}: malformed phase interval")
            fit_id = interval.get("fit_approval_id")
            if fit_id is None:
                continue
            if fit_id != approval_id:
                raise ValueError(f"{episode_id}: phase interval references a different approval")
            if interval.get("confidence") != "high":
                continue
            phase_name = interval.get("class")
            if phase_name not in PUZZLE_FINE_PHASES:
                raise ValueError(f"{episode_id}: unknown fine phase {phase_name!r}")
            frames = interval.get("frames")
            evidence = interval.get("visual_evidence")
            if (
                not isinstance(frames, list) or len(frames) != 2
                or any(type(frame) is not int for frame in frames)
                or not isinstance(evidence, list) or not evidence
            ):
                raise ValueError(f"{episode_id}: high-confidence phase interval needs frames and visual evidence")
            start, end = frames
            if not 0 <= start <= end < manifest.frame_count:
                raise ValueError(f"{episode_id}: phase interval is outside the episode")
            for frame in evidence:
                if type(frame) is not int or not 0 <= frame < manifest.frame_count:
                    raise ValueError(f"{episode_id}: visual evidence frame is outside the episode")
            if occupied[start:end + 1].any():
                raise ValueError(f"{episode_id}: overlapping supervised phase intervals")
            occupied[start:end + 1] = True
            phase_index = PUZZLE_FINE_PHASES.index(phase_name)
            targets[episode_id][start:end + 1] = phase_index
            labeled_frames += end - start + 1

    if set(allowed) - annotated_ids:
        raise ValueError("Phase approval contains episodes missing from the annotation artifact")
    usable_labeled_frames = sum(
        int(np.count_nonzero(targets[item.name][first_action_frames[item.name]:] >= 0))
        for item in manifests
    )
    if usable_labeled_frames == 0:
        raise ValueError("No high-confidence, approved fine phase frames remain after leading-idle trimming")
    metadata = {
        "approval_id": approval_id,
        "annotation_set_id": annotations.get("annotation_set_id"),
        "annotation_sha256": hashlib.sha256(annotation_raw).hexdigest(),
        "approval_sha256": hashlib.sha256(approval_raw).hexdigest(),
        "approved_episode_ids": sorted(allowed),
        "labeled_frames": usable_labeled_frames,
    }
    return targets, metadata
