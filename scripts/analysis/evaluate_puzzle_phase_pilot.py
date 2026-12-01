"""Sequentially replay a frozen puzzle policy on its approved validation episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.imitation.dataset import (
    ACTION_COLUMNS,
    BINARY_ACTION_COLUMNS,
    BehaviorCloningDataset,
    discover_cached_episodes,
)
from models.imitation.frozen_split import load_frozen_split
from models.imitation.inference import PolicyInference
from models.imitation.puzzle_progress import PUZZLE_PHASES


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binary_counts(values: list[tuple[int, int]]) -> dict:
    tn = fp = fn = tp = 0
    for truth, prediction in values:
        if truth and prediction:
            tp += 1
        elif truth:
            fn += 1
        elif prediction:
            fp += 1
        else:
            tn += 1
    positive = tp + fn
    negative = tn + fp
    balanced = None if not positive or not negative else (
        tp / positive + tn / negative
    ) / 2
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "positive_labels": positive,
        "predicted_positive": tp + fp,
        "accuracy": (tn + tp) / max(1, tn + fp + fn + tp),
        "balanced_accuracy": balanced,
    }


def evaluate(args: argparse.Namespace) -> dict:
    split = load_frozen_split(args.split_manifest)
    manifests = discover_cached_episodes(args.cache_dir)
    split.verify_cache(manifests, "base")
    validation = [item for item in manifests if split.role(item, "base") == "validation"]
    if not validation:
        raise ValueError("The frozen split has no validation episodes")
    pending = [item.name for item in validation if item.training_approved is not True]
    if pending:
        raise ValueError(f"Validation contains unapproved sources: {pending}")
    phase_labels = json.loads(args.phase_labels.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_split = checkpoint["config"].get("training", {}).get(
        "split_id", checkpoint["config"].get("split_id")
    )
    if checkpoint_split != split.split_id:
        raise ValueError("Checkpoint and evaluation split IDs differ")
    validation_names = {item.name for item in validation}
    if not validation_names.issubset(phase_labels):
        raise ValueError("Phase labels are missing validation episodes")

    inference = PolicyInference(args.checkpoint, device=args.device)
    dataset = BehaviorCloningDataset(validation, trim_leading_idle=True)
    episodes: dict[str, dict] = {}
    for episode_index, manifest in enumerate(validation):
        inference.reset()
        pickup_frame, exit_frame = phase_labels[manifest.name]
        action_values: dict[str, dict[str, list[tuple[int, int]]]] = {
            phase: {name: [] for name in BINARY_ACTION_COLUMNS}
            for phase in PUZZLE_PHASES
        }
        mouse_values = {
            phase: {axis: [] for axis in ("dx", "dy")}
            for phase in PUZZLE_PHASES
        }
        phase_confusion = np.zeros((len(PUZZLE_PHASES), len(PUZZLE_PHASES)), dtype=np.int64)
        phase_samples = 0
        for sample_index, (sample_episode, frame_index) in enumerate(dataset.index):
            if sample_episode != episode_index:
                continue
            stacked, target = dataset[sample_index]
            prediction, diagnostics = inference.predict_stacked_tensor(stacked)
            phase = int(frame_index >= pickup_frame) + int(frame_index >= exit_frame)
            phase_name = PUZZLE_PHASES[phase]
            for action_index, name in enumerate(BINARY_ACTION_COLUMNS):
                action_values[phase_name][name].append(
                    (int(target[action_index] != 0), int(prediction[name] != 0))
                )
            target_delta = torch.as_tensor(target[8:10], dtype=torch.float32).reshape(1, 2)
            predicted_delta = torch.as_tensor(
                [[prediction["mouse_dx"], prediction["mouse_dy"]]], dtype=torch.float32
            )
            target_bins = inference.mouse_bins.encode(target_delta)
            predicted_bins = inference.mouse_bins.encode(predicted_delta)
            for axis_index, axis in enumerate(("dx", "dy")):
                truth = float(target[8 + axis_index])
                predicted = float(prediction["mouse_" + axis])
                mouse_values[phase_name][axis].append({
                    "bin_match": int(target_bins[axis_index][0] == predicted_bins[axis_index][0]),
                    "sign_match": int(np.sign(truth) == np.sign(predicted)),
                    "absolute_error": abs(truth - predicted),
                })
            probabilities = diagnostics.get("puzzle_phase_probabilities")
            if probabilities:
                predicted_phase = max(PUZZLE_PHASES, key=probabilities.__getitem__)
                predicted_index = PUZZLE_PHASES.index(predicted_phase)
                phase_confusion[phase, predicted_index] += 1
                phase_samples += 1

        action_summary = {}
        for phase_name in PUZZLE_PHASES:
            action_summary[phase_name] = {
                "frames": len(next(iter(action_values[phase_name].values()))),
                "binary_actions": {
                    name: _binary_counts(values)
                    for name, values in action_values[phase_name].items()
                },
                "mouse": {
                    axis: {
                        "samples": len(values),
                        "bin_agreement": float(np.mean([value["bin_match"] for value in values])) if values else None,
                        "sign_agreement": float(np.mean([value["sign_match"] for value in values])) if values else None,
                        "mean_absolute_error": float(np.mean([value["absolute_error"] for value in values])) if values else None,
                    }
                    for axis, values in mouse_values[phase_name].items()
                },
            }
        episodes[manifest.name] = {
            "frames": manifest.frame_count,
            "usable_frames": sum(value["frames"] for value in action_summary.values()),
            "phase_boundaries_zero_based": {
                "visibly_held_cube": pickup_frame,
                "open_exit_cue": exit_frame,
            },
            "actions_by_phase": action_summary,
            "progress_head": {
                "samples": phase_samples,
                "accuracy": int(np.trace(phase_confusion)) / max(1, phase_samples) if phase_samples else None,
                "confusion_true_rows_predicted_columns": phase_confusion.tolist() if phase_samples else None,
            },
        }
    return {
        "schema": "shionn_puzzle_phase_offline_replay_v1",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "architecture": checkpoint["config"].get("architecture"),
        "split_id": split.split_id,
        "split_sha256": split.digest,
        "phase_labels": str(args.phase_labels),
        "phase_labels_sha256": _sha256(args.phase_labels),
        "evaluation": "Sequential teacher-forced screenshot replay; hidden state resets per validation episode. This is offline action/phase agreement, not gameplay or independent generalization.",
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--phase-labels", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "architecture": report["architecture"],
        "validation_episodes": list(report["episodes"]),
    }, indent=2))


if __name__ == "__main__":
    main()
