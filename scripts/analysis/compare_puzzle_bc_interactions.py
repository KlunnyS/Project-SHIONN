"""Paired, fixed-decoder validation comparison for puzzle BC checkpoints.

This evaluator reads only the frozen split's development-validation episodes.
It reports action-label score ranking/calibration and contiguous ``use`` spans;
those spans are not independently verified semantic interactions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from models.imitation.dataset import (
    BINARY_ACTION_COLUMNS,
    BehaviorCloningDataset,
    discover_cached_episodes,
)
from models.imitation.frozen_split import load_frozen_split
from models.imitation.inference import PolicyInference

USE_THRESHOLD = 0.5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def spans(frame_ids: np.ndarray, positive: np.ndarray) -> list[tuple[int, int]]:
    result: list[tuple[int, int]] = []
    start = end = None
    previous = None
    for frame, active in zip(frame_ids.tolist(), positive.tolist()):
        if active and (start is None or previous is None or frame == previous + 1):
            start = frame if start is None else start
            end = frame
        elif active:
            result.append((int(start), int(end)))
            start = end = frame
        elif start is not None:
            result.append((int(start), int(end)))
            start = end = None
        previous = frame
    if start is not None:
        result.append((int(start), int(end)))
    return result


def match_spans(
    predicted: list[tuple[int, int]], truth: list[tuple[int, int]],
) -> tuple[list[tuple[int, int, int]], int]:
    candidates = []
    for pi, (ps, pe) in enumerate(predicted):
        for ti, (ts, te) in enumerate(truth):
            overlap = min(pe, te) - max(ps, ts) + 1
            if overlap > 0:
                candidates.append((overlap, pi, ti))
    used_p: set[int] = set()
    used_t: set[int] = set()
    matches = []
    for overlap, pi, ti in sorted(candidates, reverse=True):
        if pi in used_p or ti in used_t:
            continue
        used_p.add(pi)
        used_t.add(ti)
        matches.append((pi, ti, overlap))
    return matches, len(used_t)


def binary_counts(labels: np.ndarray, predicted: np.ndarray) -> dict:
    tp = int(np.sum(labels & predicted))
    fp = int(np.sum(~labels & predicted))
    fn = int(np.sum(labels & ~predicted))
    tn = int(np.sum(~labels & ~predicted))
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "positive_labels": tp + fn,
        "predicted_positive": tp + fp,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }


def ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    positives = scores[labels]
    negatives = scores[~labels]
    if len(positives) and len(negatives):
        comparisons = positives[:, None] - negatives[None, :]
        auc = float(np.mean((comparisons > 0) + 0.5 * (comparisons == 0)))
    else:
        auc = None
    if len(positives):
        order = np.argsort(-scores, kind="stable")
        sorted_labels = labels[order].astype(np.int64)
        cumulative = np.cumsum(sorted_labels)
        positive_ranks = np.flatnonzero(sorted_labels) + 1
        average_precision = float(np.mean(cumulative[positive_ranks - 1] / positive_ranks))
    else:
        average_precision = None
    edges = np.linspace(0.0, 1.0, 11)
    reliability = []
    ece = 0.0
    for index in range(10):
        selected = (scores >= edges[index]) & (
            scores <= edges[index + 1] if index == 9 else scores < edges[index + 1]
        )
        count = int(selected.sum())
        if count:
            mean_score = float(scores[selected].mean())
            positive_rate = float(labels[selected].mean())
            ece += count / max(1, len(scores)) * abs(mean_score - positive_rate)
        else:
            mean_score = positive_rate = None
        reliability.append({
            "lower": float(edges[index]), "upper": float(edges[index + 1]),
            "count": count, "mean_score": mean_score,
            "positive_rate": positive_rate,
        })
    quantiles = {}
    for name, values in (("positive", positives), ("negative", negatives)):
        quantiles[name] = {
            str(q): float(np.quantile(values, q)) if len(values) else None
            for q in (0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
        }
    return {
        "roc_auc": auc,
        "average_precision": average_precision,
        "prevalence": float(labels.mean()) if len(labels) else None,
        "brier_score": float(np.mean((scores - labels.astype(np.float64)) ** 2)),
        "ece_fixed_10_bins": float(ece),
        "score_quantiles": quantiles,
        "reliability_bins": reliability,
    }


def checkpoint_contract(path: Path) -> dict:
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint contract {metadata_path}")
    metadata = json.loads(metadata_path.read_text())
    config = metadata["config"]
    training = config["training"]
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": sha256(path),
        "architecture": config.get("architecture"),
        "memory": config.get("memory"),
        "preprocessing": config.get("preprocessing"),
        "action_columns": config.get("action_columns"),
        "mouse_bins": config.get("target_processing", {}).get("mouse_bins"),
        "initial_policy_checkpoint_sha256": training.get("initial_policy_checkpoint_sha256"),
        "fixed_mouse_bin_config_sha256": training.get("fixed_mouse_bin_config_sha256"),
        "split_id": training.get("split_id"),
        "split_sha256": training.get("split_sha256"),
        "seed": training.get("seed"),
        "optimizer": {
            key: training.get(key)
            for key in ("batch_size", "learning_rate", "weight_decay", "max_grad_norm",
                        "label_smoothing", "sampling", "binary_class_weighting",
                        "positive_action_weights", "jump_positive_weight", "lr_scheduler")
        },
        "training_episodes": training.get("training_episodes", []),
        "validation_episodes": training.get("validation_episodes", []),
    }


def evaluate_checkpoint(
    checkpoint: Path,
    validation: list,
    dataset: BehaviorCloningDataset,
    device: str,
) -> dict:
    inference = PolicyInference(checkpoint, device=device)
    all_labels: list[bool] = []
    all_scores: list[float] = []
    action_labels: dict[str, list[bool]] = {name: [] for name in BINARY_ACTION_COLUMNS}
    action_scores: dict[str, list[float]] = {name: [] for name in BINARY_ACTION_COLUMNS}
    mouse_abs_errors: dict[str, list[float]] = {"mouse_dx": [], "mouse_dy": []}
    episode_results = {}
    for episode_index, manifest in enumerate(validation):
        inference.reset()
        frame_ids: list[int] = []
        labels: list[bool] = []
        scores: list[float] = []
        episode_action_labels: dict[str, list[bool]] = {name: [] for name in BINARY_ACTION_COLUMNS}
        episode_action_scores: dict[str, list[float]] = {name: [] for name in BINARY_ACTION_COLUMNS}
        episode_mouse_abs_errors: dict[str, list[float]] = {"mouse_dx": [], "mouse_dy": []}
        for sample_index, (sample_episode, frame_index) in enumerate(dataset.index):
            if sample_episode != episode_index:
                continue
            stacked, target = dataset[sample_index]
            prediction, diagnostics = inference.predict_stacked_tensor(stacked)
            label = bool(target[5] != 0)
            score = float(diagnostics["binary_probabilities"]["use"])
            if prediction["use"] != int(score >= USE_THRESHOLD):
                raise AssertionError("PolicyInference decoder differs from fixed 0.5 threshold")
            frame_ids.append(int(frame_index))
            labels.append(label)
            scores.append(score)
            for action_index, action_name in enumerate(BINARY_ACTION_COLUMNS):
                action_label = bool(target[action_index] != 0)
                action_score = float(diagnostics["binary_probabilities"][action_name])
                if prediction[action_name] != int(action_score >= USE_THRESHOLD):
                    raise AssertionError(f"PolicyInference decoder differs for {action_name}")
                episode_action_labels[action_name].append(action_label)
                episode_action_scores[action_name].append(action_score)
            for axis_index, axis_name in enumerate(("mouse_dx", "mouse_dy"), start=8):
                episode_mouse_abs_errors[axis_name].append(
                    abs(float(prediction[axis_name]) - float(target[axis_index]))
                )
        frame_array = np.asarray(frame_ids, dtype=np.int64)
        label_array = np.asarray(labels, dtype=bool)
        score_array = np.asarray(scores, dtype=np.float64)
        pred_array = score_array >= USE_THRESHOLD
        truth_spans = spans(frame_array, label_array)
        predicted_spans = spans(frame_array, pred_array)
        matches, matched_truth = match_spans(predicted_spans, truth_spans)
        offsets = [predicted_spans[pi][0] - truth_spans[ti][0] for pi, ti, _ in matches]
        episode_results[manifest.name] = {
            "map": manifest.map_name,
            "usable_frames": len(frame_array),
            "positive_use_ticks": int(label_array.sum()),
            "predicted_use_ticks_at_0_5": int(pred_array.sum()),
            "tick_metrics": binary_counts(label_array, pred_array),
            "truth_action_spans": len(truth_spans),
            "predicted_action_spans_at_0_5": len(predicted_spans),
            "matched_action_spans": matched_truth,
            "event_precision": matched_truth / len(predicted_spans) if predicted_spans else None,
            "event_recall": matched_truth / len(truth_spans) if truth_spans else None,
            "matched_span_onset_offsets_frames": offsets,
            "score_metrics": ranking_metrics(label_array, score_array),
            "binary_actions": {
                name: {
                    "tick_metrics": binary_counts(
                        np.asarray(episode_action_labels[name], dtype=bool),
                        np.asarray(episode_action_scores[name], dtype=np.float64) >= USE_THRESHOLD,
                    ),
                    "score_metrics": ranking_metrics(
                        np.asarray(episode_action_labels[name], dtype=bool),
                        np.asarray(episode_action_scores[name], dtype=np.float64),
                    ),
                }
                for name in BINARY_ACTION_COLUMNS
            },
            "mouse_decoded_absolute_error": {
                name: {
                    "mean": float(np.mean(values)) if values else None,
                    "median": float(np.median(values)) if values else None,
                    "exact_match_fraction": float(np.mean(np.asarray(values) == 0)) if values else None,
                }
                for name, values in episode_mouse_abs_errors.items()
            },
            "truth_spans_frames": truth_spans,
            "predicted_spans_frames": predicted_spans,
        }
        all_labels.extend(labels)
        all_scores.extend(scores)
        for action_name in BINARY_ACTION_COLUMNS:
            action_labels[action_name].extend(episode_action_labels[action_name])
            action_scores[action_name].extend(episode_action_scores[action_name])
        for axis_name in mouse_abs_errors:
            mouse_abs_errors[axis_name].extend(episode_mouse_abs_errors[axis_name])
    y = np.asarray(all_labels, dtype=bool)
    scores = np.asarray(all_scores, dtype=np.float64)
    pred = scores >= USE_THRESHOLD
    total_truth_spans = sum(value["truth_action_spans"] for value in episode_results.values())
    total_pred_spans = sum(value["predicted_action_spans_at_0_5"] for value in episode_results.values())
    total_matched = sum(value["matched_action_spans"] for value in episode_results.values())
    offsets = [offset for value in episode_results.values()
               for offset in value["matched_span_onset_offsets_frames"]]
    return {
        "checkpoint": checkpoint_contract(checkpoint),
        "decoder": {"use_probability_threshold": USE_THRESHOLD, "threshold_tuned": False},
        "aggregate": {
            "usable_frames": len(y),
            "tick_metrics": binary_counts(y, pred),
            "truth_action_spans": total_truth_spans,
            "predicted_action_spans": total_pred_spans,
            "matched_action_spans": total_matched,
            "event_precision": total_matched / total_pred_spans if total_pred_spans else None,
            "event_recall": total_matched / total_truth_spans if total_truth_spans else None,
            "matched_span_onset_offsets_frames": offsets,
            "score_metrics": ranking_metrics(y, scores),
            "binary_actions": {
                name: {
                    "tick_metrics": binary_counts(
                        np.asarray(action_labels[name], dtype=bool),
                        np.asarray(action_scores[name], dtype=np.float64) >= USE_THRESHOLD,
                    ),
                    "score_metrics": ranking_metrics(
                        np.asarray(action_labels[name], dtype=bool),
                        np.asarray(action_scores[name], dtype=np.float64),
                    ),
                }
                for name in BINARY_ACTION_COLUMNS
            },
            "mouse_decoded_absolute_error": {
                name: {
                    "mean": float(np.mean(values)) if values else None,
                    "median": float(np.median(values)) if values else None,
                    "exact_match_fraction": float(np.mean(np.asarray(values) == 0)) if values else None,
                }
                for name, values in mouse_abs_errors.items()
            },
        },
        "episodes": episode_results,
    }


def evaluate(args: argparse.Namespace) -> dict:
    split = load_frozen_split(args.split_manifest)
    base = discover_cached_episodes(args.cache_dir)
    split.verify_cache(base, "base")
    validation = [item for item in base if split.role(item, "base") == "validation"]
    if not validation:
        raise ValueError("Frozen split has no validation episodes")
    candidates = [Path(args.checkpoint_a), Path(args.checkpoint_b)]
    contracts = [checkpoint_contract(path) for path in candidates]
    a, b = contracts
    for key in ("architecture", "memory", "preprocessing", "action_columns", "mouse_bins",
                "initial_policy_checkpoint_sha256", "fixed_mouse_bin_config_sha256", "seed", "optimizer"):
        if a[key] != b[key]:
            raise ValueError(f"Paired checkpoint invariant differs: {key}")
    if a["validation_episodes"] != b["validation_episodes"]:
        raise ValueError("Paired checkpoints used different validation episodes")
    split_episode_ids = {name for (group, name) in split.episodes if group == "base"}
    validation_ids = {item.name for item in validation}
    if (set(a["validation_episodes"]) != validation_ids
            or set(b["validation_episodes"]) != validation_ids
            or validation_ids - split_episode_ids):
        raise ValueError("Checkpoint validation episodes do not match the frozen split")
    dataset = BehaviorCloningDataset(validation, trim_leading_idle=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {
        "schema": "shionn_puzzle_bc_paired_action_comparison_v3",
        "experiment_id": args.experiment_id,
        "evaluation_scope": "Frozen development-validation episodes from the supplied split only; no evaluation or sealed data loaded.",
        "interpretation_limit": "Labels and contiguous use spans are recorded button-action ticks, not semantic interaction events or proof of pickup/stable placement. Onset offsets are action-span timing only.",
        "split": str(args.split_manifest),
        "split_sha256": sha256(args.split_manifest),
        "cache_dir": str(args.cache_dir),
        "validation_episodes": [item.name for item in validation],
        "arms": {
            args.arm_a_name: evaluate_checkpoint(candidates[0], validation, dataset, args.device),
            args.arm_b_name: evaluate_checkpoint(candidates[1], validation, dataset, args.device),
        },
        "paired_invariants": {
            "initial_checkpoint_sha256": a["initial_policy_checkpoint_sha256"],
            "fixed_mouse_decoder_sha256": a["fixed_mouse_bin_config_sha256"],
            "seed": a["seed"],
            "optimizer_settings": a["optimizer"],
            "use_threshold": USE_THRESHOLD,
            "validation_episode_ids_identical": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-a", "--v4-checkpoint", dest="checkpoint_a", type=Path, required=True)
    parser.add_argument("--checkpoint-b", "--v6-checkpoint", dest="checkpoint_b", type=Path, required=True)
    parser.add_argument("--arm-a-name", default="v4")
    parser.add_argument("--arm-b-name", default="v6")
    parser.add_argument("--experiment-id", default="paired-fixed-decoder-interaction-comparison")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.arm_a_name == args.arm_b_name:
        parser.error("--arm-a-name and --arm-b-name must differ")
    report = evaluate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "output": str(args.output),
        "validation_episodes": report["validation_episodes"],
        args.arm_a_name: report["arms"][args.arm_a_name]["aggregate"],
        args.arm_b_name: report["arms"][args.arm_b_name]["aggregate"],
    }, indent=2))


if __name__ == "__main__":
    main()
