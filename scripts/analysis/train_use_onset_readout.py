"""Fit a research-only readout for imminent use presses from frozen GRU state.

The future action is used only to build training targets. The readout receives
the current screenshot history representation from a frozen recurrent policy.
It is not connected to live inference or controller action selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models.imitation.dataset import BehaviorCloningDataset, discover_cached_episodes
from models.imitation.frozen_split import load_frozen_split
from models.imitation.inference import PolicyInference
from models.imitation.puzzle_progress import PUZZLE_PROGRESS_ARCHITECTURE


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CACHE = ROOT / "data/datasets/puzzle_bc_dev_20261129/base"
DEFAULT_EXTRA_CACHE = ROOT / "data/datasets/puzzle_bc_human_reacquisition_20261129"
DEFAULT_SPLIT = ROOT / "data/splits/puzzle-bc-dev-2026-11-v2.json"
APPROVED_SPLIT_ID = "puzzle-bc-dev-2026-11-v2"
APPROVED_SPLIT_SHA256 = "2ee0817df57c7dc4f97e7f13d7c848689fe6e39e2851e463c7c8481098a23753"
DEFAULT_PARENT = ROOT / "model_attempts/puzzle_phase_useweight_20261129/progress/checkpoints/best.pt"
DEFAULT_UNWEIGHTED = ROOT / "model_attempts/puzzle_phase_human_v2_20261129/progress/checkpoints/best.pt"
DEFAULT_WEIGHTED = DEFAULT_PARENT
DEFAULT_OUTPUT = ROOT / "model_attempts/puzzle_use_onset_probe_20261129"
USE_COLUMN = 5
HIDDEN_SIZE = 256


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_roles(base_cache: Path, extra_cache: Path, split_path: Path):
    split = load_frozen_split(split_path)
    base = discover_cached_episodes(base_cache)
    extra = discover_cached_episodes(extra_cache)
    split.verify_cache(base, "base")
    split.verify_cache(extra, "human_reacquisition")
    manifests = base + extra
    pending = [m.name for m in manifests if m.training_approved is not True]
    if pending:
        raise ValueError(f"Experiment contains unapproved cached sources: {pending[:5]}")
    base_names = {m.name for m in base}
    train = [
        m for m in manifests
        if split.role(m, "base" if m.name in base_names else "human_reacquisition") == "train"
    ]
    validation = [m for m in base if split.role(m, "base") == "validation"]
    if not train or len(validation) != 1:
        raise ValueError("Expected approved train episodes and exactly one base validation episode")
    return split, train, validation


def stacked_frame(frames: np.ndarray, frame_index: int) -> np.ndarray:
    indices = [max(0, frame_index - offset) for offset in (3, 2, 1, 0)]
    return np.ascontiguousarray(frames[indices].transpose(0, 3, 1, 2).reshape(12, 180, 320))


def upcoming_onset_targets(actions: np.ndarray, first_frame: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return usable frame IDs and labels for a press onset in the next 1..H frames."""
    pressed = np.asarray(actions[:, USE_COLUMN] > 0, dtype=bool)
    previous = np.r_[False, pressed[:-1]]
    onsets = np.flatnonzero(pressed & ~previous)
    targets = np.zeros(len(actions), dtype=np.float32)
    for onset in onsets:
        start = max(first_frame, onset - horizon)
        targets[start:onset] = 1.0
    frame_ids = np.arange(first_frame, len(actions), dtype=np.int64)
    return frame_ids, targets[frame_ids]


@torch.inference_mode()
def extract_features(
    policy, dataset: BehaviorCloningDataset, device: torch.device,
    horizon: int, chunk_size: int = 8,
):
    """Replay each episode in order, resetting recurrent memory at its start."""
    output = {}
    policy.eval()
    for episode_index, (frames, actions) in enumerate(dataset.episodes):
        first = dataset.first_action_frames[episode_index]
        hidden = None
        features = []
        frame_ids = np.arange(first, len(frames), dtype=np.int64)
        for start in range(first, len(frames), chunk_size):
            indices = range(start, min(start + chunk_size, len(frames)))
            stacks = np.stack([stacked_frame(frames, frame_index) for frame_index in indices])
            batch = torch.from_numpy(stacks).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.0)
            _, hidden, state_features = policy(batch, hidden=hidden, return_features=True)
            hidden = hidden.detach()
            features.append(state_features[0].float().cpu())
        feature_array = torch.cat(features, dim=0).numpy()
        onset_frame_ids, onset_targets = upcoming_onset_targets(actions, first, horizon)
        if not np.array_equal(frame_ids, onset_frame_ids):
            raise AssertionError("Feature/action frame indices diverged")
        output[dataset.episode_names[episode_index]] = {
            "features": feature_array,
            "frames": frame_ids,
            "targets": onset_targets,
            "actions": np.asarray(actions),
            "onsets": np.flatnonzero(
                (actions[:, USE_COLUMN] > 0)
                & ~np.r_[False, actions[:-1, USE_COLUMN] > 0]
            ).astype(np.int64),
        }
    return output


def event_spans(frame_ids: np.ndarray, active: np.ndarray, join_gap: int = 0):
    points = np.asarray(frame_ids)[np.asarray(active, dtype=bool)]
    spans: list[list[int]] = []
    for frame in points.tolist():
        if not spans or frame - spans[-1][-1] > join_gap + 1:
            spans.append([frame, frame])
        else:
            spans[-1][-1] = frame
    return spans


def score_onset_alerts(frame_ids: np.ndarray, scores: np.ndarray, onsets: np.ndarray, threshold: float, horizon: int = 4):
    """Match each alert span to at most one press 1..H frames in its future."""
    spans = event_spans(frame_ids, scores >= threshold)
    unmatched = set(map(int, onsets))
    matched = []
    extra = []
    for start, end in spans:
        candidates = [event for event in unmatched if 1 <= event - start <= horizon]
        if candidates:
            event = min(candidates, key=lambda value: value - start)
            unmatched.remove(event)
            matched.append({"alert_start": start, "alert_end": end, "press_onset": event, "lead_frames": event - start})
        else:
            extra.append({"alert_start": start, "alert_end": end})
    return {
        "threshold": float(threshold),
        "alert_spans": spans,
        "matched": matched,
        "extra": extra,
        "missed_press_onsets": sorted(unmatched),
        "counts": {"matched": len(matched), "extra": len(extra), "missed": len(unmatched)},
    }


def train_linear(features: np.ndarray, labels: np.ndarray, *, seed: int, epochs: int, device: torch.device):
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device).reshape(-1, 1)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(1e-5)
    x = (x - mean) / scale
    model = nn.Linear(x.shape[1], 1).to(device)
    positive = float(y.sum().item())
    if positive <= 0 or positive >= len(y):
        raise ValueError("Onset training labels need both positive and negative samples")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y) - positive) / positive], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=1e-2)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite onset readout loss")
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        final_loss = loss_fn(model(x), y)
    return model, mean.detach().cpu(), scale.detach().cpu(), float(final_loss.cpu())


def binary_scores(model, mean, scale, features: np.ndarray, device: torch.device):
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    x = (x - mean.to(device)) / scale.to(device).clamp_min(1e-5)
    with torch.inference_mode():
        return torch.sigmoid(model(x).squeeze(-1)).cpu().numpy()


def make_samples(episodes: dict, names: list[str], *, feature_key: bool):
    feature_rows, labels, timing = [], [], []
    for name in names:
        item = episodes[name]
        if feature_key:
            feature_rows.append(item["features"])
        labels.append(item["targets"])
        timing.extend((float(frame / 24.0), float(target))
                      for frame, target in zip(item["frames"], item["targets"]))
    x = np.concatenate(feature_rows) if feature_key else np.asarray([[t] for t, _ in timing], dtype=np.float32)
    y = np.concatenate(labels)
    return x, y, timing


def predict_uses(checkpoint: Path, dataset: BehaviorCloningDataset, device: torch.device):
    inference = PolicyInference(checkpoint, device=str(device))
    inference.reset()
    result = {}
    for episode_index, name in enumerate(dataset.episode_names):
        inference.reset()
        rows = [(i, frame) for i, (ep, frame) in enumerate(dataset.index) if ep == episode_index]
        result[name] = []
        for item_index, frame in rows:
            stacked, _ = dataset[item_index]
            action, diagnostics = inference.predict_stacked_tensor(stacked)
            result[name].append((int(frame), int(action["use"]), float(diagnostics["binary_probabilities"]["use"])))
    return result


def verify_policy_checkpoint(path: Path, split_id: str, split_digest: str, *, role: str | None = None) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint.get("config", {})
    if config.get("architecture") != PUZZLE_PROGRESS_ARCHITECTURE:
        raise ValueError(f"{path}: expected {PUZZLE_PROGRESS_ARCHITECTURE}")
    training = config.get("training", {})
    if training.get("split_id") != split_id or training.get("split_sha256") != split_digest:
        raise ValueError(f"{path}: checkpoint and exact frozen data split differ")
    weights = training.get("positive_action_weights", {})
    if role == "unweighted" and (
        training.get("binary_class_weighting") != "none"
        or weights != {}
        or float(training.get("jump_positive_weight", 0.0)) != 3.0
    ):
        raise ValueError(f"{path}: expected the unweighted action baseline")
    if role == "use_weight_5" and (
        training.get("binary_class_weighting") != "none"
        or weights != {"use": 5.0}
        or float(training.get("jump_positive_weight", 0.0)) != 3.0
    ):
        raise ValueError(f"{path}: expected the use-positive-weight-5 action baseline")


def evaluate(args):
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    split, train_manifests, validation_manifests = load_roles(args.base_cache, args.extra_cache, args.split)
    if split.split_id != APPROVED_SPLIT_ID or split.digest != APPROVED_SPLIT_SHA256:
        raise ValueError("This experiment is pinned to the approved puzzle BC v2 split")
    verify_policy_checkpoint(args.parent_checkpoint, split.split_id, split.digest)
    verify_policy_checkpoint(
        args.unweighted_checkpoint, split.split_id, split.digest, role="unweighted",
    )
    verify_policy_checkpoint(
        args.weighted_checkpoint, split.split_id, split.digest, role="use_weight_5",
    )
    parent = PolicyInference(args.parent_checkpoint, device=str(device))
    if parent.config.get("architecture") != PUZZLE_PROGRESS_ARCHITECTURE:
        raise ValueError("Parent checkpoint must be a puzzle-progress recurrent checkpoint")
    if int(parent.config.get("memory", {}).get("hidden_size", -1)) != HIDDEN_SIZE:
        raise ValueError(f"Readout implementation expects hidden size {HIDDEN_SIZE}")
    checkpoint_split = parent.config.get("training", {}).get("split_id")
    if checkpoint_split != split.split_id:
        raise ValueError("Parent checkpoint and frozen data split differ")
    # Replay all screenshots from video frame 0. Never use demonstrated action
    # labels to choose a reset or the first scored observation.
    train_data = BehaviorCloningDataset(train_manifests, trim_leading_idle=False)
    validation_data = BehaviorCloningDataset(validation_manifests, trim_leading_idle=False)
    train_episode_data = extract_features(parent.policy, train_data, device, args.horizon)
    validation_episode_data = extract_features(parent.policy, validation_data, device, args.horizon)

    train_names = list(train_episode_data)
    validation_names = list(validation_episode_data)
    train_x, train_y, train_timing = make_samples(train_episode_data, train_names, feature_key=True)
    onset_model, feature_mean, feature_scale, train_loss = train_linear(
        train_x, train_y, seed=args.seed, epochs=args.epochs, device=device,
    )
    time_x, time_y, _ = make_samples(train_episode_data, train_names, feature_key=False)
    time_model, time_mean, time_scale, time_loss = train_linear(
        time_x, time_y, seed=args.seed + 1, epochs=args.epochs, device=device,
    )

    unweighted_checkpoint = args.unweighted_checkpoint
    base_use_predictions = predict_uses(unweighted_checkpoint, validation_data, device)
    weighted_checkpoint = args.weighted_checkpoint
    weighted_use_predictions = predict_uses(weighted_checkpoint, validation_data, device)
    # The action head baseline is replayed from its own checkpoint, while the
    # new onset readout uses the frozen hidden states from the selected parent.
    report_episodes = {}
    for name, item in validation_episode_data.items():
        features = item["features"]
        frame_ids = item["frames"]
        onset_scores = binary_scores(onset_model, feature_mean, feature_scale, features, device)
        timing_values = np.asarray([[frame / 24.0] for frame in frame_ids], dtype=np.float32)
        timing_scores = binary_scores(time_model, time_mean, time_scale, timing_values, device)
        labels = item["onsets"]
        base_rows = base_use_predictions[name]
        weighted_rows = weighted_use_predictions[name]
        base_frames = np.asarray([row[0] for row in base_rows], dtype=np.int64)
        base_actions = np.asarray([row[1] for row in base_rows], dtype=bool)
        weighted_frames = np.asarray([row[0] for row in weighted_rows], dtype=np.int64)
        weighted_actions = np.asarray([row[1] for row in weighted_rows], dtype=bool)
        report_episodes[name] = {
            "usable_frames": len(frame_ids),
            "replay_frame_range_zero_based_inclusive": [int(frame_ids[0]), int(frame_ids[-1])],
            "labeled_press_onsets_zero_based": labels.tolist(),
            "onset_readout": score_onset_alerts(frame_ids, onset_scores, labels, args.threshold, args.horizon),
            "elapsed_time_baseline": score_onset_alerts(frame_ids, timing_scores, labels, args.threshold, args.horizon),
            "unweighted_action_head": {
                "event_score": score_onset_alerts(base_frames, base_actions.astype(np.float32), labels, 0.5, args.horizon),
                "predicted_use_rows": base_frames[base_actions].tolist(),
            },
            "use_weighted_action_head": {
                "event_score": score_onset_alerts(weighted_frames, weighted_actions.astype(np.float32), labels, 0.5, args.horizon),
                "predicted_use_rows": weighted_frames[weighted_actions].tolist(),
            },
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    readout_path = args.output_dir / "use_onset_readout.pt"
    torch.save({
        "schema": "shionn_use_onset_readout_v1",
        "parent_checkpoint_sha256": sha256(args.parent_checkpoint),
        "split_id": split.split_id,
        "split_sha256": split.digest,
        "horizon_frames": args.horizon,
        "threshold": args.threshold,
        "hidden_size": HIDDEN_SIZE,
        "mean": feature_mean,
        "scale": feature_scale,
        "readout": onset_model.cpu().state_dict(),
    }, readout_path)
    report = {
        "schema": "shionn_use_onset_readout_experiment_v1",
        "purpose": "Offline research-only auxiliary readout; not connected to live inference.",
        "data": {
            "split_id": split.split_id,
            "split_sha256": split.digest,
            "training_episode_count": len(train_names),
            "training_episodes": train_names,
            "validation_episodes": validation_names,
            "validation_is_development_screen_only": True,
            "eval01_excluded": True,
            "training_approval_verified": True,
            "training_press_onsets": int(sum(len(item["onsets"]) for item in train_episode_data.values())),
        },
        "method": {
            "parent_checkpoint": str(args.parent_checkpoint),
            "parent_checkpoint_sha256": sha256(args.parent_checkpoint),
            "architecture": parent.config["architecture"],
            "frozen_visual_encoder_and_gru": True,
            "readout": "single linear sigmoid head over frozen 256D recurrent state",
            "target": f"a demonstrated use press onset in the next 1..{args.horizon} frames",
            "future_actions_used_as_targets_only": True,
            "threshold_fixed_before_validation": args.threshold,
            "event_join_gap_frames": 0,
            "replay_start": "frame 0 for every episode; independent of demonstrated actions",
            "training_epochs": args.epochs,
            "seed": args.seed,
            "positive_class_weight": "negative_count / positive_count",
            "timing_baseline": "matched one-feature logistic readout over elapsed seconds from episode video frame 0; causal and does not use final episode length",
            "readout_checkpoint": str(readout_path),
            "readout_checkpoint_sha256": sha256(readout_path),
            "weighted_action_baseline": str(weighted_checkpoint),
            "weighted_action_baseline_sha256": sha256(weighted_checkpoint),
            "unweighted_action_baseline": str(unweighted_checkpoint),
            "unweighted_action_baseline_sha256": sha256(unweighted_checkpoint),
        },
        "training_fit": {
            "samples": int(len(train_y)),
            "upcoming_onset_positive_frames": int(train_y.sum()),
            "onset_readout_final_model_weighted_bce": train_loss,
            "timing_baseline_final_model_weighted_bce": time_loss,
        },
        "validation": report_episodes,
        "limitations": [
            "One teacher validation episode and two press onsets provide only a development screen.",
            "The parent recurrent representation was trained on the approved development train groups; no sealed or reserved data was used.",
            "A predicted onset is not evidence of a successful physical pickup or cube release.",
            "No model integration, controller action, promotion, or live gameplay was performed.",
        ],
    }
    report_path = args.output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-cache", type=Path, default=DEFAULT_BASE_CACHE)
    parser.add_argument("--extra-cache", type=Path, default=DEFAULT_EXTRA_CACHE)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--parent-checkpoint", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--unweighted-checkpoint", type=Path, default=DEFAULT_UNWEIGHTED)
    parser.add_argument("--weighted-checkpoint", type=Path, default=DEFAULT_WEIGHTED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.epochs < 1 or args.horizon < 1 or not 0 < args.threshold < 1:
        parser.error("epochs/horizon must be positive and threshold must be in (0,1)")
    report = evaluate(args)
    print(json.dumps({
        "report": str(args.output_dir / "report.json"),
        "training_episodes": report["data"]["training_episode_count"],
        "training_press_onsets": report["data"]["training_press_onsets"],
        "validation": report["validation"],
    }, indent=2))


if __name__ == "__main__":
    main()
