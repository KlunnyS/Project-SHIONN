"""Development-only, CPU, crop-conditioned imitation of horizontal carry control."""

import argparse
from collections import deque
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from models.imitation.preprocess import preprocess_bgr_frame
from models.imitation.puzzle_landmarks import observe_floor_button
from models.imitation.recurrent import RECURRENT_ARCHITECTURE_VERSION, RecurrentBinnedPolicy
from models.imitation.visual_goal_dataset import preprocess_goal_rgb
from scripts.diagnostics.index_puzzle_teacher import fingerprint, verified_video_frames

MAX_CARRY_FRAMES = 128
CLASSES = ("left", "wait", "right")


def load_backbone(checkpoint):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["config"]["architecture"] != RECURRENT_ARCHITECTURE_VERSION:
        raise ValueError("Expected an existing plain recurrent action checkpoint")
    state = data["model_state_dict"]
    dx, hidden = state["mouse_dx_head.weight"].shape
    dy = state["mouse_dy_head.weight"].shape[0]
    model = RecurrentBinnedPolicy(dx, dy, hidden, feature_gate=any(
        key.startswith("feature_gate.") for key in state
    ))
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def load_correction(source):
    metadata_path = source / "metadata.json"
    actions_path = source / "actions.csv"
    video_path = source / "video.mp4"
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get("capture_valid") is not True or metadata.get("capture_outcome") != "goal_reached"
            or metadata.get("map") != "shionn_cube_button_v1"):
        raise ValueError("Expected a complete, valid corrective carry recording")
    with actions_path.open() as handle:
        actions = list(csv.DictReader(handle))
    if (not actions or verified_video_frames(video_path) != len(actions)
            or any(int(row["frame_idx"]) != i for i, row in enumerate(actions))):
        raise ValueError("Human video and actions do not align")
    picked_up = [row["received_monotonic"] for row in metadata["puzzle_events"]
                 if row["milestone"] == "cube_picked_up"]
    if len(picked_up) != 1:
        raise ValueError("Correction pilot expects one pickup")
    pickup = min(range(len(actions)), key=lambda i: abs(
        float(actions[i]["frame_sampled_monotonic"]) - picked_up[0]
    ))
    release = next((i for i in range(pickup + 1, len(actions))
                    if actions[i]["use"] == "1" and actions[i - 1]["use"] == "0"), None)
    if release is None or not 0 < release - pickup <= 256:
        raise ValueError("Correction has no bounded carry interval before release")
    return {
        "source": str(source.resolve()), "video": "video.mp4",
        "video_sha256": fingerprint(video_path),
        "annotation_files": {path.name: fingerprint(path) for path in (metadata_path, actions_path)},
        "carry": [{"frame_index": i, "action": {"mouse_dx": int(actions[i]["mouse_dx"])}}
                  for i in range(pickup, release)],
    }


@torch.no_grad()
def extract_clip(row, backbone, carry_y_max=.75):
    source = Path(row["source"])
    video_path = source / row["video"]
    annotations = row.get("annotation_files") or {"attempt.jsonl": row.get("log_sha256")}
    if fingerprint(video_path) != row["video_sha256"] or any(
        fingerprint(source / name) != digest for name, digest in annotations.items()
    ):
        raise ValueError(f"Changed source in {source}")
    labels = row["carry"] if row.get("annotation_files") else row["carry"][:MAX_CARRY_FRAMES]
    if not labels:
        raise ValueError(f"Empty carry in {source}")
    first = labels[0]["frame_index"]
    if [item["frame_index"] for item in labels] != list(range(first, first + len(labels))):
        raise ValueError(f"Noncontiguous carry labels in {source}")
    camera = cv2.VideoCapture(str(video_path))
    history = deque(maxlen=4)
    images, cues, teacher, color, eligible = [], [], [], [], []
    try:
        start = max(1, first - 3)
        camera.set(cv2.CAP_PROP_POS_FRAMES, start)
        for index in range(start, first + len(labels)):
            ok, frame = camera.read()
            if not ok:
                raise ValueError(f"Missing observation {index} in {source}")
            history.append(preprocess_bgr_frame(frame))
            if index < first:
                continue
            stack = [history[0]] * (4 - len(history)) + list(history)
            images.append(np.concatenate(stack, axis=2).transpose(2, 0, 1))
            button = observe_floor_button(frame, include_high=True)
            action = labels[index - first]["action"]
            valid = bool(button and button.area >= 150 and 0.53 <= button.y < carry_y_max)
            cues.append((button.x - .5, button.y - .5, button.width, button.confidence, 1.)
                        if button else (0., 0., 0., 0., 0.))
            teacher.append(int(np.sign(action.get("mouse_dx", 0))) + 1)
            # Image-derived comparison for ordinary carry. The view screen
            # excludes near-placement and search/interaction supervision.
            error = button.x - (.64 if button.x >= .5 else .36) if button else 0.
            color.append(int(np.sign(error)) + 1 if abs(error) > .055 else 1)
            eligible.append(valid)
    finally:
        camera.release()
    inputs = torch.from_numpy(np.stack(images))
    visual = torch.cat([backbone.feature_gate(backbone.trunk(batch.float().div(255)))
                        for batch in inputs.split(8)])
    recurrent, _ = backbone.memory(visual[None])
    observations = torch.tensor(cues)
    past = [observations[(torch.arange(len(observations)) - lag).clamp_min(0)] for lag in (3, 2, 1, 0)]
    history_features = torch.cat(past, dim=1)
    return {
        "name": source.name,
        "features": history_features,
        "recurrent_features": recurrent[0],
        "teacher": torch.tensor(teacher),
        "color": torch.tensor(color),
        "eligible": torch.tensor(eligible, dtype=torch.bool),
    }


def metrics(teacher, predicted):
    matrix = torch.bincount(teacher * 3 + predicted, minlength=9).reshape(3, 3)
    per_class = {}
    for index, name in enumerate(CLASSES):
        support, predictions = int(matrix[index].sum()), int(matrix[:, index].sum())
        correct = int(matrix[index, index])
        per_class[name] = {
            "support": support, "predictions": predictions,
            "precision": correct / predictions if predictions else None,
            "recall": correct / support if support else None,
        }
    return {
        "samples": len(teacher),
        "agreement": float(matrix.trace()) / len(teacher),
        "class_order": CLASSES,
        "confusion_teacher_rows": matrix.tolist(),
        "per_class": per_class,
        "wrong_way_turns": int(matrix[0, 2] + matrix[2, 0]),
        "turns_on_teacher_neutral": int(matrix[1, 0] + matrix[1, 2]),
    }


def fit_readout(features, teacher, balanced):
    torch.manual_seed(0)
    counts = teacher.bincount(minlength=3).float()
    weights = counts.clamp_min(1).reciprocal() if balanced else None
    head = nn.Sequential(nn.Linear(features.shape[1], 32), nn.Tanh(), nn.Linear(32, 3))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.001)
    for _ in range(100):
        batch = torch.randint(len(teacher), (32,))
        loss = nn.functional.cross_entropy(head(features[batch]), teacher[batch], weight=weights)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return head



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher_index", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("goal_crop", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--correction", type=Path, help="Human development clip added only to fitting")
    parser.add_argument("--correction-evaluation", type=Path,
                        help="Separate corrective session used exclusively for evaluation")
    parser.add_argument("--carry-y-max", type=float, choices=(.75, .86), default=.75,
                        help="Offline view window upper bound for early or mid carry")
    args = parser.parse_args()
    if args.correction_evaluation and not args.correction:
        parser.error("--correction-evaluation requires a development --correction")
    evaluation_row = load_correction(args.correction_evaluation) if args.correction_evaluation else None
    correction_row = load_correction(args.correction) if args.correction else None
    if evaluation_row and (
        args.correction_evaluation.resolve().parents[1] == args.correction.resolve().parents[1]
        or evaluation_row["video_sha256"] == correction_row["video_sha256"]
    ):
        parser.error("Correction fitting and evaluation require different sessions and videos")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    backbone = load_backbone(args.checkpoint)
    crop = cv2.imread(str(args.goal_crop))
    if crop is None:
        raise ValueError("Goal crop could not be read")
    rgb = preprocess_goal_rgb(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        goal = backbone.trunk(torch.from_numpy(rgb)[None].float().div(255).repeat(1, 4, 1, 1))[0]
    rows = [json.loads(line) for line in args.teacher_index.read_text().splitlines()]
    fit, compare = [], []
    video_hashes = set()
    for row in rows:
        if row.get("status") != "review_ready":
            continue
        if row["video_sha256"] in video_hashes:
            raise ValueError("Duplicate teacher source video")
        video_hashes.add(row["video_sha256"])
        target = fit if row["outcome"] == "full_solve" else compare
        item = extract_clip(row, backbone, args.carry_y_max)
        item["recurrent_features"] = torch.cat((
            item["features"], item["recurrent_features"], goal.expand(len(item["features"]), -1)
        ), dim=1)
        if item["eligible"].any():
            target.append(item)
    if not fit or not compare:
        raise ValueError("Need full-solve and placement comparison examples")
    correction = None
    if correction_row is not None:
        row = correction_row
        if row["video_sha256"] in video_hashes:
            raise ValueError("Correction footage overlaps the teacher index")
        correction = extract_clip(row, backbone, args.carry_y_max)
        if not correction["eligible"].any():
            raise ValueError("Correction contains no eligible steering views")
        correction["recurrent_features"] = torch.cat((
            correction["features"], correction["recurrent_features"],
            goal.expand(len(correction["features"]), -1),
        ), dim=1)
    variants = {"historical": fit}
    if correction is not None:
        variants["with_correction"] = fit + [correction]
    heads = {}
    class_counts = {}
    for variant, items in variants.items():
        teacher = torch.cat([clip["teacher"][clip["eligible"]] for clip in items])
        class_counts[variant] = dict(zip(CLASSES, teacher.bincount(minlength=3).tolist()))
        for family, key in (("bearing_history", "features"), ("recurrent", "recurrent_features")):
            features = torch.cat([clip[key][clip["eligible"]] for clip in items])
            for balanced in (False, True):
                weight = "balanced" if balanced else "unweighted"
                heads[f"{variant}_{family}_{weight}"] = (key, fit_readout(features, teacher, balanced))
    report = {
        "scope": "historical_development_only",
        "carry_y_max": args.carry_y_max,
        "checkpoint_sha256": fingerprint(args.checkpoint),
        "goal_crop_sha256": fingerprint(args.goal_crop),
        "teacher_index_sha256": fingerprint(args.teacher_index),
        "fit_action_counts": class_counts,
        "fit_clips": [clip["name"] for clip in fit],
        "comparison": {},
    }
    if correction is not None:
        mask = correction["eligible"]
        want = correction["teacher"][mask]
        report["correction_fit_diagnostic"] = {"video_sha256": row["video_sha256"], "models": {}}
        with torch.no_grad():
            for name, (key, head) in heads.items():
                report["correction_fit_diagnostic"]["models"][name] = metrics(
                    want, head(correction[key][mask]).argmax(dim=1)
                )
    predictions = {name: [] for name in (*heads, "bearing_rule")}
    expected = []
    for clip in compare:
        mask = clip["eligible"]
        want = clip["teacher"][mask]
        with torch.no_grad():
            guesses = {name: head(clip[key][mask]).argmax(dim=1) for name, (key, head) in heads.items()}
        guesses["bearing_rule"] = clip["color"][mask]
        report["comparison"][clip["name"]] = {
            "guarded_out": int((~mask).sum()),
            **{name: metrics(want, got) for name, got in guesses.items()},
        }
        expected.append(want)
        for name, got in guesses.items():
            predictions[name].append(got)
    expected = torch.cat(expected)
    report["aggregate"] = {name: metrics(expected, torch.cat(items)) for name, items in predictions.items()}
    if evaluation_row:
        if evaluation_row["video_sha256"] in video_hashes:
            raise ValueError("Correction evaluation overlaps the teacher index")
        evaluation = extract_clip(evaluation_row, backbone, args.carry_y_max)
        mask = evaluation["eligible"]
        if not mask.any():
            raise ValueError("Correction evaluation contains no eligible steering views")
        evaluation["recurrent_features"] = torch.cat((
            evaluation["features"], evaluation["recurrent_features"],
            goal.expand(len(evaluation["features"]), -1),
        ), dim=1)
        want = evaluation["teacher"][mask]
        with torch.no_grad():
            report["separate_correction_session"] = {
                "video_sha256": evaluation_row["video_sha256"],
                "models": {
                    name: metrics(want, head(evaluation[key][mask]).argmax(dim=1))
                    for name, (key, head) in heads.items()
                },
                "bearing_rule": metrics(want, evaluation["color"][mask]),
            }
    with args.report.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
