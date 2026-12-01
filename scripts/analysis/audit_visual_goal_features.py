"""Bounded CPU-only crop feature stability diagnostic; no representation training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from models.imitation.visual_goal_dataset import (
    VisualGoalSequenceDataset,
    preprocess_goal_rgb,
)
from models.imitation.visual_goal_training import warm_start_visual_policy
from models.imitation.visual_targets import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, action="append", required=True)
    p.add_argument("--targets", type=Path, action="append", required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if len(args.annotations) != len(args.targets) or len(args.targets) > 4:
        raise ValueError("Use 1..4 matched ledger/descriptor sets")
    torch.set_num_threads(2)
    model, config = warm_start_visual_policy(args.source, device="cpu")
    model.train()
    if model.base.training:
        raise RuntimeError("Frozen trunk unexpectedly in train mode")
    features = []
    reports = []
    for annotation_path, target_path in zip(args.annotations, args.targets):
        manifest = json.loads(annotation_path.read_text())
        descriptors = json.loads(target_path.read_text())
        if len(reports) + len(descriptors) > 8:
            raise ValueError("At most eight crops per audit")
        data = VisualGoalSequenceDataset(manifest, descriptors)
        by_episode = {d["episode_id"]: d for d in descriptors}
        for episode, _, crop in data.episodes:
            descriptor = by_episode[episode["episode_id"]]
            bgr = cv2.imread(descriptor["crop_path"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            scale = 96 / max(h, w)
            resized = cv2.resize(
                rgb,
                (max(1, round(w * scale)), max(1, round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            letterbox = np.empty((96, 96, 3), np.uint8)
            letterbox[:] = rgb.mean((0, 1)).round().astype(np.uint8)
            rh, rw = resized.shape[:2]
            y, x = (96 - rh) // 2, (96 - rw) // 2
            letterbox[y : y + rh, x : x + rw] = resized
            tensor = torch.from_numpy(crop).unsqueeze(0).float() / 255.0
            alt = (
                torch.from_numpy(preprocess_goal_rgb(letterbox)).unsqueeze(0).float()
                / 255.0
            )
            with torch.no_grad():
                first = model.base.trunk(tensor.repeat(1, 4, 1, 1))
                repeated = model.base.trunk(tensor.repeat(1, 4, 1, 1))
                alternative = model.base.trunk(alt.repeat(1, 4, 1, 1))
                cosine = float(
                    torch.nn.functional.cosine_similarity(first, alternative).item()
                )
            features.append(first.squeeze(0))
            reports.append(
                {
                    "episode_id": episode["episode_id"],
                    "goal_id": episode["requested_goal_id"],
                    "crop_sha256": descriptor["crop_sha256"],
                    "identical_repeat_features": bool(torch.equal(first, repeated)),
                    "norm": float(first.norm()),
                    "resize_vs_letterbox_cosine": cosine,
                }
            )
    stacked = torch.stack(features)
    normalized = torch.nn.functional.normalize(stacked, dim=1)
    result = {
        "schema": "shionn_visual_goal_feature_audit_v1",
        "device": "cpu",
        "optimizer_updates": 0,
        "source_sha256": config["visual_goal"]["source_checkpoint_sha256"],
        "source_config_sha256": sha256(args.source.with_suffix(".json")),
        "targets": reports,
        "feature_cosine_matrix": (normalized @ normalized.T).tolist(),
        "limits": [
            "Features are pretrained scene-trunk outputs, not trained goal embeddings",
            "Letterbox is a diagnostic perturbation, not a selected replacement preprocessing mode",
            "Four exposed development crops cannot establish semantic matching or generalization",
            "Frozen determinism is an engineering property, not goal-following capability",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "targets": len(reports),
                "all_repeats_identical": all(
                    r["identical_repeat_features"] for r in reports
                ),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
