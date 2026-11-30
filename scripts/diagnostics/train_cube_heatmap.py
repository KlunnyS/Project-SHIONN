"""Train and evaluate the bounded, session-separated cube detector pilot."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time

import cv2
import torch
from torch.nn import functional as F

from models.imitation.cube_heatmap import CubeHeatmap, ExtentCubeHeatmap, IMAGE_SIZE, STRIDE, screenshot_tensor


def load_frames(path):
    manifest = json.loads(path.read_text())
    width, height = manifest["annotation_size"]
    rows = []
    for session, group in manifest["sessions"].items():
        if group["role"] not in ("train", "evaluation"):
            raise ValueError(f"Unknown recording role for {session}")
        directory = Path("model_attempts") / session
        for clip, notes in group["clips"].items():
            video = directory / clip if clip.endswith(".mp4") else (
                directory / "goal_reached" / f"episode_20261121_{clip}" / "video.mp4"
            )
            capture = cv2.VideoCapture(str(video))
            try:
                for index, x, y, kind, *extent in notes:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    ok, image = capture.read()
                    if not ok:
                        raise ValueError(f"Cannot decode {video} frame {index}")
                    center = None if x is None else (x / width, y / height)
                    box = tuple(value / size for value, size in zip(
                        extent[0], (width, height, width, height), strict=True
                    )) if extent else None
                    rows.append((group["role"], session, clip, index, kind, box, center, image))
            finally:
                capture.release()
    return rows


def fit(model, rows, steps):
    images = torch.stack([screenshot_tensor(row[-1]) for row in rows])
    w, h = (dimension // STRIDE for dimension in IMAGE_SIZE)
    targets = torch.zeros(len(rows), h, w, dtype=torch.bool)
    widths = torch.zeros_like(targets, dtype=torch.float32)
    for target, width, row in zip(targets, widths, rows, strict=True):
        if row[-2] is not None:
            box, center = row[-3:-1]
            if isinstance(model, ExtentCubeHeatmap) and box is not None:
                x1, y1, x2, y2 = box
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
            x, y = [round(position * size) for position, size in zip(center, (w, h))]
            target[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
            if box is not None:
                width[target] = box[2] - box[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    for step in range(steps):
        indices = torch.randint(len(rows), (4,))
        batch, mask, extent = images[indices], targets[indices], widths[indices]
        if bool(torch.randint(2, ())):
            batch, mask, extent = batch.flip(-1), mask.flip(-1), extent.flip(-1)
        extent_loss = 0
        if isinstance(model, ExtentCubeHeatmap):
            logits, estimates = model.maps(batch)
            selected = extent > 0
            extent_loss = F.smooth_l1_loss(
                estimates[selected].sigmoid(), extent[selected], reduction="sum"
            ) / selected.sum().clamp_min(1)
        else:
            logits = model(batch)
        # Establish foreground contrast before mining confusing background.
        positive_logits = logits[mask]
        positive = (F.softplus(-positive_logits) * positive_logits.neg().sigmoid().square()).sum()
        positive = positive / mask.sum().clamp_min(1)
        background = logits[~mask]
        negative = 5 * (F.softplus(background) * background.sigmoid().square()).mean()
        if step >= steps // 2:
            hard_background = logits.masked_fill(mask, -torch.inf).flatten(1).topk(32).values
            negative = negative + 0.15 * F.softplus(hard_background).mean()
        optimizer.zero_grad()
        (positive + negative + extent_loss).backward()
        optimizer.step()


def evaluate(model, rows, threshold):
    groups = defaultdict(list)
    for _, session, clip, frame, kind, _box, center, screenshot in rows:
        start = time.perf_counter()
        confidence, x, _ = model.locate(screenshot)
        ms = (time.perf_counter() - start) * 1000
        detected = confidence >= threshold
        raw_error = None if center is None else abs(x - center[0]) * IMAGE_SIZE[0]
        error = raw_error if detected else None
        result = dict(
            clip=clip, frame=frame, kind=kind, visible=center is not None,
            detected=detected, confidence=round(confidence, 4),
            predicted_x_px=round(x * IMAGE_SIZE[0], 2),
            raw_bearing_error_px=None if raw_error is None else round(raw_error, 2),
            bearing_error_px=None if error is None else round(error, 2), latency_ms=round(ms, 2),
        )
        groups[session].append(result)
    return dict(groups)


def summarize(rows):
    errors = [row["bearing_error_px"] for row in rows if row["bearing_error_px"] is not None]
    latency = sorted(row["latency_ms"] for row in rows)
    return {
        "visible": sum(row["visible"] for row in rows),
        "detected_visible": len(errors),
        "correct_bearing_16px": sum(error <= 16 for error in errors),
        "absent": sum(not row["visible"] for row in rows),
        "false_positives": sum(not row["visible"] and row["detected"] for row in rows),
        "median_bearing_error_px": statistics.median(errors) if errors else None,
        "median_latency_ms": statistics.median(latency),
        "p95_latency_ms": statistics.quantiles(latency, n=20, method="inclusive")[18]
        if len(latency) > 1 else latency[0],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=Path("docs/experiments/cube_detection/annotations.json"))
    parser.add_argument("--extent", action="store_true")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    rows = load_frames(args.annotations)
    model = ExtentCubeHeatmap() if args.extent else CubeHeatmap()
    fit(model, [r for r in rows if r[0] == "train"], args.steps)
    model.eval()
    threshold = 0.5
    report = evaluate(model, [r for r in rows if r[0] == "evaluation"], threshold)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    by_kind = defaultdict(list)
    for results in report.values():
        for result in results:
            by_kind[result["kind"]].append(result)
    summary = {
        "session": {session: summarize(results) for session, results in report.items()},
        "view": {kind: summarize(results) for kind, results in by_kind.items()},
    }
    print(json.dumps(summary, indent=2))
    torch.save({
        "model": model.state_dict(), "threshold": threshold, "extent": args.extent,
        "annotation_sha256": hashlib.sha256(args.annotations.read_bytes()).hexdigest(),
    }, args.output / "pilot.pt")


if __name__ == "__main__":
    main()
