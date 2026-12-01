"""Bounded TRAIN-only representative fitting and read-only oracle reconstruction."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experimental_mouse_decoder import SCHEMA, ExperimentalMouseDecoder, encode
from expert_action_replay import load_source
from models.imitation.dataset import BehaviorCloningDataset, discover_cached_episodes
from models.imitation.visual_targets import sha256

DEFAULT_CACHES = [
    Path("data/datasets/cached_frames"),
    Path("data/datasets/recovery_cached_frames"),
    Path("data/datasets/proactive_turn_cached_frames"),
]


def cohort(sidecar, caches, partition="train"):
    training = sidecar["config"]["training"]
    train = training["training_episodes"]
    validation = training["validation_episodes"]
    if partition not in ("train", "validation"):
        raise ValueError("Unsupported calibration partition")
    if len(train) != len(set(train)) or set(train) & set(validation):
        raise ValueError("Split overlap or duplicate membership")
    split_path = Path(training["split_manifest"])
    if sha256(split_path) != training["split_sha256"]:
        raise ValueError("Frozen split changed")
    split = json.loads(split_path.read_text())
    roles = (
        {e["id"]: e for e in split["episodes"]}
        if isinstance(split["episodes"], list)
        else split["episodes"]
    )
    available = {}
    for root in caches:
        for manifest in discover_cached_episodes(root):
            if manifest.name in available:
                raise ValueError("Duplicate cached episode identity")
            available[manifest.name] = manifest
    result = []
    total = 0
    trimmed = 0
    identities = []
    for name in train if partition == "train" else validation:
        if name not in available:
            raise ValueError("Missing TRAIN episode: " + name)
        m = available[name]
        role = roles[name]
        if isinstance(role, dict) and role.get("map") != m.map_name:
            raise ValueError("Frozen map identity mismatch")
        role = role.get("role", role.get("split")) if isinstance(role, dict) else role
        if role != partition or split["map_roles"].get(m.map_name) != partition:
            raise ValueError("Partition/provenance mismatch")
        actions = BehaviorCloningDataset._load_actions(m.actions_path, m.frame_count)
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite cached actions")
        first = BehaviorCloningDataset._first_action_frame(actions)
        values = np.asarray(actions[first:], dtype=np.float64).copy()
        total += len(actions)
        trimmed += first
        if total > 500000 or len(train) > 2000:
            raise ValueError("TRAIN diagnostic bound exceeded")
        result.append((name, m.map_name, values))
        identities.append(
            {
                "episode": name,
                "map": m.map_name,
                "actions_sha256": sha256(m.actions_path),
                "actions_path": str(m.actions_path.resolve()),
                "usable_rows": len(values),
                "trimmed": first,
            }
        )
        del actions
    return result, {
        "split_sha256": training["split_sha256"],
        "episodes": identities,
        "total_raw_rows": total,
        "leading_idle_trimmed": trimmed,
    }


def fit_tables(training, bins):
    values = np.concatenate([v[:, 8:10] for _, _, v in training])
    classes = encode(values, bins)
    map_sizes = {
        name: sum(len(v) for _, m, v in training if m == name)
        for name in {m for _, m, _ in training}
    }
    weights = np.concatenate(
        [np.full(len(v), 1 / map_sizes[m]) for _, m, v in training]
    )
    result = {}
    counts = {}
    for balanced in (False, True):
        table = {}
        for axis, name in enumerate(("dx", "dy")):
            reps = np.asarray(bins[name]["representatives"], dtype=float).copy()
            n = len(reps)
            counts[name] = np.bincount(classes[:, axis], minlength=n).tolist()
            for index in range(n):
                mask = classes[:, axis] == index
                if mask.any():
                    reps[index] = np.average(
                        values[mask, axis], weights=weights[mask] if balanced else None
                    )
            table[name] = reps.tolist()
        result["balanced_mean" if balanced else "train_mean"] = dict(
            mode="stateless", representatives=table
        )
    signed = {}
    balanced_median = {}
    for axis, name in enumerate(("dx", "dy")):
        baseline = np.asarray(bins[name]["representatives"], dtype=float)
        signed[name] = [
            float(np.median(values[classes[:, axis] == i, axis]))
            if np.any(classes[:, axis] == i)
            else float(baseline[i])
            for i in range(len(baseline))
        ]
        zero = len(bins[name]["magnitude_edges"]) + 1
        magnitudes = []
        for index in range(zero):
            mask = np.abs(classes[:, axis] - zero) == index + 1
            if not mask.any():
                magnitudes.append(float(baseline[zero + index + 1]))
                continue
            v = np.abs(values[mask, axis])
            w = weights[mask]
            order = np.argsort(v, kind="stable")
            magnitudes.append(
                float(
                    v[order][
                        np.searchsorted(np.cumsum(w[order]), w.sum() / 2, side="left")
                    ]
                )
            )
        balanced_median[name] = [-v for v in reversed(magnitudes)] + [0.0] + magnitudes
    result["signed_median"] = dict(mode="stateless", representatives=signed)
    result["balanced_magnitude_median"] = dict(
        mode="stateless", representatives=balanced_median
    )
    baseline = {name: bins[name]["representatives"] for name in ("dx", "dy")}
    result["current"] = dict(mode="stateless", representatives=baseline)
    bounded = {
        name: np.clip(
            result["train_mean"]["representatives"][name],
            np.asarray(baseline[name]) - np.abs(baseline[name]) * 0.25,
            np.asarray(baseline[name]) + np.abs(baseline[name]) * 0.25,
        ).tolist()
        for name in baseline
    }
    result["bounded_mean25"] = dict(mode="stateless", representatives=bounded)
    result["bounded_mean25_carry"] = dict(
        mode="fractional_carry", representatives=bounded
    )
    for name, candidate in result.items():
        candidate["live_replay_eligible"] = name not in ("train_mean", "balanced_mean")
    return result, counts


def axis_metrics(raw, decoded, mask=None):
    if mask is None:
        mask = np.ones(len(raw), bool)
    error = np.asarray(decoded) - np.asarray(raw)
    selected = error[mask]
    return {
        "rows": int(mask.sum()),
        "signed_sum_error": float(selected.sum()),
        "mean_signed_error": float(selected.mean()) if len(selected) else None,
        "mean_magnitude_error": float(
            (np.abs(np.asarray(decoded)[mask]) - np.abs(np.asarray(raw)[mask])).mean()
        )
        if mask.any()
        else None,
        "mae": float(np.abs(selected).mean()) if len(selected) else None,
        "rmse": float(np.sqrt(np.mean(selected**2))) if len(selected) else None,
        "maximum_absolute_error": float(np.max(np.abs(selected)))
        if len(selected)
        else None,
        "maximum_absolute_cumulative_error": float(
            np.max(np.abs(np.cumsum(np.where(mask, error, 0))))
        )
        if len(error)
        else 0.0,
        "introduced_zero_count": int(
            np.sum((np.asarray(raw) != 0) & (np.asarray(decoded) == 0) & mask)
        ),
        "movement_on_raw_zero_count": int(
            np.sum((np.asarray(raw) == 0) & (np.asarray(decoded) != 0) & mask)
        ),
    }


def large_motion_threshold(bins, axis):
    edges = bins[axis]["magnitude_edges"]
    return (
        edges[-2]
        if len(edges) >= 2
        else (
            edges[-1]
            if edges
            else max(1.0, max(map(abs, bins[axis]["representatives"])))
        )
    )


def reconstruction(values, bins, candidates, binary=None):
    classes = encode(values, bins)
    result = {}
    outputs = {}
    changed = np.zeros(len(values), bool)
    if len(values) > 1:
        changed[1:] = np.any(np.sign(values[1:]) != np.sign(values[:-1]), axis=1)
    if binary is not None and len(values) > 1:
        changed[1:] |= np.any(np.asarray(binary)[1:] != np.asarray(binary)[:-1], axis=1)
    class_change = np.zeros(len(values), bool)
    if len(values) > 1:
        class_change[1:] = np.any(classes[1:] != classes[:-1], axis=1)
    transition = changed.copy()
    transition[:-1] |= changed[1:]
    transition[1:] |= changed[:-1]
    for name, candidate in candidates.items():
        decoder = ExperimentalMouseDecoder(
            bins, candidate["representatives"], mode=candidate["mode"]
        )
        decoded, state = decoder.sequence(classes)
        outputs[name] = decoded
        metrics = {}
        for axis, key in enumerate(("dx", "dy")):
            threshold = large_motion_threshold(bins, key)
            small_magnitude_limit = (
                bins[key]["magnitude_edges"][0]
                if bins[key]["magnitude_edges"]
                else threshold
            )
            metrics[key] = {
                "overall": axis_metrics(values[:, axis], decoded[:, axis]),
                "nonzero_motion": axis_metrics(
                    values[:, axis], decoded[:, axis], values[:, axis] != 0
                ),
                "transition_neighborhood": axis_metrics(
                    values[:, axis], decoded[:, axis], transition
                ),
                "encoded_class_change": axis_metrics(
                    values[:, axis], decoded[:, axis], class_change
                ),
                "magnitude_groups": {
                    label: axis_metrics(values[:, axis], decoded[:, axis], mask)
                    for label, mask in (
                        ("zero", values[:, axis] == 0),
                        (
                            "small",
                            (np.abs(values[:, axis]) > 0)
                            & (
                                np.abs(values[:, axis])
                                <= small_magnitude_limit
                            ),
                        ),
                        (
                            "middle",
                            (np.abs(values[:, axis]) > small_magnitude_limit)
                            & (np.abs(values[:, axis]) < threshold),
                        ),
                        ("large", np.abs(values[:, axis]) >= threshold),
                    )
                },
                "large_motion": axis_metrics(
                    values[:, axis],
                    decoded[:, axis],
                    np.abs(values[:, axis]) >= threshold,
                ),
                "large_motion_threshold": threshold,
                "by_bin": [
                    {
                        "class": i,
                        "representative": candidate["representatives"][key][i],
                        **axis_metrics(
                            values[:, axis], decoded[:, axis], classes[:, axis] == i
                        ),
                    }
                    for i in range(len(candidate["representatives"][key]))
                ],
            }
        result[name] = {"axes": metrics, "residual": state}
    return result, classes, outputs


def turn_windows(values, bins, outputs):
    """Descriptive same-sign turn segments seeded by the frozen large-motion edge."""
    windows = []
    for axis, key in enumerate(("dx", "dy")):
        raw = values[:, axis]
        threshold = large_motion_threshold(bins, key)
        seeds = np.flatnonzero(np.abs(raw) >= threshold)
        groups = []
        for seed in seeds:
            if (
                not groups
                or seed - groups[-1][-1] > 3
                or np.sign(raw[seed]) != np.sign(raw[groups[-1][-1]])
            ):
                groups.append([])
            groups[-1].append(int(seed))
        spans = []
        for group in groups:
            start, end = group[0], group[-1]
            sign = np.sign(raw[start])
            while start > 0 and np.sign(raw[start - 1]) == sign:
                start -= 1
            while end + 1 < len(raw) and np.sign(raw[end + 1]) == sign:
                end += 1
            if (start, end) not in spans:
                spans.append((start, end))
        for start, end in spans:
            mask = (np.arange(len(raw)) >= start) & (np.arange(len(raw)) <= end)
            windows.append(
                {
                    "axis": key,
                    "first_row": start,
                    "last_row": end,
                    "large_motion_seed_threshold": threshold,
                    "raw_count_sum": float(raw[mask].sum()),
                    "raw_absolute_count_sum": float(np.abs(raw[mask]).sum()),
                    "candidates": {
                        name: axis_metrics(raw, decoded[:, axis], mask)
                        for name, decoded in outputs.items()
                    },
                }
            )
    return windows


def cohort_evaluation(training, bins, candidates):
    totals = {
        name: {
            axis: dict(
                rows=0,
                l1=0.0,
                squared=0.0,
                net=0.0,
                episode_absolute_net=0.0,
                maximum_prefix=0.0,
                introduced_zeros=0,
                zero_leaks=0,
            )
            for axis in ("dx", "dy")
        }
        for name in candidates
    }
    for _, _, v in training:
        raw = v[:, 8:10]
        classes = encode(raw, bins)
        for name, candidate in candidates.items():
            decoded, _ = ExperimentalMouseDecoder(
                bins, candidate["representatives"], mode=candidate["mode"]
            ).sequence(classes)
            for axis, key in enumerate(("dx", "dy")):
                error = decoded[:, axis] - raw[:, axis]
                t = totals[name][key]
                t["rows"] += len(raw)
                t["l1"] += float(np.abs(error).sum())
                t["squared"] += float((error**2).sum())
                t["net"] += float(error.sum())
                t["episode_absolute_net"] += abs(float(error.sum()))
                t["maximum_prefix"] = max(
                    t["maximum_prefix"],
                    float(np.max(np.abs(np.cumsum(error)))) if len(error) else 0.0,
                )
                t["introduced_zeros"] += int(
                    np.sum((raw[:, axis] != 0) & (decoded[:, axis] == 0))
                )
                t["zero_leaks"] += int(
                    np.sum((raw[:, axis] == 0) & (decoded[:, axis] != 0))
                )
    for candidate in totals.values():
        for axis in candidate.values():
            axis["mae"] = axis["l1"] / axis["rows"]
            axis["rmse"] = (axis["squared"] / axis["rows"]) ** 0.5
            axis["mean_absolute_episode_net"] = axis["episode_absolute_net"] / len(
                training
            )
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    source = load_source(args.episode)
    oracle = source["metadata"]["oracle"]
    if any(
        args.output_dir.resolve().is_relative_to(p.resolve())
        for p in (
            Path(source["directory"]),
            Path(oracle["checkpoint"]).parent,
            *DEFAULT_CACHES,
        )
    ):
        raise ValueError(
            "Keep diagnostic output outside source/checkpoint/cache inputs"
        )
    sidecar = json.loads(Path(oracle["checkpoint"]).with_suffix(".json").read_text())
    training, provenance = cohort(sidecar, DEFAULT_CACHES)
    candidates, counts = fit_tables(training, oracle["mouse_bins"])
    if counts != sidecar["config"]["target_processing"]["mouse_bin_counts"]:
        raise ValueError("TRAIN class counts do not reproduce frozen reference")
    if Path(source["directory"]).name in {name for name, _, _ in training}:
        raise ValueError("Oracle leaks into representative fitting")
    values = np.asarray(
        [[a["mouse_dx"], a["mouse_dy"]] for a in source["actions"]], dtype=float
    )
    validation, validation_provenance = cohort(sidecar, DEFAULT_CACHES, "validation")
    metrics, classes, outputs = reconstruction(
        values,
        oracle["mouse_bins"],
        candidates,
        np.asarray(
            [
                [
                    a[k]
                    for k in (
                        "move_w",
                        "move_a",
                        "move_s",
                        "move_d",
                        "jump",
                        "use",
                        "fire_left",
                        "fire_right",
                    )
                ]
                for a in source["actions"]
            ]
        ),
    )
    manifest = {
        "schema": SCHEMA,
        "fit_scope": "original_checkpoint_TRAIN_only",
        "training_approved": False,
        "reference_checkpoint_sha256": oracle["checkpoint_sha256"],
        "reference_sidecar_sha256": oracle["sidecar_sha256"],
        "reference_mouse_bins": oracle["mouse_bins"],
        "candidates": candidates,
        "fit_provenance": dict(
            provenance,
            source_code_sha256=sha256(Path(__file__)),
            numpy_version=np.__version__,
        ),
    }
    report = {
        "schema": "shionn_mouse_quantization_audit_v1",
        "source": source["directory"],
        "source_manifest_sha256": source["manifest_sha256"],
        "candidate_metrics": metrics,
        "turn_windows": turn_windows(values, oracle["mouse_bins"], outputs),
        "train_reconstruction_in_sample": cohort_evaluation(
            training, oracle["mouse_bins"], candidates
        ),
        "validation_reconstruction_exposed_descriptive": cohort_evaluation(
            validation, oracle["mouse_bins"], candidates
        ),
        "validation_provenance": validation_provenance,
        "counts_match_reference": True,
        "training_approved": False,
        "limits": [
            "TRAIN fit statistics are in-sample reconstruction, not neural-policy or navigation evaluation",
            "Oracle source is exposed diagnostic data, not an untouched holdout",
            "Fractional carry only corrects rounding of representative values, not missing raw-count information",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, obj in (("decoder_manifest.json", manifest), ("report.json", report)):
        (args.output_dir / name).write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n"
        )
    with (args.output_dir / "per_frame.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "frame",
                "axis",
                "raw",
                "bin",
                "candidate",
                "decoded",
                "signed_error",
                "absolute_error",
                "cumulative_error",
            ]
        )
        for name, decoded in outputs.items():
            cumulative = np.cumsum(decoded - values, axis=0)
            for i in range(len(values)):
                for axis, key in enumerate(("dx", "dy")):
                    error = decoded[i, axis] - values[i, axis]
                    writer.writerow(
                        [
                            i,
                            key,
                            values[i, axis],
                            classes[i, axis],
                            name,
                            int(decoded[i, axis]),
                            error,
                            abs(error),
                            cumulative[i, axis],
                        ]
                    )
    print(
        json.dumps(
            {
                "output": str(args.output_dir),
                "fit_episodes": len(training),
                "fit_rows": sum(len(v) for _, _, v in training),
            }
        )
    )


if __name__ == "__main__":
    main()
