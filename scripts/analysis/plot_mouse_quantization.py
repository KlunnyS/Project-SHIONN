"""Standalone scientific plots; run with a Python environment containing matplotlib."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "shionn-quantization-matplotlib")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis-dir", type=Path, required=True)
    p.add_argument("--route-report", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    report = json.loads((args.analysis_dir / "report.json").read_text())
    route = json.loads(args.route_report.read_text())
    with (args.analysis_dir / "per_frame.csv").open() as h:
        rows = list(csv.DictReader(h))
    candidates = [
        "current",
        "signed_median",
        "balanced_magnitude_median",
        "train_mean",
        "balanced_mean",
        "bounded_mean25",
        "bounded_mean25_carry",
    ]
    labels = {
        "current": "Current pooled median",
        "signed_median": "TRAIN signed median",
        "balanced_magnitude_median": "Balanced magnitude median",
        "train_mean": "TRAIN mean",
        "balanced_mean": "Balanced mean",
        "bounded_mean25": "Bounded mean (25%)",
        "bounded_mean25_carry": "Bounded mean + fractional carry",
    }
    colors = dict(zip(candidates, plt.get_cmap("tab10").colors))
    data = {
        (name, axis): sorted(
            [r for r in rows if r["candidate"] == name and r["axis"] == axis],
            key=lambda r: int(r["frame"]),
        )
        for name in candidates
        for axis in ("dx", "dy")
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)

    def save(fig, name):
        fig.savefig(args.output_dir / (name + ".png"), dpi=160, bbox_inches="tight")
        fig.savefig(args.output_dir / (name + ".svg"), bbox_inches="tight")
        plt.close(fig)

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.2})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for col, axis in enumerate(("dx", "dy")):
        rows0 = data["current", axis]
        x = np.array([int(r["frame"]) for r in rows0]) / 24
        axes[0, col].plot(
            x,
            [float(r["raw"]) for r in rows0],
            color="black",
            label="Raw human counts",
            linewidth=1.2,
        )
        axes[0, col].step(
            x,
            [float(r["decoded"]) for r in rows0],
            where="post",
            color=colors["current"],
            alpha=0.8,
            label="Current decoded",
        )
        axes[0, col].set_title(axis.upper() + " per tick")
        axes[0, col].set_ylabel("Mouse counts / tick")
        axes[0, col].legend(fontsize=8)
        for name in candidates:
            axes[1, col].plot(
                x,
                [float(r["cumulative_error"]) for r in data[name, axis]],
                label=labels[name],
                color=colors[name],
            )
        axes[1, col].axhline(0, color="black", linewidth=0.7)
        axes[1, col].set_ylabel("Cumulative decoded − raw counts")
        axes[1, col].set_xlabel("Source time (s)")
    axes[1, 1].legend(fontsize=8, loc="upper left")
    fig.suptitle(
        "Frozen 320-frame source: count reconstruction, not measured camera drift"
    )
    fig.tight_layout()
    save(fig, "counts_and_cumulative_error")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for col, axis in enumerate(("dx", "dy")):
        baseline = report["candidate_metrics"]["current"]["axes"][axis]["by_bin"]
        positions = np.arange(len(baseline))
        bias = [
            r["mean_signed_error"] if r["mean_signed_error"] is not None else np.nan
            for r in baseline
        ]
        axes[0, col].bar(positions, bias, color=colors["current"])
        axes[0, col].axhline(0, color="black", linewidth=0.7)
        axes[0, col].set_title(axis.upper() + ": current signed error by encoded class")
        axes[0, col].set_xlabel(f"Class index (zero class = {len(baseline) // 2})")
        axes[0, col].set_ylabel("Mean decoded − raw counts")
        for i, r in enumerate(baseline):
            if r["rows"]:
                axes[0, col].annotate(
                    f"n={r['rows']}",
                    (i, bias[i]),
                    textcoords="offset points",
                    xytext=(0, 5 if bias[i] >= 0 else -12),
                    ha="center",
                    fontsize=7,
                )
        allerror = [
            float(r["signed_error"])
            for name in ("current", "signed_median", "train_mean")
            for r in data[name, axis]
        ]
        edges = np.linspace(min(allerror) - 0.5, max(allerror) + 0.5, 40)
        for name in ("current", "signed_median", "train_mean"):
            error = [float(r["signed_error"]) for r in data[name, axis]]
            axes[1, col].hist(
                error,
                bins=edges,
                histtype="step",
                linewidth=1.4,
                label=labels[name],
                color=colors[name],
            )
        axes[1, col].set_yscale("symlog", linthresh=1)
        axes[1, col].set_xlabel("Signed one-tick count error")
        axes[1, col].set_ylabel("Rows (symlog)")
        axes[1, col].legend(fontsize=8)
    fig.suptitle("Error distributions on the exposed source; empty classes have no bar")
    fig.tight_layout()
    save(fig, "error_distributions")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for row, axis in enumerate(("dx", "dy")):
        for col, (key, title) in enumerate(
            (
                ("mae", "Source MAE"),
                ("maximum_absolute_cumulative_error", "Source peak prefix error"),
                ("signed_sum_error", "Source final signed error"),
            )
        ):
            values = [
                report["candidate_metrics"][n]["axes"][axis]["overall"][key]
                for n in candidates
            ]
            axes[row, col].bar(
                np.arange(len(candidates)),
                values,
                color=[colors[n] for n in candidates],
            )
            axes[row, col].axhline(0, color="black", linewidth=0.7)
            axes[row, col].set_title(axis.upper() + " " + title)
            axes[row, col].set_xticks(
                np.arange(len(candidates)),
                [labels[n] for n in candidates],
                rotation=60,
                ha="right",
                fontsize=8,
            )
            axes[row, col].set_ylabel("Mouse counts")
    fig.suptitle(
        "No single metric dominates; TRAIN-only fitted candidates, unchanged source"
    )
    fig.tight_layout()
    save(fig, "candidate_tradeoffs")
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for name, color in (
        ("0_raw__0_binned", "tab:blue"),
        ("1_raw__1_binned", "tab:orange"),
        ("0_raw__1_raw", "tab:green"),
        ("0_binned__1_binned", "tab:red"),
    ):
        comparison = route["comparisons"][name]
        mid = comparison["midpoint"]["samples"]
        x = np.array([r["source_row"] for r in mid])
        seconds = x / 24
        for ax, key in zip(axes, ("position_distance", "wrapped_angle_difference")):
            center = np.array([r[key] for r in mid])
            sensitivity = []
            for phase in ("request", "midpoint", "reply"):
                samples = comparison[phase]["samples"]
                sensitivity.append(
                    np.interp(
                        x,
                        [r["source_row"] for r in samples],
                        [r[key] for r in samples],
                        left=np.nan,
                        right=np.nan,
                    )
                )
            values = np.asarray(sensitivity)
            lo = np.min(values, axis=0)
            hi = np.max(values, axis=0)
            ax.plot(seconds, center, label=name, color=color)
            ax.fill_between(seconds, lo, hi, color=color, alpha=0.15)
    axes[0].set_ylabel("Position difference (game units)")
    axes[1].set_ylabel("Max wrapped angle difference (degrees)")
    axes[1].set_xlabel("Source time (s)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.axvline(220 / 24, color="gray", linestyle=":")
        ax.axvline(290 / 24, color="gray", linestyle=":")
    fig.suptitle(
        "Historical raw-first replay drift; bands = query-phase sensitivity, not confidence intervals\nDashed source rows 220/290 mark approximate stair approach / exit-turn sections"
    )
    fig.tight_layout()
    save(fig, "route_divergence_sensitivity")
    if route.get("midpoint_trajectories"):
        fig, ax = plt.subplots(figsize=(9, 9))
        for name, points in route["midpoint_trajectories"].items():
            positions = np.asarray([p["position"] for p in points])
            ax.plot(
                positions[:, 0],
                positions[:, 1],
                color="tab:blue" if name.endswith("_raw") else "tab:orange",
                linestyle="-" if name.startswith("0_") else "--",
                label=name,
            )
        for goal in (route.get("exploratory_goal_bounds") or {}).get("goal_models", []):
            lower, upper = (
                goal.get("translated_model_min"),
                goal.get("translated_model_max"),
            )
            if lower is not None:
                from matplotlib.patches import Rectangle

                ax.add_patch(
                    Rectangle(
                        (lower[0], lower[1]),
                        upper[0] - lower[0],
                        upper[1] - lower[1],
                        facecolor="green",
                        alpha=0.15,
                        label="Goal model bounding box",
                    )
                )
        for name, position in route.get(
            "last_logged_positions_not_exact_touch_points", {}
        ).items():
            ax.scatter(
                position[0],
                position[1],
                color="tab:blue" if name.endswith("_raw") else "tab:orange",
                marker="x",
            )
        ax.set_aspect("equal")
        ax.set_xlabel("Engine X (game units)")
        ax.set_ylabel("Engine Y (game units)")
        ax.set_title(
            "Historical XY route projection; midpoint-time convention\nX markers are last telemetry, not exact terminal poses"
        )
        ax.legend()
        fig.tight_layout()
        save(fig, "route_xy_projection")
    print(
        json.dumps(
            {"output": str(args.output_dir), "figures": 5, "formats": ["png", "svg"]}
        )
    )


if __name__ == "__main__":
    main()
