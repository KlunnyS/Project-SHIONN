"""Decode saved, fingerprinted neural head probabilities; no network execution."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experimental_mouse_decoder import ExperimentalMouseDecoder
from models.imitation.visual_targets import sha256


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--reference-sidecar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    summary = json.loads(args.summary.read_text())
    sidecar = json.loads(args.reference_sidecar.read_text())
    if (
        summary["checkpoint_sha256"] != manifest["reference_checkpoint_sha256"]
        or sha256(args.reference_sidecar) != manifest["reference_sidecar_sha256"]
        or summary["action_decode"]["mouse"] != "binned_argmax"
    ):
        raise ValueError("Saved prediction reference/decoder mismatch")
    if args.comparison.stat().st_size > 200 * 1024 * 1024:
        raise ValueError("Prediction table exceeds bound")
    bins = manifest["reference_mouse_bins"]
    decoders = {
        k: ExperimentalMouseDecoder(bins, v["representatives"], mode=v["mode"])
        for k, v in manifest["candidates"].items()
    }
    totals = {
        k: {
            a: {"rows": 0, "l1": 0.0, "squared": 0.0, "zero_predictions": 0}
            for a in ("dx", "dy")
        }
        for k in decoders
    }
    seen = set()
    previous = None
    previous_index = None
    rows = 0
    with args.comparison.open() as handle:
        for row in csv.DictReader(handle):
            rows += 1
            if rows > 200000:
                raise ValueError("Prediction row bound exceeded")
            episode = row["episode"]
            index = int(row["frame_idx"])
            if episode != previous:
                if episode in seen:
                    raise ValueError("Interleaved/repeated episode")
                seen.add(episode)
                for decoder in decoders.values():
                    decoder.reset()
            elif index != previous_index + 1:
                raise ValueError("Nonconsecutive neural prediction rows")
            classes = []
            expected = []
            for axis, key in enumerate(("dx", "dy")):
                p = np.asarray(
                    json.loads(row[f"mouse_{key}_bin_probabilities"]), dtype=float
                )
                if (
                    p.shape != (len(bins[key]["representatives"]),)
                    or not np.isfinite(p).all()
                    or np.any(p < 0)
                    or not np.isclose(p.sum(), 1, atol=1e-5)
                ):
                    raise ValueError("Invalid saved class probabilities")
                cls = int(np.argmax(p))
                classes.append(cls)
                if int(np.rint(bins[key]["representatives"][cls])) != int(
                    row[f"predicted_mouse_{key}"]
                ):
                    raise ValueError("Saved class/decoded prediction mismatch")
                target = float(row[f"expected_mouse_{key}"])
                if not np.isfinite(target):
                    raise ValueError("Nonfinite expected action")
                expected.append(target)
            for name, decoder in decoders.items():
                values = decoder.step(classes)
                for axis, key in enumerate(("dx", "dy")):
                    error = values[axis] - expected[axis]
                    t = totals[name][key]
                    t["rows"] += 1
                    t["l1"] += abs(error)
                    t["squared"] += error**2
                    t["zero_predictions"] += values[axis] == 0
            previous = episode
            previous_index = index
    if seen != set(sidecar["config"]["training"]["validation_episodes"]):
        raise ValueError("Saved prediction cohort differs from frozen validation list")
    for candidate in totals.values():
        for t in candidate.values():
            t["mae"] = t["l1"] / t["rows"]
            t["rmse"] = (t["squared"] / t["rows"]) ** 0.5
    report = {
        "schema": "shionn_saved_head_decoder_compatibility_v1",
        "manifest_sha256": sha256(args.manifest),
        "comparison_sha256": sha256(args.comparison),
        "summary_sha256": sha256(args.summary),
        "episodes": len(seen),
        "rows": rows,
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "candidate_metrics": totals,
        "network_executed": False,
        "limits": [
            "Existing exposed validation predictions; not untouched data or gameplay improvement",
            "Class heads are held fixed; reconstruction from ideal expert classes is a separate question",
            "Mechanical same-shape compatibility is not behavioral compatibility or promotion",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"output": str(args.output), "rows": rows, "episodes": len(seen)}))


if __name__ == "__main__":
    main()
