"""Prepare a later neural readout comparison; deliberately has no execute option."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from experimental_mouse_decoder import load_candidate
from expert_action_replay import load_source
from models.imitation.visual_targets import sha256
from scripts.experiments.run_counterbalanced_replay import environment_versions, event_script_fingerprints


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--decoder-manifest", type=Path, required=True)
    parser.add_argument("--decoder-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    source = load_source(args.episode)
    o = source["metadata"]["oracle"]
    camera = o["capture"]
    _, identity = load_candidate(args.decoder_manifest, args.decoder_id, source)
    root = Path(__file__).resolve().parents[2]
    common = [
        sys.executable,
        str(root / "run_imitation.py"),
        "--checkpoint",
        o["checkpoint"],
        "--map",
        source["metadata"]["map"],
        "--port",
        str(o["port"]),
        "--fps",
        "24",
        "--model-fps",
        "24",
        "--width",
        str(camera["width"]),
        "--height",
        str(camera["height"]),
        "--output",
        camera["output"],
        "--max-seconds",
        "60",
        "--countdown",
        "3",
        "--post-preflight-settle",
        "3",
        "--keep-focused",
        "--hyprland-focus-guard",
        "--hyprland-confine-pointer",
        "--mouse-preflight",
        "--no-launch",
        "--record-video",
        "--log-actions",
        "--verify-start-source",
        source["directory"],
        "--input-ownership-guard",
    ]
    commands = []
    for index, condition in enumerate(
        ("baseline", "candidate", "candidate", "baseline"), 1
    ):
        command = common + [
            "--recording-dir",
            f"model_attempts/neural_decoder_pending_20261117/{index:02d}_{condition}",
        ]
        if condition == "candidate":
            command += [
                "--experimental-mouse-decoder-manifest",
                identity["manifest"],
                "--experimental-mouse-decoder-id",
                identity["candidate_id"],
            ]
        commands.append(
            {"condition": condition, "command": command, "shell": shlex.join(command)}
        )
    report = {
        "schema": "shionn_neural_decoder_comparison_preparation_v1",
        "status": "not_armed_pending_oracle_decoder_review",
        "checkpoint": o["checkpoint"],
        "checkpoint_sha256": o["checkpoint_sha256"],
        "source_manifest_sha256": source["manifest_sha256"],
        "candidate": identity,
        "network_weights_changed": False,
        "class_selection": "same argmax; only class-to-count reconstruction differs",
        "label_offset": 0,
        "map_role": "existing source chamber diagnostic; not unfamiliar-chamber generalization",
        "max_seconds_per_attempt": 60,
        "commands": commands,
        "environment_versions": environment_versions(),
        "installed_event_scripts": event_script_fingerprints(source),
        "code_sha256": {
            name: sha256(root / name)
            for name in (
                "run_imitation.py",
                "experimental_mouse_decoder.py",
                "models/imitation/inference.py",
                "models/imitation/network.py",
                "models/imitation/recurrent.py",
                "models/imitation/visual_goal.py",
                "models/imitation/checkpoint.py",
            )
        },
        "gates": [
            "Do not execute before reviewing the counterbalanced oracle experiment",
            "Recheck frozen code/source/candidate before any explicitly approved execution",
            "Require autonomous goal completion/progress/recovery metrics, not offline MAE",
            "Retain established test12 regression and validation-only test11 roles before promotion",
            "No training or deployed checkpoint/decoder promotion is authorized",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": report["status"],
                "commands": len(commands),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
