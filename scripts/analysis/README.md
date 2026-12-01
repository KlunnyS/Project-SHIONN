# Analysis utilities

Standalone offline analysis, audit, scoring, and plotting entry points live here. This includes dataset reporting, action-alignment auditing, and visual-goal counterfactual evaluation. Some tools write reports or plots; consult each tool's help and experiment guide before running it. From the repository root, invoke tools as modules:

```bash
.venv/bin/python -m scripts.analysis.analyze_expert_replay --help
```

Use `replay_cube_detector` to reproduce selected-frame cube detector outputs
from an existing video. It records checkpoint and video SHA-256 values and
does not modify footage or model weights:

```bash
.venv/bin/python -m scripts.analysis.replay_cube_detector VIDEO.mp4 \
  --checkpoint CHECKPOINT.pt --frame 48 --frame 72 --frame 96
```

Use `analyze_cube_detector_timeline` to replay the extent checkpoint on every
frame in the human layout audit. The output includes source/checkpoint hashes,
score runs, and per-frame outputs; it does not label detections or change the
checkpoint:

```bash
.venv/bin/python -m scripts.analysis.analyze_cube_detector_timeline \
  --output docs/experiments/cube_detection/cube_extent_full_timeline_20261128.json
```

Use `analyze_floor_button_timeline` to measure relaxed red-component candidate
density on every frame referenced by the human layout audit. The report is not
a labeled precision/recall score and does not modify the live detector:

```bash
.venv/bin/python -m scripts.analysis.analyze_floor_button_timeline \
  --output docs/experiments/cube_detection/button_timeline_full_20261128.json \
  --contact-sheet-dir /tmp/shionn-button-review
```

Use `replay_floor_button_timeline` to replay the deployed cue on the same clips.
It pins each video hash and reports per-frame detections for both fixed crop
settings. This is still a coverage screen without object-visibility labels:

```bash
.venv/bin/python -m scripts.analysis.replay_floor_button_timeline \
  --output docs/experiments/cube_detection/button_cue_full_timeline_20261128.json
```

Use `analyze_stationary_turn_coverage` to count held-still horizontal mouse
turns in the layout-validation action CSVs. The summary includes action-file
hashes and does not infer camera gain or change dataset membership:

```bash
.venv/bin/python -m scripts.analysis.analyze_stationary_turn_coverage \
  --output /tmp/shionn-stationary-turn-coverage.json
```

Use `analyze_visual_reacquisition` on one or more `run_imitation.py` attempt
logs to summarize contiguous cube and button memory-search intervals, cue-return
events, the first memory-visible cue tick, and whether movement/interaction
inputs stayed released during scans. It also warns when a memory-enabled run
lacks per-tick memory diagnostics or source fingerprints. These are controller
cue measurements, not ground-truth discovery labels; review the matching video
before scoring target identity or reacquisition.

```bash
.venv/bin/python -m scripts.analysis.analyze_visual_reacquisition \
  model_attempts/ATTEMPT/attempt.jsonl \
  --output /tmp/shionn-reacquisition-summary.json
```

Use `train_use_onset_readout` for the bounded offline experiment that predicts
a demonstrated `use` press 1–4 frames ahead from a frozen screenshot/GRU state.
It enforces the approved v2 split, fits only on train episodes, fixes the alert
threshold before validation, and replays every episode from video frame 0 so
demonstrated actions do not select recurrent reset or scored rows. It compares
a causal elapsed-time baseline with both existing action heads. The validation
episode is a reused development screen only. The readout is saved separately
and is not wired into live policy inference:

```bash
.venv/bin/python -m scripts.analysis.train_use_onset_readout \
  --output-dir model_attempts/puzzle_use_onset_probe_20261129
```

Experiment drivers and live gameplay runners are grouped separately.
