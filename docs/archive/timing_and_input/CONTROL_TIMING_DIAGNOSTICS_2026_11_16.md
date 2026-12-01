# Final control and timing diagnostic handoff — 2026-11-16

**November 17 update:** use the [self-paced calibration](SELF_PACED_TIMING_CALIBRATION_2026_11_17.md).
It replaces the timed instruction schedule and uses fresh paths automatically.

Current procedure, superseding the uninstrumented calibration command in the
alignment review. Offset 0 stays the compatibility default; +1 is an unverified
future-interval hypothesis. No labels, caches, splits or checkpoint formats changed.
No gameplay, recording, training or promotion was performed during preparation.

## Instrumentation verified offline

| Quantity | Logged measurement and limit |
|---|---|
| Input event | Optional diagnostic trace stores raw kernel sec/usec, device, event code/value and host handled_monotonic. Kernel clock is explicitly unspecified; never subtract it from Python monotonic time. Host handling is not hardware-contact time. |
| Mouse ownership | Trace records mouse events and accumulator-reset brackets under the existing mouse lock. Offline validator sums REL events between resets and compares reset values to the unchanged CSV. Absolute devices are explicitly warned rather than reconstructed incorrectly. |
| Keyboard ownership | Key events, held state, press latches and emitted snapshot labels use the existing key lock. Validator checks held OR pressed and CSV agreement, including released short taps. |
| Action snapshots | Existing CSV snapshot-start/finish brackets remain unchanged. Trace also covers setup/discard resets; only resets within the corresponding CSV brackets are joined. Mouse and keyboard are separate measurements. |
| Frame receipt | Existing frame ID, complete-pipe-frame receipt and sample times. Receipt is not exposure; upstream buffering remains unknown. |
| Live submission | Existing action_started/finished and frame/inference timestamps. Recorded replay uses the same apply_predicted_action -> Portal2Controller.apply_action path as autonomous inference. |

Trace is opt-in (`--input-timing-trace`), bounded to 100,000 events, memory-buffered
without disk writes inside input locks. Drop count/unfinished lifecycle is explicit.
A newly created sidecar initially says in_progress; orderly finalization closes it
even if cleanup raises. Late worker callbacks are harmless. Kernel timestamps,
handler times and snapshots remain separate fields. Added instrumentation can
perturb timing; it does not retroactively improve old recordings or establish
exact render exposure. Default recordings do not enable this trace.

Calibration trace/result paths must be distinct and new. Diagnostic episodes must
stay outside ordinary training roots. Trace markers pin final actions/metadata
hashes and episode path; analysis rejects mismatched sources. Diagnostic provenance
is human_timing_calibration / diagnostic_only / training_approved=false.

## 1. One short timing calibration

At the desktop, start Portal 2 yourself with console port8020 and close its console.
Use the project terminal and the previously verified local display values below.
The command explicitly reloads test1; `--map` alone does not load it. Timeout
suppression must be acknowledged, while the local recording limit stays20seconds.
If setup/capture fails, preserve the failure; do not bypass it to get a pass.

```bash
env XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 DISPLAY=:1 \
  .venv/bin/python record_recovery.py \
  --map dataset_test1 --load-map \
  --manual-focus --session-controls \
  --disable-chamber-timeout \
  --max-seconds 20 --fps 24 \
  --width 1920 --height 1080 --output DP-1 \
  --episodes-root model_attempts/control_timing_20261116/calibration \
  --input-timing-trace model_attempts/control_timing_20261116/input_trace_01.json \
  --result-file model_attempts/control_timing_20261116/timing_result_01.json
```

Focus the game; press P when prompted after the minimum wait. Count from STARTING
RECORDING: idle0–2s; small left mouse turn2–2.5s, then stop; idle until5s; small
right turn5–5.5s, then stop; idle until8s; W8–9s, release; idle until12s; one brief
W tap, release; idle until15s; W15–16s, release; idle until the20s limit. No other
keys, crouch, jumping or route solving. Approximate human cue times are fine:
actual handler events/reset brackets establish ownership. Cancel if blocked or
interrupted; report early terminal/capture errors. Allow1–2minutes with setup.
A local timeout is an expected diagnostic outcome, not a successful chamber run.

Use the printed episode folder as CALIBRATION_EPISODE (also in timing_result_01.json).
Offline checks do not access the game:

```bash
.venv/bin/python -m scripts.analysis.analyze_input_timing_trace \
  --trace model_attempts/control_timing_20261116/input_trace_01.json \
  --episode CALIBRATION_EPISODE \
  --output model_attempts/control_timing_20261116/ownership_review_01.json

.venv/bin/python -m scripts.analysis.action_alignment_audit \
  --episode CALIBRATION_EPISODE \
  --output-dir /tmp/shionn-calibration-timeline-01
```

Send timing_result_01.json and the printed episode path; source review covers the
trace, actions, video and both analysis reports. A retry uses new trace/result/
analysis filenames. No membership or training approval follows from capture validity.

## 2. One successful human source for expert replay

This is separate from the timing calibration. Verify the BSP path belongs to the
running game installation. The source command reloads the map, verifies camera
input, fingerprints pose/settings/map/checkpoint/sidecar and suppresses chamber
timeout. The checkpoint identifies mouse bins, not a neural replay policy.

```bash
env XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 DISPLAY=:1 \
  .venv/bin/python record_dataset.py \
  --oracle-source --map dataset_test1 \
  --episodes 1 --duration 30 --fps 24 \
  --width 1920 --height 1080 --output DP-1 \
  --no-launch \
  --oracle-checkpoint models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt \
  --oracle-map-file '/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/maps/dataset_test1.bsp' \
  --episodes-root model_attempts/expert_oracle_20261116/sources_pending
```

Leave controls untouched during preparation/ORACLE WAIT. Move only after ORACLE
GO, then complete the chamber normally through the exit within30seconds. No
crouch or pauses. Initial72idle frames are preserved. Review the successful source
before execution; an incomplete/invalid source is rejected. Allow1–2minutes.

## 3. Validate, then run the bounded raw/binned replay

EXPERT_EPISODE must contain oracle_source.json, metadata.json, actions.csv and
video.mp4, with goal_reached and valid completed capture. It is not the timing clip.
Read-only plan validates source hashes, video/CSV and expected profile:

```bash
.venv/bin/python run_expert_replay.py \
  --episode EXPERT_EPISODE \
  --recording-root model_attempts/expert_oracle_20261116/replays
```

After source review, the user executes the wrapper, not its individual child
commands. This preserves the persistent virtual mouse and raw-first gate:

```bash
env XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 DISPLAY=:1 \
  .venv/bin/python run_expert_replay.py \
  --episode EXPERT_EPISODE \
  --recording-root model_attempts/expert_oracle_20261116/replays \
  --execute
```

Hands off throughout. Esc/Ctrl+C is emergency stop. Raw and binned use24Hz,
independent reload/preflight/3ssettle, identical source binary actions and the
same production input path. Only dx/dy encode/decode differs. Binned runs only if
raw reaches the goal. At most two attempts, no automatic retries, source frames
plus12zero-action tail ticks; each timeout is source duration+1.5s. With a30second
source, allow2–4minutes including setup. Setup estimates are not hard whole-process
wall-clock bounds. Fresh session directories are exclusive; source/checkpoint roots
are protected and no checkpoint is written.

Analyze the raw log and, if present, the binned log in that order. Paths are in
session report.json and printed during the attempts. Omit binned if raw stopped:

```bash
.venv/bin/python -m scripts.analysis.analyze_expert_replay \
  --attempt RAW_JSONL_PATH \
  --attempt BINNED_JSONL_PATH \
  --output model_attempts/expert_oracle_20261116/replay_review_01.json
```

The paired report verifies matching source identity and associates each camera
query with its most recent source-action row. It reports wrapped pitch/yaw/roll
differences and Euclidean position distances between raw/binned measurements at
common source rows, alongside scheduling, capture and completion reports. Query
phase and response latency differ; this is coarse drift, requiring video review,
not exact simultaneous engine sampling or human-reference drift. The successful
human source has no per-frame engine pose trace; that limitation stays explicit.

## Predeclared pass, warning and failure criteria

These gates distinguish trustworthy measurement from learned capability. Review
thresholds below are engineering screens, not empirical navigation guarantees.

| Item | PASS | WARNING | FAILURE / unusable comparison |
|---|---|---|---|
| Event ownership | All matched reset/key snapshots agree with CSV; REL event sums and latch contract agree | Unknown initial window, ABS reconstruction unsupported, missing kernel timestamps/clock | Missing/ambiguous reset, mismatched sums/labels, dropped events, incomplete trace or invalid capture |
| Timing calibration | Ordered finite clocks and valid capture; intended isolated mouse/W transitions observed | Reused receipts or historical skips; fewer/mixed transitions; response lag varies; snapshot/submission delay >one24Hz tick (41.67ms) | Backward/nonfinite timestamps, frame/video/action mismatch, device/camera error; missing data cannot be repaired to pass |
| Replay start | Position <=0.5units and max wrapped orientation <=0.5degrees; settings/map/source match | Pose does not prove identical world state | Pose/settings/hash mismatch: no replay authorized |
| Replay schedule | No catch-up; absolute drift <=125ms | Drift >one tick but <=125ms needs review before quantization attribution | Catch-up interval <1/48s, drift >125ms, reset/source change, unapplied action/injection failure |
| Replay capture/focus | Verified focus, expected output/video, fresh measured frames | Unknown age/focus evidence, reuse/skips, camera query errors or no paired telemetry | Focus/input/capture guard failure; measured observation age <0/nonfinite/>250ms at submission; wrong/invalid media |
| Raw/binned drift | Comparable valid logs with synchronized video route review | Any sustained route divergence; peak wrapped angle >2degrees or position >8units is a predeclared review flag only | Drift alone is not a capture-invalid result; mismatched source/cohort makes paired attribution unusable |
| Completion | Raw goal_reached, then binned goal_reached | One pair supports only this trajectory; order/warm-state confounds remain | Valid raw noncompletion blocks quantization inference; valid binned noncompletion after raw success is a quantization hypothesis; setup failure is not a learning failure |

Ordinary demonstrations and expert sources still reject skipped-frame-ID gaps.
The November17 self-paced diagnostic has a separately logged, bounded exception
described in its updated procedure; it remains outside training.

A zero wrapper exit code can mean raw_did_not_reproduce, so read report.json and
outcomes. Analyzer 'pending_manual_capture_and_route_review' is not PASS. The
short tap/small mouse sweep thresholds are diagnostic, not target re-encoding.

## Decision and dependencies

1. Invalid trace/capture/reset/focus: repair that verified reliability issue first.
2. Valid raw replay fails: inspect first divergence and measure input gain,
   acceleration, scheduling or reset equivalence before changing mouse settings.
3. Raw succeeds, binned fails: prioritize a repeated/counterbalanced quantization
   confirmation; do not immediately change bin representatives or train.
4. Both succeed: control fidelity is supported for one route. Use timing evidence
   to decide whether a separately versioned target-alignment experiment is justified.
5. Timing alone shows only response lag or jitter: keep offset0; do not approve
   +1 training. Event ownership does not measure human observation/reaction or
   render exposure, and cannot by itself establish optimal predictive supervision.

Expected user effort: roughly5–10minutes after the game is available, with two
human clips and at most two hands-off replay attempts. The immediate action is
step1 only; review the calibration before requesting more diagnostics. No large
batch is needed. No GPU training is authorized. Persistent visual-goal work,
frozen splits and checkpoints remain intact. All coordinates/events are diagnostic
or evaluation information, never mandatory deployed-policy inputs.

## Offline validation result

PASS: **527 regression tests**,22.842seconds;82 focused workflow/trace/replay tests
also passed. Added tests cover REL event accumulation, released short taps,
bounded overflow, file preservation, trace/result alias rejection, cleanup errors,
CSV/trace ownership, invalid capture/outcome rejection and paired drift provenance.
Ruff F/I and git diff whitespace checks pass. Calibration argument validation and
four public CLI help checks ran without game/device access.

The ownership analyzer's status concerns snapshot/capture consistency, not whether
the prescribed human transitions were performed or whether clocks reveal exposure.
Video/transition review is still required. Live calibration/replay and material
learning impact remain UNKNOWN. Initial pose equality and one successful replay
cannot establish universal input reliability or generalization. No new training
run is proposed. The independent read-only review found and corrected invalid-
capture false passes, output-path aliasing and cleanup finalization gaps.
