# Expert replay: desktop handoff — 2026-11-16

Current executable handoff: [control and timing diagnostics](CONTROL_TIMING_DIAGNOSTICS_2026_11_16.md).
It includes instrumented calibration, gated replay and explicit evidence criteria.

Status: offline preparation complete; no qualifying live evidence yet. This is an
input/reset diagnostic, not training, a policy score or dataset promotion.
The incomplete audit fragment is unavailable; no missing requirements are inferred.

## What runs and what stays fixed

`run_expert_replay.py` validates one source, then plans two invocations of
`run_imitation.py`. `--execute` runs them through one persistent virtual mouse.
`ExpertReplay.predict_with_diagnostics` supplies recorded labels instead of neural
predictions. Both reach `apply_predicted_action` -> `Portal2Controller.apply_action`
in wrapper.py: the same keyboard transition and relative-mouse submission path
used by autonomous inference. The old interpolating CSV playback is not used.

Raw preserves all ten source action values. Binned preserves all eight binary
values and replaces only mouse dx/dy with source-checkpoint bin encode/decode.
Both have 24 Hz capture/action rate, explicit source geometry/output, independent
map reload/preflight, three-second settling, focus/confinement, no mouse cap or
threshold override, no launch and a half-second zero-action release tail.
The checkpoint and sidecar identify the codec only; neural weights are not run,
written or promoted. The source map/settings/checkpoint/media hashes are checked.
Raw must reach the exit before the wrapper permits binned replay.

## Exact first user action

At the home desktop, open Portal 2 with console port 8020, in the normal Hyprland
session. Verify the installed `dataset_test1.bsp` path below belongs to that game
installation. Use a desktop terminal in the project directory. The display values
below are the previously verified local values; if the session changed, use its
actual values. A failed capture/preflight is a setup failure, not learning evidence.

Run ONE source recording:

```bash
env XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 DISPLAY=:1 \
  .venv/bin/python record_dataset.py \
  --oracle-source \
  --map dataset_test1 \
  --episodes 1 \
  --duration 30 \
  --fps 24 \
  --width 1920 --height 1080 \
  --output DP-1 \
  --no-launch \
  --oracle-checkpoint models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt \
  --oracle-map-file '/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/maps/dataset_test1.bsp' \
  --episodes-root model_attempts/expert_oracle_20261116/sources_pending
```

Leave controls untouched during preparation and **ORACLE WAIT**. Only after
**ORACLE GO**, walk the normal route all the way through the exit. Do not pause,
crouch or manually rescue replay. K/Ctrl+C cancels recording; failed/partial data
is retained but rejected as a replay source. Initial 72 idle frames are required;
they are not trimmed. Recording is one attempt, at most 30 seconds of episode
capture, plus setup/map loading (normally roughly 1–2 minutes total).

**Send the printed episode directory and outcome for source review.** Do not
request a batch or infer success from creation of a folder. A valid source must
show the intended route/exit, valid complete capture and no unintended inputs.

## After source review: plan, then execute

Replace EPISODE_PATH with that complete episode directory, including its outcome
folder. Expected contents: metadata.json, actions.csv, video.mp4, oracle_source.json.
Legacy clips without the oracle manifest/pose/settings are deliberately rejected.

Read-only validation/command planning (no input device or game access):

```bash
.venv/bin/python run_expert_replay.py \
  --episode EPISODE_PATH \
  --recording-root model_attempts/expert_oracle_20261116/replays
```

The plan prints source hash, frame count, per-attempt action-time bound, output
session and exact raw/binned commands. Do not run those printed child commands
independently: the wrapper preserves the persistent mouse and raw-first gate.
After source review, user-run execution is:

```bash
env XDG_RUNTIME_DIR=/run/user/1000 WAYLAND_DISPLAY=wayland-1 DISPLAY=:1 \
  .venv/bin/python run_expert_replay.py \
  --episode EPISODE_PATH \
  --recording-root model_attempts/expert_oracle_20261116/replays \
  --execute
```

Leave all controls untouched. Esc/Ctrl+C is emergency stop. Each attempt submits
at most source frames plus 12 release ticks; the runner timeout is source duration
plus 1.5 seconds. For a 30-second source the two action phases total at most about
63 seconds; allow roughly 2–4 minutes with two map/preflight/setup cycles. These
are bounded attempt durations and nominal setup estimates, not a hard whole-process
wall-clock guarantee. No automatic repetitions or failure retries are performed.

## Validity gates and recorded comparisons

| Measure | Rule / interpretation |
|---|---|
| Initial position | Engine getpos Euclidean distance <= 0.5 game units; otherwise no replay. |
| Initial orientation | Maximum wrapped pitch/yaw/roll error <= 0.5 degrees; settled pose also checked. |
| Settings/state | Same map hash, sensitivity, m_yaw, m_pitch, m_rawinput and output geometry. Static test1 only; pose is not full world-state restoration. |
| Source capture | Explicit capture_valid=true, capture_status=complete, goal_reached, no failure reason; media/CSV count agreement, ordered finite timestamps, no discard/crouch, valid idle prefix and subsequent actions. |
| Scheduling | No catch-up interval below 1/48 s; absolute schedule drift <=125 ms. Source cadence is checked independently. |
| Replay capture | No startup capture/preflight/focus/injection failure; inspect video for game-only view and correct output. Reporter rejects measured negative/nonfinite/>250 ms observation age at submission; missing age is unknown. Reuse/skips are reported for review rather than assumed corrupt. |
| Camera | Record engine yaw/pitch windows versus submitted dx/dy, with response errors retained. Ratios are coarse proxies; they cannot isolate hardware acceleration, per-pulse gain or exact exposure latency. |
| Position/route | Compare available raw/binned position samples and synchronized videos at matched source ticks; identify first visible divergence. Human per-frame engine positions are unavailable, so do not claim exact human route drift. |
| Completion | Only goal_reached is reproduction. expert_replay_exhausted means no terminal before source+release end. episode_failed, timeout and interruption are separate outcomes. |

Report source capture errors, pose/settings mismatch, stale capture, missing
focus, injection failure or timing guard as invalid/unknown diagnostic evidence;
do not classify these as mouse-quantization or policy failures. Replay video is
not new human expert training data. Inspect terminal logs and report.json even
when the wrapper exits zero: raw nonreproduction is a diagnostic result, not success.

Offline analysis after attempts (omit the second --attempt if raw stopped first):

```bash
.venv/bin/python -m scripts.analysis.analyze_expert_replay \
  --attempt RAW_JSONL_PATH \
  --attempt BINNED_JSONL_PATH \
  --output model_attempts/expert_oracle_20261116/replay_review_01.json
```

Use paths printed under the fresh session's raw/binned directories or listed in
report.json. Missing evidence remains explicit; manual video review is required.
The analyzer rejects existing output files. Replay sessions and recorder episode
directories are exclusively created; collisions fail instead of reusing files.
Source/checkpoint roots are protected against replay output placement. Source
hashes are rechecked across attempts. No command writes checkpoint files.

## Decision after evidence

1. Invalid capture/focus/reset/timing: repair the demonstrated reliability defect
   and repeat this diagnostic before drawing learning conclusions.
2. Valid raw failure: prioritize input/timing/settings investigation. Locate first
   divergence; test gain/acceleration/event timing only through separate measured
   comparisons. Skip quantized replay and do not authorize retraining from this.
3. Valid raw success, binned failure: prioritize quantization as a hypothesis;
   prepare repeated/reversed-order confirmation before altering bin values.
4. Both reproduce: this source supports input/codec fidelity only. Next compare
   controlled navigation-learning interventions, preserving fixed cohorts and
   visual-goal development. One route is not generalization evidence.

No training, calibration change or promotion follows automatically. Telemetry is
supervision/reset/debug/evaluation only; deployed navigation remains visual-only,
with own-action history and learned memory. Persistent visual-goal work is retained.

## Offline verification

PASS: 510 regression tests (23.046 seconds), including new source-capture rejection,
episode/session collision preservation, command parity and stale-capture reporting.
All three public CLIs parsed --help without gameplay. Tests use fake sources and
mocked controllers; live pose/settings parsing, virtual-device behavior, capture
and actual route reproduction remain UNKNOWN until the desktop diagnostic.
Plan-only validation requires an actual successful source and therefore is not
reported as having passed on a real episode. Existing pose/settings queries use
bounded console-drain/query parsing; they are not exact hardware/exposure-time
measurements. Coarse telemetry and synchronized media require cautious review.
