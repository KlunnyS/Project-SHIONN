# Release-probe trajectory review — 2026-11-17

## Decision

The four-run probe is **inconclusive about explicit release**. Baseline run1
missed, explicit-release runs2/3 completed, and baseline run4 completed. Release
is not demonstrated necessary, and two successes do not establish a cure.

The evidence favors normal execution/physics variation interacting with a
sensitive binned exit approach over a gross input-carryover or camera-gain
failure. Quantization changes the route relative to raw in earlier tests, but
was held identical across these four; it cannot alone explain the differing
outcomes. Engine tick phase, collision/velocity state and exact trigger contact
remain unmeasured. No root cause is established.

Recommended next priority is control repeatability and completion margin,
not a new gradient experiment or label shift. One reversed four-run release
probe is prepared to test the current first-run/release ambiguity. Do not
repeat the original eight-run block or select a new decoder on these results.

## Evidence and reproducibility

Source session:
`model_attempts/replay_reset_probe_20261117/release_probe_20261117_172418_873571`.
[Initial validity review](../../reviews/reset_release_probe_20261117.json) is preserved.
[Detailed review and contact sheets](../../experiments/reset_release_review_20261117)
add all six trajectory comparisons, timestamps, full video decode results,
source-action identity, original report/log/video hashes and analysis code hashes.
All four source streams match:
`716215bb8f37ee4a308138595914f74251badaa9ea389c7c0591434d6d31bfe2`.
The320 source rows are submitted once in order with identical mouse and keyboard
values. The frozen plan and log hashes match; capture, ownership, reset and
release-condition validity checks pass for all four attempts.

Reproduce into a new output directory without game access:

```bash
.venv/bin/python -m scripts.analysis.analyze_reset_release_probe \
  --session model_attempts/replay_reset_probe_20261117/release_probe_20261117_172418_873571 \
  --output-dir /tmp/shionn-release-review-reproduction
```

All video frames were decoded (332,331,328,330 frames respectively), matched to
log ticks, and included in frame-change diagnostics; there were no black frames.
Manual visual review used every16th tick plus phase boundaries and terminal
frames. This is sampled visual review, not manual inspection of every frame.
The videos start after settle, so they do not show the exact instant of reset.

## Four trajectories and exit events

| Run | Condition/outcome | Last logged position | Last pitch/yaw | Goal event tick |
|---|---|---|---|---:|
| 1 | baseline / exhausted | 846.1089,782.7245,193.0313 | 6.016706 / 94.325142 | none |
| 2 | explicit / goal | 843.8020,783.1280,193.0313 | 6.016681 / 94.325150 | 331 |
| 3 | explicit / goal | 846.2501,783.0851,193.0313 | 6.016669 / 94.325150 | 328 |
| 4 | baseline / goal | 846.0001,783.7675,193.0313 | 6.016688 / 94.325150 | 330 |

Initial pose equals the source within the existing tolerance in all four. The
positions remain exactly stationary during sampled idle camera queries before
the first action at source row125 (about5.2s after first submission). Preflight
yaw responses are identical, ±4.054779°. Initial scene and idle camera views
look alike. There is no measured early forward carryover, large pre-action
camera movement or mismatched initial orientation.

All four traverse the same room, approach and climb the staircase, turn to the
exit door, and have the lit exit corridor visible in their last frames. The
sampled images show no different route choice or major wall stall. The final
pitch spread is below0.00004° and yaw spread below0.00001°. A large final camera
error does not distinguish the failure from success.

These are *last logged poses*, not exact touch points. Successful run2's last
x differs from the failed run by about2.3units, while successful baseline4
has almost the same x and y about1unit higher. This is consistent with a
sensitive completion boundary but does not measure hull overlap or establish
that a trigger is defective. All three goal events arrive during the fixed
zero-action release tail; the failure has no goal through its full12-tick tail.
The tail was not extended and no score is reclassified from visual proximity.
The installed event script emits goal only while active and not finished;
trigger brush timing/hull state and exact activation time are unavailable.

## Earliest divergence

The table uses first separation above1unit sustained for three adjacent
interpolated source rows. Request, midpoint and reply timing estimates are
reported together. No extrapolation or bridging camera gaps above200ms is used.

| Pair | First sustained >1unit: request / midpoint / reply | Peak position separation across phases |
|---|---|---:|
| failure1 vs explicit success2 | 125 / 126 / 126 | 8.00units |
| failure1 vs explicit success3 | 137 / 137 / 138 | 8.55units |
| failure1 vs baseline success4 | 137 / 137 / 138 | 8.06units |
| success2 vs success3 | 125 / 126 / 126 | 14.28units |
| success2 vs success4 | 125 / 126 / 126 | 14.47units |
| success3 vs success4 | 195 / 215 / 216 | 6.37units |

Failure-versus-success position differences emerge near movement onset or the
initial approach, before the staircase. The first sustained0.5° angle difference
for failure1 versus each success is row149 under request,159 under midpoint,
and150 under reply timing. There is no unique later turn separating all passes
from the miss. More successful-successful position separation than fail-pass
separation is possible; completion is not trajectory equality.

These thresholds summarize measured poses with interpolation. A query window
spans about41ms, and pose interpolation around the initial W transition can
smear movement into adjacent rows. Row125 is not proof of divergence before
movement or an exact engine-frame difference. Relative query phases can also
move the reported peak (notably successful runs2/4, 8.36–14.47units); avoid
selecting a phase after seeing the result.

## Submission and reset timing

| Run | Reset-request→ready | Ready→first submission | First-frame age | Max absolute scheduler drift | Median camera response |
|---|---:|---:|---:|---:|---:|
| 1 fail | 3.570019s | 3.768767s | 12.224ms | 8.290ms | 40.935ms |
| 2 goal | 3.629127s | 3.777311s | 18.276ms | 5.711ms | 41.148ms |
| 3 goal | 3.618170s | 3.774676s | 37.336ms | 5.488ms | 41.368ms |
| 4 goal | 3.570470s | 3.771606s | 32.032ms | 6.191ms | 41.334ms |

First tick starts9.185–12.362ms after scheduler initialization. Action submission
calls take less than1ms at their maxima; source median durations are about
45–55microseconds. Those are host submission durations, not engine consumption.
The same input sequence is scheduled at24Hz. Failed run1 has about+0.21ms median
schedule drift while successes have about-2.4 to-2.5ms; a few milliseconds of
phase difference could matter to engine sampling, but engine tick phase is not
logged and the small dataset cannot establish causation.

The failure has the *freshest* first image, contradicting the earlier suggestion
that older first frames explain failure. Baseline1 and baseline4 reset durations
are practically the same despite differing outcomes. None of the measurements
identifies a defective long reset or stalled capture. Explicit-release command
submission is confirmed for runs2 and3; no acknowledgement proves engine queue draining.
Two fresh start pose samples and the stationary prefix are only a stationarity
proxy; they do not directly measure velocity or all pending input state.

## Ranked hypotheses

| Explanation | Current evidence | Remaining uncertainty |
|---|---|---|
| Execution/physics variation interacting with a sensitive binned route | Identical actions give small different trajectories and outcomes; successful-successful separation can be larger | Engine tick, collision and trigger overlap not measured |
| Quantization sensitivity | Earlier raw/binned route distortion is measured; raw controls were4/4 | All four current sequences use identical bins; cannot attribute pass/fail solely to quantization |
| First-run/time effect | Only the first attempt missed | First attempt was also baseline; one block and four attempts cannot isolate warmup |
| Input carryover / release benefit | Both explicit runs succeeded; transition-only release gap is real | Baseline4 succeeded, stationary startup contradicts gross carryover; 2vs2 is inconclusive |
| Camera gain or initial pose | Very weak support | Identical preflight, matched start, near-equal final angles contradict a large gain/start error |
| Stale observation | No support from this probe | Failure's first image is freshest; actions are open-loop, not image-dependent |
| Trigger defect or event loss | No demonstrated defect | Geometric approach is close; exact brush/hull contact and game event timing are unavailable |

Unknown input state remains possible, not eliminated. The inspection supports
prioritizing robustness of physical execution and the completion margin over
more imitation-loss optimization. It does not justify replacing the mouse head,
changing sensitivity, shifting labels or training a new policy.

## Prepared follow-up, if pursuing a causal answer

The smallest symmetric follow-up to the present first-run/release ambiguity is
four binned replays with reversed order:
**explicit release → baseline → baseline → explicit release**. A single extra
trial cannot separate release condition from first position; two isolated
trials would leave a condition and ordinal position entangled. Four balances
both conditions within a block, though predecessor, warmup and stochastic
physics remain incompletely controlled. This is an exploratory discriminator,
not enough for a promotion or statistical claim.

All source rows, decoder, scheduling, preflight, final map reload,3s settle,
shared virtual mouse, video/telemetry and physical-ownership checks remain fixed.
Only release condition/order changes. No added portal actions, trigger changes,
longer tail, new demonstration or GPU work is included. The existing session
and plan are preserved; the reversed plan is a new artifact.

Predeclared outcomes:

- Explicit2/2 and baseline0/2 in the reversed block support a release-related
  effect beyond being later in the block; this still needs replication.
- The first explicit run fails while both baseline runs pass: a deterministic
  “explicit release solves it” explanation is contradicted; first-run or
  stochastic execution becomes the priority.
- All4 pass, all4 fail or mixed1/2 arms: inconclusive about causal release
  benefit. Do not repeat these blocks indefinitely; review timing/trigger
  diagnostics and choose a different measured hypothesis.
- Any failed ownership/capture/source/reset gate invalidates the block; do not
  pool partial or interrupted results into the comparison.

Analyze completion together with first-movement pose, same-source index timing,
exit trajectory, tail-event timing and all three query-phase estimates. No phase
or tail-duration selection after viewing results. No outcome authorizes training,
production decoder changes or checkpoint promotion.

The plan is frozen and revalidated offline. With Portal2 already running and the
known DP-1/console8020 environment operational, the user-only command is:

```bash
.venv/bin/python -m scripts.experiments.run_reset_release_probe \
  --plan docs/experiments/reset_release_review_20261117/reversed_release_plan.json \
  --execute
```

Keep hands off until all4 finish. Budget5–10minutes; maximum scheduled action
budget is59.34s. This command was not executed by the assistant. To inspect the
plan without touching the game, omit `--execute`. After execution, use
`.venv/bin/python -m scripts.analysis.analyze_reset_release_probe --session PRINTED_SESSION --output-dir NEW_DIRECTORY`.

## Implementation and validation

Added a read-only four-run analyzer that validates frozen-plan identity, exact
ABBA/BAAB condition membership, action indices and stream equality, ownership,
release logs, source/log provenance and capture validity before publishing a
complete report. Videos are bounded to400 frames each and counts must match
ticks. Originals are preserved and outputs require a new directory.

The existing probe now supports `--clear-first` at plan preparation, using the
frozen conditions for generation, revalidation and execution. It remains
plan-only by default and requires a saved plan to execute. Ordinary model
inference, decoder/label semantics, checkpoints and dataset membership are
unchanged. Old completed plans remain historical and are not silently updated.

Validation passed:581 regression tests in23.540s,13 focused review/reset/route
tests, targeted F/I lint and whitespace checks, actual four-video/six-comparison
offline execution, final analyzer/helper fingerprints, report links, and
plan-only reversed-plan revalidation. Independent read-only review reproduced
the key measurements and passed10 focused tests. Live reversed behavior remains
unverified. No gameplay, recording, training or deployment was executed here.

## Reversed block and user terminal-boundary hypothesis

The user completed `release_probe_20261117_180156_718829`: clear goal, baseline
exhausted, baseline goal, clear exhausted. Detailed offline validity analysis
passed all four attempts in `experiments/reversed_release_review_20261117/`.
Each condition completed1/2 in this block. This does not support a dependable
release benefit or a deterministic first-run failure. Do not request another
release-order block by default.

The user suggested that goal-trigger termination cuts off the final held key.
Inspection confirms that source row319 still has move_w=1. Goal reception stops
recording; the human's subsequent held-key duration is therefore not recorded.
The recorder stop does not itself inject a physical W release. Replay supplies
that last stored row then switches to zero actions, releasing forward for its
fixed12-tick tail. Thus the source has no demonstrated post-goal movement margin,
and a slightly different binned path may reach its release point just short.
This is a supported terminal-boundary sensitivity hypothesis, not proof of
corrupt labels or an incorrectly early key-up in the original recording.
Exact goal-activation and human-release timestamps are not available in this
source. Raw completion remains positive source-fidelity evidence.

Next priority is terminal-boundary/control-margin diagnosis, not additional
release trials. Any bounded terminal-hold sensitivity experiment must be a
separate diagnostic with explicit extra-action provenance, not human expert
data, not a regrade of historical attempts and not decoder promotion evidence.
No source row, release-tail default or checkpoint is changed here.
