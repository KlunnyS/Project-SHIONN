# Mouse quantization drift investigation — 2026-11-17

> Subsequent baseline block completed: raw4/4, binned2/4. Use the
> [replay-order/reset review](../timing_and_input/REPLAY_ORDER_RESET_REVIEW_2026_11_17.md) for the
> current next action. Frozen plans below remain historical evidence and will
> reject subsequent replay-code changes. Do not rerun them or regenerate them
> silently; the current probe has its own versioned plan.

## Decision

The existing binned mouse decoder is a plausible contributor to the failed
expert replays, but the current evidence does not isolate it as the cause. Two
raw-first trials completed the chamber; both binned trials followed a similar
route and exhausted the source action sequence without the terminal event.
Mouse reconstruction errors accumulate, and raw/binned positions separate
substantially near the exit. Timing, movement quantization, open-loop replay,
and scene state can all contribute. Do not change the deployed decoder or begin
training from this evidence.

The first prepared live step repeats the existing raw-versus-current-binned
comparison in counterbalanced order. If its raw controls are valid and the
current binned result remains reproducibly worse, a separate counterbalanced
candidate block is ready for review. The promising secondary decoder is
`balanced_magnitude_median`; it has modest offline improvements on several
metrics, but no live performance evidence.

## Evidence and provenance

The reconstruction source is the frozen, 320-frame successful human episode
`episode_20261117_112506_882662` (manifest SHA-256
`17eb1201b7ec0d7cadd4ccbd88bf6942884ebac3ce0f82a42a877a8f309567c9`). The
reference checkpoint fingerprint is
`2ac674293279370b3fd37aadae7914abc2ede84f2941298ded24c054701c2483`; the
frozen V3 split hash is
`2680429b46e154c23ae0a8c651575c6704cbf8a860c049059eb017e8abaaee4e`.
Representative fitting used 1,151 original TRAIN episodes and 242,550 usable
action rows after the existing leading-idle trim. It read actions, not cached
image arrays. The source episode and historical replay logs are diagnostic
only; no dataset membership or checkpoint changed.

The raw and binned replay pairs are
`oracle_20261117_112634_220088` and
`oracle_20261117_115212_843147`. Both used the same frozen source and raw-first
order. Raw reached `goal_reached` twice; binned ended
`expert_replay_exhausted` twice. Each submitted all 320 source actions. Initial
position error was zero and wrapped camera error was below 0.00002 degrees.
No logged focus, cursor, or injection failures occurred. The binned runs had
three reused and three skipped received-image samples in the first pair, then
no such samples in the second. Maximum action scheduling drift was under
5.2 ms. These logs do not establish equal engine state or eliminate the order
effect.

The successful human source has a 72-frame idle prefix. Its action sequence
ends with forward held. The binned replays reached the exit corridor but had no
terminal event before their fixed release tails ended. No tail extension,
extra movement, or historical outcome reclassification was applied.

## Mouse reconstruction

Current decode changes mouse values on 141/320 rows while preserving all eight
keyboard action values. Raw summed mouse counts are `dx=-68, dy=146`; current
decoded totals are `dx=-128, dy=178`, for signed reconstruction errors of
`dx=-60, dy=+32`. No evaluated decoder introduced movement on a raw-zero row
or converted a nonzero source count to zero in this demonstration.

| Decoder | dx MAE | dx signed total | peak absolute cumulative dx error | dy MAE | dy signed total |
|---|---:|---:|---:|---:|---:|
| Current median representatives | 2.231 | -60 | 115 | 0.244 | +32 |
| TRAIN per-bin means | 3.150 | -354 | 354 | 0.300 | +50 |
| Chamber-balanced means | 3.094 | -356 | 356 | 0.309 | +53 |
| Bounded means, carry | 3.116 | -359 | 359 | 0.278 | +55 |
| Signed medians | **2.166** | -77 | **86** | 0.244 | +32 |
| Balanced magnitude medians | 2.175 | -66 | 90 | 0.244 | +32 |

The two median alternatives adjust only four or six horizontal representatives
by one count. Balanced magnitude medians preserve directional symmetry; signed
medians do not (their largest representatives are -133 and +135). Balanced
magnitude medians weight maps equally during fitting; they reduce the source
peak cumulative error from 115 to 90 counts, while slightly worsening the
absolute final signed drift from 60 to 66 counts. Signed medians achieve the
lowest source MAE and peak cumulative error, with a more negative final signed
total. Neither wins every measure. The mean decoders reduce in-sample TRAIN
squared error but perform worse on this source; carry cannot restore information
removed when the action was encoded into a class.

The current horizontal tail bin is the clearest localized bias: class 0 emits
-134 counts for 12 observations whose raw mean is about -114.4, an average
-19.6-count error per row. The adjacent negative class is biased the other way
by +9.1 counts on average. For horizontal movements at or above the fitted
large-turn threshold (34 rows), MAE is 13.44 counts and signed error totals
-117. Vertically, zero and small-movement groups have no reconstruction error
in this source; the three-row largest positive class averages +5.67 counts of
error. These sparse tails can move the camera materially, but neither tail
alone proves the cause of the route failure.

On the existing, exposed 200-episode validation predictions (39,769 rows),
re-decoding the saved network probabilities with balanced magnitude medians
changes horizontal MAE from 6.292 to 6.263; vertical MAE remains 2.362. Signed
medians give horizontal MAE 6.283. All options leave the network's zero-class
predictions unchanged. This is a small offline readout effect on previously
exposed validation predictions, not a fresh holdout, network inference, or
navigation result.

## Route divergence

Telemetry is aligned at camera-query request/midpoint/reply times and
interpolated only across short valid intervals. Image-to-pose timing is not
frame-perfect. Raw/binned camera angles first differ by a sustained 0.5 degrees
around source row 155 (about 6.5 seconds); position differs by more than one
game unit around rows 168–172. Mean position separation grows from 0.41 units
over rows 121–180 to 4.4 over 181–220, 14.2 over 221–260, 28.4 over 261–290,
and 39.8 over 291–318. Peak measured separation is about 43 units. Similar
camera separation also occurs in same-decoder repeated runs late in the source,
so some angle difference can arise from timing or run variation.

Both binned videos approach the exit corridor, but neither records the exit
event. The available Portal 2 BSP is version 21; the analysis only fingerprints
its header and hash. Exact trigger hull, player collision overlap, and terminal
touch position remain unverified. The last logged player pose is not the exact
contact point. Do not claim the binned model chose the wrong route or that it
missed the trigger by a measured distance.

## Figures and machine-readable artifacts

The plots show per-axis counts and cumulative error, error distributions,
candidate tradeoffs, timing-aware route divergence, and the XY telemetry paths.
Full source rows, candidate metrics, training fit provenance, historical route
comparisons, and saved-head compatibility results are alongside them in
[`experiments/mouse_quantization_20261117`](../../experiments/mouse_quantization_20261117).

- [Counts and cumulative error](../../experiments/mouse_quantization_20261117/figures/counts_and_cumulative_error.png)
- [Error distributions](../../experiments/mouse_quantization_20261117/figures/error_distributions.png)
- [Candidate tradeoffs](../../experiments/mouse_quantization_20261117/figures/candidate_tradeoffs.png)
- [Timing-aware route divergence](../../experiments/mouse_quantization_20261117/figures/route_divergence_sensitivity.png)
- [XY route projection](../../experiments/mouse_quantization_20261117/figures/route_xy_projection.png)

Fitting took about six seconds and peaked near 760 MiB process RSS on this
machine. No GPU training or model inference ran. Source analysis is bounded to
1,151 episodes, 500,000 action rows, and 2,000 episodes. The data and image
artifacts are new-only outputs; original recordings and checkpoints were
read-only.

## Prepared live comparison

The baseline experiment is frozen at
[`baseline_counterbalanced_plan.json`](../../experiments/mouse_quantization_20261117/baseline_counterbalanced_plan.json).
It runs eight attempts in this order:

1. Raw, then current binned.
2. Current binned, then raw.
3. Current binned, then raw.
4. Raw, then current binned.

Each run resets to the same source pose, verifies camera settings and pose,
performs mouse/focus preflight, requires physical-input ownership evidence,
uses 24 Hz live scheduling, records video/telemetry, and writes into a fresh
timestamped directory. Invalid capture, missing required evidence, input
interference, changed source/code/config fingerprint, or unexpected outcome
stops the block. Valid noncompletion, including a raw miss, is retained in its
fixed slot; it fails the later raw 4/4 interpretation gate rather than aborting
the recorder. Maximum policy action time is 119 seconds total; allow roughly
10–20 minutes for setup and chamber transitions.

Run only the first block with this command from the repository root:

```bash
.venv/bin/python -m scripts.experiments.run_counterbalanced_replay \
  --plan docs/experiments/mouse_quantization_20261117/baseline_counterbalanced_plan.json \
  --execute
```

Then send the printed session directory and the final `report.json`. Do not run
the candidate block yet. The analysis command, for later review, is:

```bash
.venv/bin/python -m scripts.analysis.analyze_counterbalanced_replay \
  --session PATH_TO_PRINTED_SESSION \
  --output REVIEW_DIRECTORY/counterbalanced_review.json
```

Pass the baseline control gate only when all four raw replays complete with
valid capture, start-pose, event, and input-ownership evidence. If raw is not
4/4, stop interpretation and diagnose execution variability. If raw is 4/4 and
current binned completes at most 1/4, that counterbalanced result strengthens
the quantization hypothesis enough to test the candidate decoder. A 2–3/4
binned result is inconclusive at this sample size and calls for reviewing timing
and route variability first. No outcome authorizes training.

The candidate plan is separately frozen at
[`candidate_counterbalanced_plan.json`](../../experiments/mouse_quantization_20261117/candidate_counterbalanced_plan.json).
It compares raw control against the balanced-magnitude median binned decoder,
again in a counterbalanced four-pair block. Run it only after inspecting the
baseline report and confirming that the raw control is reproducible. Define the
historical comparator as the median of the two current-binned/raw pair means over
the common late route rows 261–318 using camera-query request timestamps:
34.38 game units (33.92 and 34.84 per pair). The candidate threshold applies
only to this preselected request-time estimate; report midpoint and reply-time
results as sensitivity checks, not alternative gates selected after seeing data.
A candidate is a promising signal only with a valid block, raw completion 4/4,
candidate completion at least 3/4, and candidate/raw mean separation over rows
261–318 at or below 27.50 units in at least three of four pairs, with no worse
exit outcome. The 20% threshold is a predeclared screening bar against the
small, raw-first historical baseline, not a significance claim. A 3/4 completion
result remains exploratory and requires another bounded counterbalanced
replication. No decoder change or checkpoint promotion follows automatically.

After the baseline report passes its raw-control gate and is reviewed, the
candidate block command is:

```bash
.venv/bin/python -m scripts.experiments.run_counterbalanced_replay \
  --plan docs/experiments/mouse_quantization_20261117/candidate_counterbalanced_plan.json \
  --execute
```

## Later neural readout comparison

[`deferred_neural_comparison.json`](../../experiments/mouse_quantization_20261117/deferred_neural_comparison.json)
prepares four 60-second inference attempts using the existing checkpoint and
the same source start: baseline, candidate, candidate, baseline. It keeps the
network weights and class argmax fixed; only class-to-count reconstruction
changes. Start verification, input ownership, mouse preflight, recording, and
code/checkpoint fingerprints are required. It is not armed for execution and
does not prove closed-loop navigation benefit. First complete and review the
expert replay blocks. Any future neural comparison must judge completion,
progress, recovery, and regressions; offline action MAE alone is insufficient.

## Candidate and future model implications

Use balanced magnitude medians only as the first decoder candidate for the
counterbalanced expert replay. Keep the signed-median table as a sensitivity
alternative. Do not use mean tables, bounded means, or class-only residual carry
as the first live candidate. Retain the current production table and checkpoint
semantics until valid paired live evidence supports a change.

Existing feed-forward, GRU, and visual-goal policies can mechanically share a
class-to-count decoder, but the tiny saved-head gain does not establish
behavioral compatibility in any architecture. Keep goal inputs and episode
memory unchanged while testing decoding. If physical replay improves but
closed-loop policies do not, investigate neural class selection separately.
Recovery learning should retain its discrete semantic actions while measuring
whether corrected mouse movement helps regain the route. PPO may later compare
discrete bins with continuous or direction/magnitude controls, after a reliable
physical-control baseline. No new action head is justified yet.

## Completion state

Offline reconstruction, route sensitivity, plots, TRAIN provenance, saved-head
re-decoding, decoder implementation, replay guards, frozen plans, and focused
tests are prepared. The 8-attempt baseline live block remains the next required
user action. No live gameplay was executed by the assistant, no recording was
made, no training ran, and no checkpoint, production decoder, or dataset
membership was changed.
