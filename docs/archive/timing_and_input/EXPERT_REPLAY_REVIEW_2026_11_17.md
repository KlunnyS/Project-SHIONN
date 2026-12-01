# First expert replay review — 2026-11-17

Source `episode_20261117_112506_882662`, manifest SHA256
`17eb1201b7ec0d7cadd4ccbd88bf6942884ebac3ce0f82a42a877a8f309567c9`.
Session `model_attempts/expert_oracle_20261117/replays/oracle_20261117_112634_220088`.
No model inference or training was used. Sources/checkpoints/membership remain unchanged.

| Measurement | Raw | Binned |
|---|---|---|
| Outcome | goal_reached | expert_replay_exhausted |
| Source actions submitted | 320 | 320 |
| Additional release-tail ticks | 1 before terminal | 12, then exhausted |
| Initial position error | 0 | 0 |
| Initial maximum wrapped angle error | 0.000008degrees | 0.000012degrees |
| Maximum schedule drift | 5.17ms | 5.07ms |
| Maximum image receipt age at action | 30.01ms | 61.18ms |
| Injection failures/focus losses/cursor exits | 0/0/0 | 0/0/0 |
| Reused/skipped received-image samples | 0/0 | 3/3 |

Both preflights passed and focus guards restored. Reporter found no invalid or
missing required logged evidence. Binned sampling irregularities remain a warning;
all320 source actions were submitted in order, with no catch-up/timing rejection.
Generic freeze counts include the intended idle expert prefix and are not model
startup-freeze evidence.

Human, raw and binned videos decode to320,321 and332 frames respectively. Equal-row
contact-sheet review shows the same broad approach/stairs/exit route. Raw follows
through the goal event; binned enters the corridor but has no goal event before
its fixed release tail ends. The user's impression of similar movement is
consistent with the images; visual proximity is not terminal completion.

Coarse raw/binned telemetry paired at160 common source rows shows maximum wrapped
angle difference5.41degrees and position difference42.92game units. Differences
increase through the stair approach and exit turn; around source row120 positions
match, around row240 separation is14.0units, and around row310 it is42.1units.
Camera-query phase/response latency limit exact synchronization. These values are
raw-versus-binned differences, not human engine-route drift.

The binary actions are identical. Quantization changes mouse values on141/320
rows. Raw summed dx/dy is[-68,146], binned[-128,178], a difference[-60,+32]counts.
This establishes representation distortion in this source, not its isolated causal
contribution to the missed terminal or a measured mouse gain. Do not reinterpret
the result by extending the tail, changing trigger thresholds or adding actions.

## Decision

Raw replay reproduces one successful human route through the production control
path. This is positive control-fidelity evidence for this source, not universal
calibration reliability. Binned noncompletion with valid raw completion makes
quantization a supported priority for further measurement. One raw-first pair
cannot eliminate run-to-run or order/warm-state confounds; do not change the codec,
mouse splitting, sensitivity, label offsets or training recipe yet.

Smallest next live action: user repeats the identical wrapper command once using
the same frozen source and fresh automatic output session. No additional human
recording is needed. If raw repeats and binned repeatedly misses, prepare a bounded
counterbalanced/codec comparison before selecting a remedy. If results vary,
investigate variability first. Neither outcome authorizes retraining.

Full log hashes and metrics: [saved review](../../reviews/expert_replay_review_20261117.json).
Local full analysis: `/tmp/shionn-expert-replay-20261117-review.json`;
visual comparison: `/tmp/shionn-expert-replay-20261117-montage.jpg`.
Reproduce offline using `.venv/bin/python -m scripts.analysis.analyze_expert_replay` with raw then binned logs from
this session and a new output filename. The source/oracle pipeline revalidated
source, map, sidecar and checkpoint hashes across attempts.


## Completed repeat

Session `oracle_20261117_115212_843147` repeated the outcome: raw goal_reached,
binned expert_replay_exhausted,320 source actions each. Logged invalid/unknown
checks were empty. Maximum schedule drift was3.66ms raw/4.68ms binned; maximum
image age32.44ms/24.08ms. Coarse peak raw/binned separation was43.23units and
wrapped-angle difference4.19degrees. [Repeat evidence](../../reviews/expert_replay_repeat_review_20261117.json).

Completed pairs: raw2/2, binned0/2, using one frozen source and fixed raw-first
order. This supports prioritizing quantization analysis but does not establish
cross-chamber reliability or remove order effects. The earlier session
`oracle_20261117_115204_407997` was interrupted before any completed attempt and is
excluded from these counts. No additional source recording is needed now; no
training, label shift, mouse gain change or checkpoint promotion is approved.
