# Action-label alignment verification — 2026-11-16

## Recommendation

Do not change the production target offset or approve retraining. Offset 0 remains
the compatibility baseline, **not a demonstrated causally optimal target**.
Offset +1 is a reasonable future-interval hypothesis; +2 adds another tick of
anticipation. Neither is validated by response-flow correlation.

The desired control target is the expert command appropriate after the selected
observation becomes available and inference/focus checks finish. For mouse counts,
that means displacement over the ensuing action interval; for keyboard outputs,
the desired held state over that interval. These are different target quantities.
Present CSV rows do not isolate either quantity at actual live submission times.
A global frame shift cannot exactly implement time-based interval ownership under
capture jitter and variable inference latency.

## Recorder, loader and live timeline

Let R[t] be the mouse reset instant, C[t] the selected frame's Python receipt,
S[t] the recorder's image sampling time, and U[t] live action submission. True
render exposure E[t] is not measured. Snapshot start/finish bracket R[t]; mouse
and keyboard are sampled under separate locks, not at one atomic instant.

| Stage | Verified contract |
|---|---|
| Physical input | evdev events accumulate dx/dy under mouse_lock. Keyboard labels use held OR pressed_since_reset, including a tap already released. Individual event timestamps are not saved. |
| Snapshot t | Mouse accumulator is cleared inside snapshot brackets; keyboard held/latch state is read and latch cleared later inside those brackets. |
| Image selection | Latest asynchronously delivered complete frame is selected after the input snapshot. Receipt C[t] can precede R[t]. Receipt is not exposure E[t]. |
| Row t | Stores image[t], mouse sum since R[t-1] through R[t], and keyboard held-or-latched label. Initial/reset-discard intervals are unknown. |
| Feedforward training | dataset.py __getitem__: episode-local images t-3..t (initial image repeated), paired with actions[t]. |
| Recurrent training | recurrent.py SequenceDataset delegates unchanged targets; episode padding is masked, burn-in excluded. |
| Visual goals | visual_goal_dataset.py uses the same history and actions[frame], with separate loss masks and persistent episode goal crop. |
| Live inference | inference.py appends latest image to history, predicts; run_imitation.py checks focus, submits through apply_predicted_action -> wrapper.apply_action. |
| Visible response | Engine/input/render/capture response later appears in a delivered image. Response latency is distinct from which future command should be learned. |

Code evidence: recorder.py `get_mouse_delta_and_reset`, `get_snapshot_and_reset`,
`_sync_loop`; models/imitation/dataset.py `__getitem__`; recurrent.py
`SequenceDataset.__getitem__`; visual_goal_dataset.py `__getitem__`;
models/imitation/inference.py `predict_with_diagnostics`; run_imitation.py
inference/focus/submission loop. No production loader or action contract changed.

The November 2 audit proved cached/raw/live tensor consistency, not causal target
correctness. Its timing section explicitly retained exposure/input-lag uncertainty.
The November 16 +1 suggestion is investigated as a hypothesis supplied in the
request; the unavailable PDF was not independently read. The later verification
and this analysis are consistent with the November 2 caveats.

## New read-only evidence

`scripts/analysis/action_alignment_audit.py` decoded all **922 synchronized frames** from the old
481-frame mouse calibration and four exposed November 15 development trajectories.
It compared +0/+1/+2 on the same episode-local observation cohort, masking unavailable
tails and reset/discard boundaries. Diagnostic use does not change membership.
[The saved summary](../../reviews/action_alignment_summary_20261116.json) pins source
CSV/video hashes and three existing live attempt log hashes. Interval arrays and
image thumbnails are in the generated local viewer, rather than copied into docs.

Median possible mouse interval relative to recorder image sampling:

| Candidate target for image t | Approximate interval at 24 Hz |
|---|---|
| A[t] | -41.7 ms to just before 0 |
| A[t+1] | about -0.02 ms to +41.7 ms |
| A[t+2] | about +41.6 ms to +83.3 ms |

These ranges are based on actual snapshot call brackets. They are not exact event
instants. Image receipt was earlier than recorder sampling: median +1 interval
start after image receipt varied **11.68–27.80 ms** across the five clips.
Thus A[t] can straddle receipt even though it ends before S[t]. Which reference
instant is used changes the apparent alignment.

Three saved 24 Hz live runs contained 2,998 applied ticks. Median sample-to-submit
delays were **17.07, 21.08 and 23.26 ms**; median receipt-to-submit ages were
36.60, 44.05 and 55.40 ms. One initial decision took 1,292.97 ms after sampling;
after the first three applied ticks, that run's maximum was 32.53 ms. Cold-start
and steady-state measurements are reported separately, not silently trimmed.
These are historical diagnostic logs, not new gameplay evaluations. This variability
shows why the next recorder row is only an approximation to the actual ensuing
live control interval; the clocks are local to each run, not synchronized across
human and model episodes.

### Mouse onset, stopping and response

The old isolated calibration has five substantial horizontal bursts. Its prior
review measured visible onset 2,2,2,2,1 rows after input onset. New decoding
reproduces the direction of this response-lag evidence: on a fixed 458-row
no-keyboard/no-crouch cohort, input[t] vs incoming horizontal flow[t+lag]
correlation is .914/.938/.945/.922/.894 for lag 0/1/2/3/4.
This is a response proxy, with overlapping autocorrelated samples, not independent
trials or causal target selection.

At the five burst tails, significant image flow persists into rows after mouse
counts fall to zero/tiny values. For example dx at rows 52–55 is -13,0,0,0,
while negative horizontal flow is approximately 0,-.885,-.128,0 pixels/frame.
The zero-flow sample followed by movement also illustrates receipt sampling
irregularity. Do not shift stop labels merely to coincide with visible stopping:
that would imitate the response instead of necessarily issuing the correct stop.

For the common 478-row candidate cohort in this calibration, incoming flow versus
mouse[t+k] correlations are .894/.860/.819 for k=0/+1/+2. Across the four goal
clips, the largest of these three correlations is at 0 for three clips and +1
for one. This variation is **not evidence for per-session optimal label shifts**;
route, persistence, thresholds and response latency confound these statistics.

### W press/release and limits

The four goal clips contain eight W-label changes: doorway A rows111/174;
doorway B29/93/103; interior A34/80; interior B25. Image contact-sheet inspection
at -3,0,+3,+6 rows shows subsequent approach motion at starts and continuing image
motion around some releases. Several releases occur near a waypoint/end or with
camera movement; the last doorway-B press is the final frame, with no future
observations. They cannot establish a consistent press/release latency.

Flow magnitude versus W drops as targets are shifted forward in these clips,
but camera rotation, environment animation, inertia and label persistence prevent
interpreting this as alignment accuracy. W transitions are **label boundaries**,
not exact physical press/release timestamps: a fully released tap can still label
one tick as active. This behavior is explicitly tested against InputTracker.

## Visualization and reproducibility

The generated interactive timeline was stored temporarily at
`/tmp/shionn-action-alignment-final-20261116/timeline.html` and is not retained
in the repository. When available, choose an episode and move the slider: each
row shows its thumbnail, frame ID, absolute monotonic timestamps, snapshot
bracket, raw actions, incoming flow proxy, W/mouse change boundaries and the
three candidate target intervals. There are no external assets or network calls.
The W-review contact sheet was also temporary at
`/tmp/shionn-alignment-W-transitions.jpg`. Regenerate the timeline with a new
output path:

```bash
.venv/bin/python -m scripts.analysis.action_alignment_audit \
  --episode model_attempts/timing_check_20261102/timeout/episode_20261102_211109_841589 \
  --output-dir /tmp/shionn-alignment-review-01
```

Repeat --episode for the four paths pinned in the summary, and --attempt for its
three saved live logs, to reproduce the full scope. Each input is read-only;
output directories must be new and outside source episode folders. Bounds are
1–8 episodes, at most 2,000 frames each, plus at most eight bounded live logs.
Video/CSV mismatch and malformed/nonfinite/backward timestamps fail closed.
Repeated receipt times are allowed for reused frames. No new target arrays,
training modes, checkpoint fields or preprocessing caches are created.

## Small additional user-run diagnostic

**Updated procedure:** use the [instrumented control/timing handoff](CONTROL_TIMING_DIAGNOSTICS_2026_11_16.md).
It adds the explicit --load-map flag and optional bounded event/reset sidecar.
The older command below is retained as context; the handoff is authoritative.


Existing data lack isolated W press/release and exact per-event/exposure times.
One 20-second calibration can improve the first gap; it cannot alone identify
render exposure or eliminate the latter uncertainty. Do this separately from the
successful-human expert replay source; keep both outside training. Portal must
already run and capture/focus must be operational. The command loads the map:

```bash
.venv/bin/python record_recovery.py \
  --map dataset_test1 --load-map \
  --manual-focus --session-controls --max-seconds 20 \
  --output DP-1 \
  --episodes-root model_attempts/alignment_calibration_20261116 \
  --result-file model_attempts/alignment_calibration_20261116/result_01.json
```

Use a new result filename if rerunning. Focus Portal and follow the recorder's P
start prompt after its minimum wait. Count seconds from STARTING RECORDING:

| Approximate recording time | Human input |
|---|---|
| 0–2 s | All controls released. |
| 2–2.5 s | Brief small left mouse turn, then completely stop. |
| 2.5–5 s | All released. |
| 5–5.5 s | Brief small right turn, then stop. |
| 5.5–8 s | All released. |
| 8–9 s | W only, then release. |
| 9–12 s | All released. |
| Around 12 s | One brief W tap; release. |
| 12–15 s | All released. |
| 15–16 s | W only, then release. |
| 16–20 s | All released. |

No strafing, crouch, jumping or route solving; avoid entering a waypoint/exit.
Approximate human timing is acceptable because recorded labels, not the schedule,
locate transitions. Cancel if blocked or a terminal event ends the protocol early;
preserve/report the diagnostic outcome rather than interpreting it as expert data.
A capture error is investigated without repairing or promoting the recording.

Before selecting a causal alignment, additional instrumentation would need actual
event/reset times, exposure/delivery timing bounds and measured live submission
intervals under the chosen inference configuration. Even with these, keyboard
latch semantics must be considered separately from mouse displacement. A future
opt-in implementation would version this time-based target contract, mask tails
and reset boundaries consistently for all loaders, and record it in checkpoint
configuration. A controlled 0/+1 comparison is contingent on that evidence and
explicit training approval; it is not approved by this report. No claim of
improved navigation follows from the diagnostic.

## Validation and implementation status

PASS: full regression suite **520 tests**, 24.288 seconds. Ten focused tests cover
positive-offset ownership, known-time straddling events, real keyboard latch
behavior, episode/session/discard/tail masking, common cohorts, malformed timing,
video mismatch and measured live latency. Independent read-only falsification
identified full response-window identity, crouch and timestamp-validation gaps;
all were corrected and the focused recheck passed. Ruff F/I checks, generated
JavaScript syntax checking and git diff whitespace checks pass.

The five-episode CPU diagnostic and three-log analysis ran without game access,
model inference, recording or training. Browser rendering remains manually
unverified; the generated JavaScript passed node --check. The diagnostic findings
are not a navigation improvement or an approved target-processing migration.
