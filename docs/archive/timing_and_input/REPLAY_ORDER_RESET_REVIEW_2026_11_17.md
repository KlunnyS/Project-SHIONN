# Replay order and reset-state review — 2026-11-17

> The first four-run release probe is complete. Use the
> [detailed trajectory review](RESET_RELEASE_TRAJECTORY_REVIEW_2026_11_17.md)
> for current evidence and the reversed-order follow-up. Commands below are
> retained as historical protocols; do not rerun or silently refresh old plans.

## Result and decision

The completed block `counterbalanced_20261117_165853_488355` has valid logged
capture/control evidence: raw 4/4, current binned 2/4. The association with pair
slot is real in these eight observations but is not established as causal.
Every slot runs the same code. Both binned-second attempts follow raw, but so
does successful binned-first run5; successful run3 follows binned. Immediate
predecessor codec alone therefore does not explain the outcomes. Pair slot,
time within the block, predecessor, and unmeasured engine state were not
independently randomized. The four binned observations do not prove an order effect.

All eight videos decode completely, match their tick counts, and have no black
frames. Every16th frame plus phase boundaries and terminal frames was visually
inspected in synchronized contact sheets; every frame was decoded and included
in change/brightness diagnostics. This is sampled visual review, not a claim
of manual frame-by-frame inspection. The initial recorded frame is after final
reload/settling, not the first engine-rendered frame after reset. Setup video
was not retained. First-frame appearances agree visually; exact physics cannot
be inferred from these images.

The best current explanation is **a binned trajectory near a completion boundary
combined with ordinary execution/physics variability**, with an unresolved
predecessor/order association. Binning changes the route substantially relative
to raw, while pass/fail binned differences are small and are not distinguished
by final angle. Unknown held-input release is a verified safeguard gap, but the
long stationary prefix contradicts persistent forward motion as the obvious
cause. Do not select a decoder or train from this block.

## Eight-run video and timing review

[Machine-readable report and all eight contact sheets](../../experiments/replay_order_20261117/review)
contain video/log hashes, per-frame changes, startup measurements, final poses,
and all28 pairwise trajectory comparisons. Original files are unmodified.
[Validity review](../../reviews/counterbalanced_baseline_20261117.json) remains intact.

| Run | Pair/slot | Codec | Outcome | Ticks/video frames | Settle-end to first submission | First-frame age at submission | Last logged position (x,y,z) |
|---|---|---|---|---:|---:|---:|---|
| 1 | 1/1 | raw | goal | 322 | 405ms | 13.1ms | 824.30,786.38,193.05 |
| 2 | 1/2 | binned | exhausted | 332 | 389ms | 55.7ms | 846.21,782.77,193.03 |
| 3 | 2/1 | binned | goal | 329 | 366ms | 14.7ms | 845.50,781.68,193.03 |
| 4 | 2/2 | raw | goal | 320 | 373ms | 30.1ms | 818.62,774.04,192.03 |
| 5 | 3/1 | binned | goal | 328 | 388ms | 15.0ms | 845.91,783.57,193.03 |
| 6 | 3/2 | raw | goal | 320 | 398ms | 15.5ms | 821.03,779.33,192.87 |
| 7 | 4/1 | raw | goal | 321 | 381ms | 31.5ms | 821.65,774.94,192.03 |
| 8 | 4/2 | binned | exhausted | 332 | 387ms | 39.7ms | 843.78,783.44,193.03 |

Every run submits the same320 source rows for its codec (action-stream hashes
match within codec). No frame extension or extra movement was used. Different
video lengths reflect goal detection during the fixed12 zero-action tail or,
for failures, exhaustion of that tail. Last poses are not exact contact points;
telemetry can precede the event or final render by part of a query interval.

Visual phases are consistent in all runs: stationary doorway through roughly
row120; forward departure and first turning around125–156; chamber crossing
and staircase approach around180–240; ascent around240–288; final door turn
around300; corridor visible by319. Both failures reach the same exit approach
and have the corridor visible in the terminal frames. A visible doorway does
not prove player-hull entry into the goal trigger. No wrong-route branch or
large wall stall is evident in the sampled images.

Measured initial position is identical in all eight, with only tiny camera
rounding differences. During the idle interval before source row125, sampled
positions remain exactly stationary and maximum wrapped angle variation is
0.000673°. All eight preflights measured the same yaw responses, ±4.054779°.
The four binned final pitches are about6.0167° and yaws94.3251°; successful and
failed final angles differ by less than0.0001°. This contradicts a large final
orientation discrepancy as the pass/fail explanation.

## Earliest divergence and timing uncertainty

Pose samples are compared at request, midpoint, and reply estimates. Only gaps
up to200ms are interpolated, with no extrapolation. The first-three-consecutive
rows threshold avoids one isolated sample, but interpolated onset still has
query/physics uncertainty and is not an exact engine transition timestamp.

| Comparison | First sustained position separation >1 unit (request/midpoint/reply source rows) | Peak position separation across phases |
|---|---|---|
| failed binned2 vs successful3 | 133/133/134 | about8 units |
| failed binned2 vs successful5 | 125/137/126 | about10.3 units |
| successful binned3 vs failed8 | 127/127/128 | about7.1 units |
| successful binned5 vs failed8 | 125/126/126 | about8.1 units |
| successful binned3 vs successful5 | 125/126/126 | about8.6 units |
| failed binned2 vs failed8 | 127/127/128 | about7.3 units |
| raw1 vs raw4 | 127/127/128 | about10 units |
| raw1 vs raw6 | 125/126/126 | about10.3 units |

The earliest differences are near first movement, before the staircase or exit.
They occur in successful-successful and failed-failed comparisons as well as
success-failure. Some interpolated differences begin at the command boundary;
this may include query phase and engine tick timing. There is no pass/fail-only
onset. Angle threshold timing is particularly phase sensitive (for example,
binned2/3 first exceeds0.5° at row158 under midpoint but213–214 under request/
reply). Raw-versus-binned paired peak position separations are46.70,41.41,39.04,
45.37 units using request time. Binning has a clear route effect; that does not
prove it alone causes completion failure.

There is no distinct startup delay separating passes from failures. All runs
begin nonzero mouse/keyboard action at source row125, about5.208–5.212s after
first submission. First-tick elapsed delay is8.19–10.35ms. Maximum positive
source scheduler drift is4.15–10.57ms, with successful binned run5 showing more
than either failed binned run. Camera reply median latency is40.51–41.88ms.
Failed binned first-frame ages (55.7/39.7ms) exceed successful ones (14.7/15.0ms),
but maximum ages during the source overlap and replay never chooses its actions
from the image. This is a possible load/timing proxy, not a causal image-input
explanation. All observed ages are below the250ms validity limit.

Historical JSONL does not timestamp reset command or ready receipt, nor the
engine's key-release consumption. Reset-to-ready, exact ready-to-first-action,
and physical input-release settling cannot be recovered retrospectively. Only
settle-end-to-first-action and query intervals can be measured. New diagnostic
records address these omissions for future runs.

## Reset-state audit

| State | Direct evidence | Assumption or remaining limit |
|---|---|---|
| Position and angles | Two fresh marked getpos queries, source match within0.5 units/0.5° | Not direct velocity or physics state |
| Movement velocity | No position movement across two start queries and long idle prefix | Engine velocity never queried |
| Camera settings | sensitivity, m_yaw, m_pitch, m_rawinput exact match | Engine/compositor acceleration/queues not fully observed |
| Held commands | Transition-based release during cleanup | Fresh controller cannot release unknown held state; release submission ignored historically |
| Pending key release | Socket submission and local tracked-state update | No engine consumption acknowledgement |
| Mouse buffers | New replay policy and camera per attempt | Shared virtual mouse, kernel/compositor/game input queues uninspected |
| Decoder | Fresh policy and class table; current decoder stateless | No residual exists in current bins; optional fractional carry resets during sequence preparation |
| Controller | Fresh Python instance and action state each attempt | Does not establish zero engine held-state |
| Focus | Preflight plus per-tick focus/confinement/ownership checks | Setup inputs before guard arming allowed |
| Scheduler | New index/clock and bounded drift/catch-up checks | No engine tick phase synchronization |
| Capture | Fresh camera, per-tick IDs and receipt age | Camera runs across final reload; actual render exposure unlogged |
| Camera queries | New unique-marker telemetry object | First continuous query follows first action, setup trace sparse |
| Game events | Fresh event stream and final chamber_ready | Full trigger/completion/physics state assumed reset by map reload |

Pair boundaries do nothing special. The persistent virtual mouse survives all
eight attempts; controller, policy, event parser, scheduler, and camera are fresh.
Binned-first is not a separate reset implementation.

## Competing explanations

| Explanation | Supporting evidence | Contradicting evidence | Unknown / smallest useful discriminating check |
|---|---|---|---|
| Quantization | Same bins consistently produce different count sums and about40–47unit raw/binned route separation | Identical binned actions pass twice and fail twice | Interaction with execution noise; defer new decoder until reset probe |
| Pair slot / predecessor | Two first-slot binned passes, two second-slot misses | Successful run5 also followed raw; only four observations and no pair-specific code | Chance/time/hidden state; independently vary predecessor only if later evidence supports it |
| Incomplete reset | Engine velocity/queues/state not directly verified | Same pose/settings, stationary initial samples, identical scene/preflight | Timestamped release and ready instrumentation; explicit-release probe |
| Input carryover | Transition-only cleanup cannot clear state unknown to new controller | More than5s of stationary idle before any source input | Opt-in unconditional release, compare identical binned streams |
| Startup timing | Small age/delay differences; input engine tick phase unknown | Scheduler and response latencies overlap, largest drift in a binned success | New ready/release timestamps; retain per-action timing |
| Camera gain | Binning changes delivered counts | All preflight yaw responses identical; binned final angles almost identical | Response during rapid bursts unmeasured at engine rate |
| Physics/environment | Repeated same-codec paths vary several units; trigger result changes at nearby endpoints | No initial pose/visual discrepancy detected | Hidden collision/engine tick state; do not infer exact state from images |
| Trigger boundary/activation | Pass/fail binned near same corridor/pose, events differ | All raw passes; no evidence of parser loss | Exact trigger bounds/hull/touch not logged; event-instrumentation change would need map authoring and separate approval |

No explanation is proven causal. The trigger interpretation is geometric
plausibility, not evidence of a broken trigger. Saved console/tick events report
no goal for the two misses; do not regrade them from video proximity.

## Implemented safeguards and compatibility

- `clear_replay_inputs()` explicitly sends releases for all eight policy commands,
  crouch, and the four virtual click buttons even on a fresh controller. It
  returns failure if any submission fails and preserves local held state for a
  failed command. Engine consumption and queue drain remain unknown.
- `--replay-clear-inputs` enables this release only for expert replay before the
  final map load. Baseline command semantics remain the existing behavior. A
  failure is classified as an invalid reset.
- Replay logs final map-command/ready timestamps, explicit-release results when
  enabled, both start queries, initialized scheduler/index, and first frame age
  and ready boundary. The first replay observation must be received after final
  ready and be no older than250ms; failure prevents submission.
- Offline `scripts/analysis/analyze_replay_order.py` checks complete8 order/log hashes, validity,
  decodes bounded videos, and computes28 timing-sensitive trajectory comparisons.

Existing frozen plans now intentionally fail code revalidation after these
changes. They are preserved with the completed session as historical evidence;
no plan hashes or old outcomes were rewritten. No production decoder, checkpoint,
label target, action source, or dataset membership changed.

Validation: the full `unittest` regression suite passed578 tests in24.742s.
Focused reset/telemetry/source checks passed50 tests, and the seven reset/probe
checks passed. Tests cover unconditional release on a fresh controller, failed
release retaining held state, unchanged ordinary transition-only semantics,
stale first-frame rejection before submission, fixed ABBA flags, and rejection
of execution without a saved plan. A mocked execution also verifies that a
release-condition mismatch stops after the first attempt and leaves an explicit
invalid partial-block report. Targeted F/I lint and whitespace checks pass.
The new release behavior and live first-frame gate are software-tested only;
actual engine consumption remains a live measurement requirement.

## Smallest follow-up and user effort

More gameplay is required to establish causality. The next prepared test is a
four-attempt **binned-only release probe**: existing release, explicit release,
explicit release, existing release (ABBA). All source actions, decoder, final
reload, physical-ownership checks, scheduling, settle duration, and shared device
remain fixed. Only unconditional release differs; added logging/first-frame
validity gates apply to both arms. Two samples per arm are a screening budget,
not a statistical claim. It does not independently prove the predecessor-codec
hypothesis. Do not repeat the old eight-attempt block or run the candidate codec.

The plan is `experiments/replay_order_20261117/reset_release_plan.json`. Plan-only
preparation and revalidation are safe offline operations. Execution is user-only:

```bash
.venv/bin/python -m scripts.experiments.run_reset_release_probe \
  --plan docs/experiments/replay_order_20261117/reset_release_plan.json \
  --execute
```

Have Portal2 already running with console8020 and the known DP-1 capture/focus
environment. Keep physical inputs untouched. Four attempts allow at most59.34s
of action time; budget5–10minutes with loading/preflight/settle. All four must
have intact source identity, valid capture/input ownership, source0..319 once,
correct release-condition logs, and fresh start pose/first frame. Any invalid
attempt stops the block and is excluded from causal interpretation, not pooled.

Outcome rule declared before execution: explicit-release2/2 and baseline0/2 is
support for a release-related effect requiring replication; the reverse rejects
that benefit on this source. Both arms2/2 means the prior problem did not recur;
both arms0/2 means release is insufficient. Mixed1/2 outcomes are inconclusive.
Also compare startup ages, final pose, first movement, staircase and exit route
under all three query phases. Do not select a favorable phase after the result.
No outcome approves training or deployment.

## Roadmap decision

Finish the release probe before any decoder candidate or navigation gradient
experiment. If release is insufficient, use its new timestamps to choose one
next timing/physics hypothesis; do not combine sensitivity, decoder, label shift,
and settling changes. Visual-only goal learning, GRU, and recovery work remain
preserved but have no newly demonstrated gameplay improvement. Trigger/pose
information remains diagnostic and evaluation-only.

## Completed release probe

User session `release_probe_20261117_172418_873571` completed all four attempts.
Saved plan/embedded plan and log hashes match; all four passed existing logged
capture/control checks. Baseline outcomes were exhausted then goal (1/2);
explicit release outcomes were goal and goal (2/2). Under the predeclared rules
this is **inconclusive**, not evidence that release fixed the problem.

Reset-request-to-ready intervals were3.570,3.629,3.618,3.570seconds; first-frame
ages were12.2,18.3,37.3,32.0ms. No stale first frame or failed release was
reported. These timings do not isolate a causal startup difference.
[Saved review](../../reviews/reset_release_probe_20261117.json). Further video/trajectory
comparison remains necessary before choosing another experiment; do not repeat
this block or start candidate-decoder/training runs automatically.
