# March puzzle collection update · November 21

Existing frozen manifests remain intact. Use the November 20 visual-policy screen and previously reviewed recovery clips as exposed development evidence. Five of six recovery clips began facing a wall and the remaining clip began looking at the floor beside one. Favor early corrective turns while a useful landmark is still visible. Previously exposed goal-choice clips stay in development. The planned clean A/B groups have no verified approved membership. Reserve the A/B evaluation group as a whole if that work resumes.

## First experiment

Can one recorded expert episode on the minimal chamber supply reviewable visual supervision for pickup, carry, placement and exit? Compare an intentional empty-handed approach to the exit and a normal expert completion. No GPU work. Budget 20–30 minutes after the chamber exists. Author and smoke-test the [chamber](MARCH_2027_PLAN.md) first. For the negative control, use the same spawn and attempt to reach the exit without touching the cube. Confirm that the door remains closed and the goal event never fires.

With the game open on DP-1 and netconsole available, run:

```sh
capture_dir=$(mktemp -d model_attempts/puzzle_pilot.XXXXXX)
.venv/bin/python record_dataset.py --no-launch --map shionn_cube_button_v1 \
  --episodes 1 --duration 60 --log-puzzle-progress --output DP-1 --episodes-root "$capture_dir"
```

Perform all puzzle actions by hand at normal speed. Keep the first valid completion and stop after two failed tries with K. Keep the generated video, action labels, metadata, map hash, spawn ID and session ID. Note the video frame ranges for movement onset, turn, use press, visible pickup, carry, drop, visible button and door response, and exit. Run `.venv/bin/python -m scripts.review.review_puzzle_capture /path/to/completed/episode` to locate candidate transition frames and use inputs. Use the video to choose the actual boundaries because console receipt can lag the visible transition. Require aligned decodable video and actions, one clean reset, a visible use response, discernible placement, and exit behind the door. Review rather than expand when any required segment is missing. Fix the first capture or authoring failure before collection resumes.

Run a baseline policy attempt after the smoke test to identify the first autonomous failure:

```sh
eval_dir=$(mktemp -d model_attempts/puzzle_baseline.XXXXXX)
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
  --checkpoint models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt \
  --output DP-1 --virtual-policy-input --keep-focused --mouse-preflight \
  --max-seconds 60 --record-video --recording-dir "$eval_dir" \
  --log-file "$eval_dir/attempt.jsonl"
.venv/bin/python score_puzzle_attempt.py "$eval_dir/attempt.jsonl"
```

Use standard Portal 2 bindings for WASD, Space, E and mouse buttons. Keep hands off through termination. The attempt metadata should report `policy_input_transport: uinput`. Review the video for the first failed transition and the JSONL for capture, input and focus issues. A partial milestone informs the first training comparison. A single completion triggers replication. Offline event parsing, scorer checks and inspection of reusable encoders can be completed before the pilot.

## Follow-on requests

Use the same recording command with a fresh directory per session and adjust the success count. Record spawn and session in the ledger before reviewing video. Keep near-duplicates, chunks from the same episode and repeated starts within one partition. First data stays development until reviewed. Approve December training by explicit episode manifest. Reserve an independent session for validation and a sealed final assessment manifest. Keep the final batch out of training, model selection and threshold setting.

| When and dependency | Record and why | Initial count and time | Review and consuming experiment |
|---|---|---|---|
| December, passing pilot | Full routes with two visible initial bearings, varying turns and approach angles | Six successful runs, 25–35 min | Annotate onset, pickup, carry, release, activation and exit. Use in matched BC versus phase-supervised controller. |
| December, after baseline screen | Two landmark-visible steering corrections and two near-cube or placement corrections based on the observed first failure | Four, 20–25 min | Demonstrate correction and complete the remaining route. Use a reproducible safe offset at reset or annotate the corrective window in a full episode. Compare matched update counts and retain correction data only if the matched live gate improves. |
| January, only if objective switching fails | Full attempts emphasizing successful pickup-to-carry and placement-to-exit transitions | Up to four, 30 min | Mark visual change and exact event order. Compare progress errors and full puzzle completion against the direct baseline. |
| February, passing full sequence | Held-out start groups and optional small layout variation | Two groups, 20 min to specify and reset-check | Save map hash and start IDs separately. Final assessments are untouched policy runs. Reserve them before any late tuning. |

Cap the first learning pair at two GPU hours. Use five attempts per isolated skill at predeclared starts. Require at least 3/5 successes for each skill and improvement over the same unadapted checkpoint before expanding the dataset. If capture passes and learning fails, review the dominant skill transition and allow one bounded targeted follow-up before changing control strategy.

## Compare phase conditioning against plain recurrence after review

Use a fresh cache containing the reviewed puzzle capture set. Prepare a dedicated
split manifest with the reviewed training and validation episodes using the
[split contract](../../guides/DATA_SPLIT.md). Keep the final assessment outside this cache.
In `puzzle_phase_labels.json`, map each active episode directory name to
`[first_visible_carry_frame, first_visible_exit_phase_frame]`, zero-based.
Use the video to verify both boundaries. Every active training and validation
episode needs one entry. The trainer uses phase labels as loss targets and
conditions the action heads on its own phase predictions.

```sh
.venv/bin/python -m models.imitation.preprocess \
  --recordings-dir "$reviewed_puzzle_recordings" --cache-dir "$puzzle_cache"
pair_dir=$(mktemp -d model_attempts/puzzle_pair.XXXXXX)
common=(
  --cache-dir "$puzzle_cache" --split-manifest "$puzzle_split_manifest"
  --temporal-memory gru
  --initialize-puzzle-trunk models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt
  --sampling uniform --sequence-length 8 --burn-in 4 --batch-size 2
  --brightness-augmentation 0 --contrast-augmentation 0
  --validation-batch-size 2 --epochs 2 --seed 0 --device cuda
)
.venv/bin/python -m models.imitation.train_bc "${common[@]}" \
  --checkpoint-dir "$pair_dir/plain_gru"
.venv/bin/python -m models.imitation.train_bc "${common[@]}" \
  --puzzle-phase-labels "$puzzle_phase_labels" --checkpoint-dir "$pair_dir/phase_gru"
```

Set the four input paths to the reviewed recordings, fresh cache, split manifest
and phase labels before running. The transfer initializes the CNN; the recurrent
memory and action heads learn from puzzle clips. Use the baseline live command
above with each `last.pt` to compare equal update budgets. Alternate checkpoint
order across the same starts and record pickup, placement and full completion. Keep the capture
pilot and live baseline ahead of the GPU run.

## Earlier collection history

# Data requirements and collection plan

**November 18 current priority.** Open-loop replay review is closed provisionally. Run the six-attempt visual-policy screen on existing checkpoints (10–15 minutes). Additional demonstrations depend on the observed failure; budget one reviewed takeover first. Prior replay handoffs below are historical. [Results, commands and collection gates](../session_reports/CLOSED_LOOP_HANDOFF_2026_11_18.md).

Current diagnostic: both release-order blocks are complete; the reversed block
was1/2 per condition. Reuse the existing frozen source for the
[four-run terminal-margin probe](../timing_and_input/TERMINAL_MARGIN_PROBE_2026_11_17.md),5–10minutes.
Added125ms movement is synthetic diagnostic data only, never expert corrections.
No new human demonstration, source edit or gradient run is needed for this test.

Latest dependency: the [release-probe trajectory review](../timing_and_input/RESET_RELEASE_TRAJECTORY_REVIEW_2026_11_17.md)
is complete (baseline1/2, explicit2/2, inconclusive). A new reversed four-run
diagnostic is prepared to vary first condition. It reuses existing data and
costs5–10minutes of user execution; no new demonstrations or training are needed.
Earlier execution proposals below are superseded by this review.

November17 dependency update: the complete counterbalanced block passed its
capture/control checks with raw4/4 and binned2/4. The
[reset review](../timing_and_input/REPLAY_ORDER_RESET_REVIEW_2026_11_17.md) prepares a four-run
binned-only release probe. Reuse the existing frozen source; no additional
human collection batch or gradient experiment is requested.

Current executable handoff: [control and timing diagnostics](../timing_and_input/CONTROL_TIMING_DIAGNOSTICS_2026_11_16.md).
It includes instrumented calibration, gated replay and explicit evidence criteria.

Updated 2026-11-17. Maintained planning source; [earlier revisions are archived](../navigation/DATA_REQUIREMENTS_AND_COLLECTION_PLAN_HISTORY_2026_11_15.md).
Read alongside [current navigation status](../navigation/NAVIGATION.md). Dates/quantities below
are provisional planning budgets, not evidence that a dataset will be sufficient.

## Evidence and integrity

- Seven reviewed route-expansion TRAIN clips and two development clips retain
  their original roles. The five November 12 recordings remain quarantined.
- Two goal_choice_v1 A/B pairs (four trajectories) are exposed development data.
  They have reviewed annotations/crops and valid initial capture checks; neither
  is approved for gradients or a clean holdout.
- The visual-goal encoder, recurrent readout, loader, provenance gates and CPU
  evaluation/preparation tools are implemented. There is no trained goal policy.
- No historical observations/actions, frozen splits or checkpoints are changed.
  Later training approval requires an explicit versioned review record pinning
  source video/actions/metadata, plus approved ledger and crop descriptors.

## Current control dependency — November17

Timing calibration, a successful human oracle source, and the complete8-run
baseline block are reviewed. Raw completed4/4; binned completed2/4 with a
predecessor/slot association. The [reset review](../timing_and_input/REPLAY_ORDER_RESET_REVIEW_2026_11_17.md)
documents earlier evidence. That four-run binned replay block
(existing / explicit / explicit / existing release) completed with baseline1/2
and explicit2/2, inconclusive. The next prepared block reverses conditions
(explicit / existing / existing / explicit), about5–10minutes. Two per condition
is exploratory. The logging
captures release/ready/scheduler/first-frame boundaries. No new demonstration,
training, data promotion or decoder candidate run is requested. Keep all
replays diagnostic-only. Goal-pair collection remains prepared and deferred.

## Immediate collection matrix

**Four training-candidate + two held-out demonstrations means SIX individual
trajectories: THREE complete A/B pairs.** Never split one start group or its
session across TRAIN and evaluation; never count its frames as independent N.

| Start group | Intended later use | Goal order | Current requirement |
|---|---|---|---|
| train_01 | Two training-candidate trajectories | A, B | Register a fresh left-side open-room start; validate this pair first |
| train_02 | Two training-candidate trajectories | B, A | Fresh right-side pose and heading, separate session |
| eval_01 | Two reserved evaluation trajectories | A, B | Distinct position/depth and heading; freeze the whole group before training |

All numeric poses await user getpos/screenshot/collision evidence. Provisional
diversity gate: ≥128 units between prospective groups and from exposed starts,
and ≥5° orientation difference between new groups. These checks reduce obvious
duplicates; one chamber/one held-out group cannot establish broad generalization.

Exact commands and acceptance checks belong in the
[first-pair procedure](../goal_conditioning/PAIRED_VISUAL_GOAL_COLLECTION_2026_11_15.md).
The command generator does not execute gameplay. Later-group release requires
intact first-pair review and all three registered poses. Raw captures remain
pending; intended collection role is not training approval.

## Capability requirements

| Priority / purpose | Recording scenarios and diversity | Required labels/instrumentation | Existing coverage and missing data | First quantity and effort | Dependency / preparation target / validation |
|---|---|---|---|---|---|
| P0 movement reliability | Same frozen checkpoint on test11/test12 under matched decoder settings | Applied/predicted actions, focus, camera response, frame health | Decoder tools exist; clean live benefit unproven | Existing 12-attempt screen, 12 minutes action cap; allow 30–45 minutes with setup | Before interpreting new failures; Nov 15–20 if user available; preflight/capture validity, per-map completion, jitter/overshoot review |
| P1 visual goal following | Common start, different visible A/B targets; three distinct start groups above | Requested goal, persistent source crop/bounds/hashes, frame phases/ownership, pose/plan/map/session identities, waypoint event | Two exposed development pairs; zero approved fresh TRAIN/evaluation pairs | First 2 clips only; then 4 more after review. First pair 15–30 minutes setup/recording +20–40 labels/review | Nov 15–16 first pair, Nov 16–18 rest conditional on passing; intact sources, both visible, correct events, paired-view/crop checks |
| P2 pathfinding/route diversity | Two safe detours around a genuinely blocking obstacle to the SAME destination; later separate layout | Route ID, persistent goal, obstruction geometry and outcome | Same-exit repeats do not establish alternate routes | First 2 routes ×1 clip; 1–2 hours including review after variant build | After goal-choice feasibility; Nov 23–Dec 6 provisional; both routes reach same target, whole-layout/start split |
| P3 progress/obstruction | Commanded movement with and without displacement, camera-only turns, waiting, useful detours | Trusted displacement/goal progress or reviewed outcome windows; synchronized timestamps | Existing video/actions lack trustworthy physical progress labels | First 6 short windows across 3 situations plus matched controls; 2–3 hours setup/review | Verified telemetry labels kept outside policy; Nov 23–Dec 6; negative controls, freshness, uncertainty and held-out starts |
| P3 recovery/goal resumption | Goal visible before wall-facing state; escape then resume it; wandering/re-entry negatives | Stable goal ID/crop, failure/escape/resumption phases, full trajectory and final outcome | Reviewed recoveries retain old roles/exposure; no clean goal-resumption cohort | First 2 complete recovery clips +2 negative windows; 1–2 hours | After goal and progress label feasibility; Dec 1–13; require sustained useful progress, not wall departure alone |
| P4 PPO evaluation readiness | Visible target, wall detour, unfavorable pose, corners and varied starts | Repeatable reset, fresh terminal reasons, trusted reward/progress, invalid flags and throughput | Reset helper exists; no validated RL environment/reward pipeline | First 3 scenario types ×3 reset checks; 2–4 hours supervised setup | Dec 7–20 conditional on control/progress gates; bounded durations, exploit checks, measured environment/reset speed, no automatic PPO |
| P5 button/cube interactions | Button approach/activation and cube pickup/carry/place across distinct map variants | Use press/release, object state/outcome, subgoal phases, independent mechanism events | Inert landmark approaches are not positive interaction demonstrations | First 3 episodes per training variant; 2–4 hours/family including pilot review. Only then consider 40–60 successes +10–20 development | Map preparation Nov 23–Dec 13, data Dec–Jan conditional on navigation; hand-check events, actual pickup/place evidence and reserved layouts |
| P6 causal/subgoal reasoning | Matched interventions: relevant/irrelevant button, cube placement, failed mechanisms | Intervention/outcome pairs, observed state and sequence boundaries; separate inferred relationships | No verified causal cohort in this audit | First 2 interventions/mechanism on 2 variants; 3–5 hours design/review | Jan 4–24 only after stable interactions; counterexamples and mechanism/layout holdouts; defer if core demo at risk |

Every effort estimate includes setup uncertainty and is unmeasured unless stated
otherwise. Measure recording, labeling and validation separately on feasibility
batches before expanding. Short goal clips provisionally need 10–20 minutes each
for first-pass labels, with independent review in addition.

## Schedule and parallel preparation

1. Nov 15–16: user registers the first NEW pose and records only its A/B pair.
   Codex reviews all frames/actions/events, prepares source-linked crops and phase
   labels, and validates without assigning training membership.
2. Nov 16–18, only after passing: register/freeze the remaining starts/sessions;
   collect four more trajectories. Allow 30–60 minutes setup/collection and
   40–80 minutes labels/review. Total six-clip budget: 45–90 and 60–120 minutes.
3. Nov 18–20, conditional: review split/provenance, explicit user approval and
   source compatibility, then prepare the bounded selected-vs-constant target
   experiment. GPU cost profiling/training require separate authorization.
4. Nov–Jan: prepare obstacle/recovery and interaction variants in dependency order.
   The user can author/hand-test maps while Codex prepares offline interfaces.
5. Feb 15–28: preserve the intended feature/evaluation freeze; March is reporting,
   reproducibility and demo buffer. The older November interaction dates are at
   risk; reduce scope rather than claiming unachieved milestones.

The critical path is safe distinct starts → capture/annotation validity → approved
independent data → bounded learning → actual destination reaching. Do not replace
missing goal diversity with more repeats of the same exit route. PPO and planning
are conditional extensions, not reasons to delay a simple puzzle demonstration.

## Collection instructions and storage

For each capability use a fresh named start and logical session, safe routes and
complete trajectories. Route diversity holds the destination fixed; goal choice
changes destination from the SAME start. Recovery keeps its original objective
through escape. Progress collection includes stationary/camera-only controls.
Interaction clips must include the actual press or pickup/carry/place outcome.
Causal examples change one mechanism/intervention at a time.

Immediate paired raw data goes under
`model_attempts/goal_choice_pilot_pending/<planned_session>/<A_or_B>/` with result
files and immutable metadata. Other future scenarios remain under
`model_attempts/goal_navigation_pending/<capability>/<session>/`. Keep separate
versioned ledgers, descriptors, review records and proposed split manifests.
Directory names and successful events grant no eligibility.

Reject invalid capture, spent setup triggers, ambiguous ownership, wrong-goal
success, missing frames/actions, mismatched start/config or invented visual labels.
Preserve partials for diagnosis. FOV remains unmeasured: keep it unchanged and
review comparable views; no numeric camera-match claim is justified. Privileged
telemetry stays outside policy inputs. Existing strict frame-gap failures remain
an open timing issue; never promote their invalid recordings.

For the next grouped desktop session, see the [navigation desktop batch](../navigation/NAVIGATION_DESKTOP_BATCH.md).
