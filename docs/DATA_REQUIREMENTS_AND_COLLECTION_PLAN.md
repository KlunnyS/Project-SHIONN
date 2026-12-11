# Environmental diversity and data plan

This plan supports reusable visual cube-button behavior across spatially varied
Portal 2 environments. The fixed-chamber teacher and learned carry readout are
one development source, not the project boundary. Keep engine state outside
policy input; it may configure resets, label events, calculate training
rewards, and independently score outcomes.

## Collection contract

For every episode preserve synchronized screenshots/video and actions,
episode boundaries, map/layout/start IDs, teacher/checkpoint fingerprint,
session/source provenance, capture validity, stop reason and independent
outcome. Retain failures for diagnosis; include positive imitation segments
only when visual state and action alignment are verified. Split by complete
session and configuration group. Keep a sealed evaluation group unseen during
annotation choices, tuning and training. A frame count is not a coverage claim.
Finalize and close episode writers, cameras, trackers and action traces before
releasing controls or sending the Source `disconnect` command used to return
Portal 2 to its main menu. Shutdown inputs and menu-transition frames must stay
outside the demonstration and policy score. Record cleanup status separately
from the gameplay outcome; attempt the menu return after success, failure,
timeout, exception and interruption.

## Approved data-first campaign and recording assignments (revised 2026-12-04)

Plan for an initial **30 diverse training episodes per development chamber**,
with a possible expansion to 60 only when learning curves or uncovered
behaviors justify it. The provisional per-chamber mix is 10 complete solutions
and five episodes for each targeted category: approach/pickup, carry/placement,
recovery, and exploration/reacquisition. These are coverage targets, not gates
that delay training. Train and evaluate progressively at roughly 5, 10, 20,
and 30 training episodes per chamber; begin each bounded cycle with the data
already approved and available, then update collection priorities from the
measured weaknesses.

| Per-chamber category | Initial target | Required variation and use |
|---|---:|---|
| Complete solutions | 10 | Record approach through exit, including waits and failed attempts. Vary routes, object/button geometry, and session; teaches capability order. |
| Approach/pickup | 5 | Cube bearing, distance, visibility, camera turn before movement, pickup timing, and missed pickup correction. |
| Carry/placement | 5 | Carry angle, pad bearing, occlusion, release timing, failed seat followed by realignment, and verified activation. |
| Recovery | 5 | Keep a genuine failure and changed corrective action in one continuous episode; include pickup and placement recovery. No unsafe deliberate drops. |
| Exploration/reacquisition | 5 | Preserve last-seen context; turn/scan, lose sight, search, reacquire, or record a failed search. Vary turn direction and visible/partial/absent conditions. |

The 60-episode extension is a decision, not a standing quota. Consider it only
after a controlled train/validation cycle shows persistent undercoverage or
overfitting that additional diverse examples could address. Prioritize new
recovery behavior and environmental diversity over near-duplicate successful
runs. Maintain separate complete-solution and targeted-skill cohorts, preserve
5–10 seconds of temporal context around targeted decisions, and never treat
`collection_focus` as a frame label.

### Progressive training checkpoints

| Approximate approved training episodes per chamber | Intended decision |
|---:|---|
| 5 | Fit the first recurrent baseline as soon as a small varied cohort is approved; find the dominant action and perception failures. |
| 10 | Add examples targeted at those failures; compare against the same development validation and run a bounded learned diagnostic when authorized. |
| 20 | Expand routes, starts, recovery, and object visibility where learning curves and gameplay failures show gaps. |
| 30 | Assess the planned initial coverage target. Expand toward 60 only if the evidence identifies a specific remaining data limitation. |

Do not wait for a row of this table to be completely filled if the available
approved cohort can answer a bounded learning question. Keep independent
validation and sealed evaluation data outside training, annotation-driven
tuning, and threshold/checkpoint selection.

For every cycle, retain the per-epoch `metrics.jsonl`, compare training and
the same development-validation curve, and inspect action-specific results for
pickup/place timing as well as overall loss. Attribute repeated misses to
their relevant per-chamber behavior coverage before assigning the next clips.
Expand only the categories and starts that the learning curve plus held-out
review show are limiting; do not infer progress from episode count alone.

### Diversity and assignment gates

Spread episodes across multiple physical recording sessions. Within each
chamber, vary the starting position and camera orientation, route, cube and
button visibility, distance/bearing, and interaction outcome. Record map/BSP
hash, named start ID, session ID, and capture settings when available. The
current `record_dataset.py` can restore only registered starts; the current
registry does not contain a validated start for the four cube-layout chambers.
Do not claim varied initial poses from the existing default-spawn clips. A
separate setup task must validate safe, reproducible BSP-pinned starts and
camera headings before those are used. Until then, vary routes and viewpoints
after capture begins and label this limitation explicitly.

The active target is per chamber, not a global count across all four maps.
Before each recording sitting, inspect per-chamber counts by category and
select the rarest useful behavior. Keep failures for diagnosis; propose
train-only membership only after hash, frame/action alignment, behavior, and
session/configuration review. Split whole sessions and configurations where
possible. All episode counts remain provisional and should follow learning
curves, behavior coverage, and human effort.

### Actionable next human recording batch

The paired v6/v7 result identifies the next data gaps. Two dev01 recordings
from session03 have been reviewed and approved train-only: a carry/place clip
with a brief button release and reseat, and a genuine missed-seat correction.
The earlier four Assignment B clips with recovery intent remain ordinary
manipulation only; the four Assignment B.2 clips are the established
corrective-recovery examples. Current train episode counts are dev01=8,
dev02=6, dev03=5, dev04=5. The remaining near-ten batch is therefore 2 clips
for dev01, 4 for dev02, and 5 each for dev03 and dev04. Existing placement and
pickup action labels remain sparse and are not semantic event labels.

A fixed-decoder follow-up scored the other policy outputs on those same five
clips. V6 movement F1 rose against v4 for forward (0.884→0.918), left
(0.333→0.465), and right (0.539→0.611). There are no backward, jump, or portal
fire positives in this small validation sample, so those actions remain
unassessed. Decoded mouse-bin MAE improved modestly (horizontal 18.73→15.89,
vertical 7.70→6.83 bins). Keep the planned placement/corrective examples as
the priority; preserve spatially varied turning and search examples where
coverage is absent, and do not infer general navigation improvement from this
reused action-label split. The scorer uses the unchanged 0.5 binary decoder
and fixed mouse-bin argmax; no thresholds or checkpoints were selected from
sealed data. See the follow-up metrics and artifact hash in the paired cycle
review.

A bounded live v6 diagnostic gives a more specific data target. With the
v6 checkpoint and unchanged decoder, the policy approached the visible cube
and the engine-side evaluation stream recorded one `cube_picked_up` milestone
after four consecutive learned `use` ticks (tick 135). The recurrent phase
head then classified the view as carry/place. Across the next 334 carry/place
ticks, the policy issued zero forward, backward, or strafe key actions,
although it produced some camera turns; mean forward probability was 0.291
with the unchanged decoder. It never activated the button or reached the goal.
Thus the prepared two carry/place episodes per chamber
should explicitly include continuous movement while carrying, a visible
button approach, stable activation, and a distinct missed-seat/realignment
attempt. The 20-second run is one exploratory demonstration and does not
establish repeatable pickup. Its engine event is external evaluation only,
not a policy input. The first five-second run produced 113 applied ticks and
movement toward the cube but ended before interaction. Both runs passed the
mouse preflight and returned to menu. Full logs, videos, and hashes are in the
paired v4/v6 cycle review; generated media remains outside Git.

The Dec. 6 matched v6/v7 training cycle added the two approved dev01 clips and
kept the same five development-validation episodes and fixed 0.5 decoder. V7
raised `use` AP 0.444→0.501, but did not change action recall (4/21 ticks) or
matched spans (2/10); one extra false-positive tick reduced precision
0.80→0.67. Ranking improved, but useful action selection did not improve at
the deployed threshold. Do not tune a threshold on this reused validation
set. Full training and calibration evidence is in
[`puzzle_bc_v6_v7_training_cycle_20261206.json`](reviews/puzzle_bc_v6_v7_training_cycle_20261206.json).

Two bounded v7 live diagnostics on Dec. 6 now show repeated pickup and
forward movement while carrying (19–20 forward ticks after pickup per run).
In the 45-second-cap follow-up, the engine recorded button activation at tick
320 and release at tick 340. All four `use` ticks were part of pickup; sampled
video shows the cube still tethered while the button briefly activated. No
stable placement or goal completion occurred. This is direct evidence for a
missing release/stable-weight decision, though the exact physical cause of the
release is not established. The scorer outcome, action counts, visual review,
and cleanup evidence are in
[`puzzle_bc_v7_live_diagnostic_20261206.json`](reviews/puzzle_bc_v7_live_diagnostic_20261206.json).

A roster audit of the frozen v7 training split found all 43 episode IDs in
their registered cache groups, with 18,836 cached action rows before the
loader's leading-idle trim. The cohort has 191 positive `use` ticks in 98
contiguous spans. Of 20 human training clips with event logs and action sample
times, timestamp screening found 11 candidate `use` spans in seven episodes
between a pickup receipt and a later activation receipt. These are not verified
release labels: they may represent a failed seat, re-grasp, or correction, and
event receipt times do not establish action/render causality. Two reviewed
session03 clips contain one reseat sequence and one genuine missed-seat
correction, but both are from dev01 in one physical session. Therefore the
cohort has generic interaction supervision but limited verified diversity for
deliberate release and sustained placement. Full counts and method limitations
are recorded in the training-data coverage section of the v7 live diagnostic
review; do not infer semantic action coverage from `use` counts alone.

Fine-grained phase work uses the visual event contract in
[`puzzle_manipulation_events_v1.schema.json`](../data/annotations/puzzle_manipulation_events_v1.schema.json).
Reviewers must distinguish pickup, release, failed interaction, pad contact,
stable detached placement, and recovery. Pad contact may still have the beam
attached. A release requires beam absence with the cube remaining in the
world; stable placement additionally requires the cube settled on the pad and
sustained activation. Recovery requires visible failure, a changed corrective
action, and a visible result. Treat engine receipts as outside brackets only;
leave uncertain frame ranges unlabelled. Existing ordinary behavior-cloning
approval does not authorize phase-label fitting when its addendum excludes
annotation tuning. The next comparison plan is linked from
[`NEXT_ACTIONS.md`](NEXT_ACTIONS.md#fine-grained-phase-supervision-experiment--prepared).

A focused frame review also confirms one distinct recovery example in the
approved Dec. 2 dev04 clip (`episode_20261202_204718_180698`): the first button
activation is followed by a button-release event and the cube visibly shifts
off the pad; the demonstrator re-grasps it at frame 303 and a later activation
is recorded at frame 410. This supports a failed-seat/re-approach sequence as
recovery supervision. It does not identify the exact release action: the beam
is still visible around the initial `use` span at frames 259–260. Preserve that
distinction in frame-level labels.

Prepare this grouped batch now; it does not depend on the automated uinput
preflight. It brings each map to about ten training episodes and directs extra
effort to the missing placement behavior:

| Map | Add | New total | Purpose |
|---|---:|---:|---|
| `dev01` | 1 complete, 1 recovery | 10 | The two session03 carry/place clips are done; add a complete-solution clip and a distinct missed-pickup or reacquisition correction. |
| `dev02` | 1 approach/pickup, 2 carry/place, 1 recovery | 10 | Add the missed pickup pattern, stable placement, and distinct corrective behavior. |
| `dev03` | 1 complete, 2 carry/place, 1 recovery, 1 search/reacquisition | 10 | Add placement coverage and the first search example on this map. |
| `dev04` | 1 approach/pickup, 2 carry/place, 1 recovery, 1 search/reacquisition | 10 | Add the missed pickup pattern, placement coverage, and the first search example on this map. |

For each map with carry/place slots, make the two clips behaviorally different.
In the stable-placement clip, carry toward the visible pad, stop forward/strafe
movement before release, use the normal release action, then remain still long
enough to show the cube settled and button activation sustained for at least
five seconds. This directly covers the failure seen in the v7 pilot, where a
still-carried cube caused only transient button activation. In the correction
clip, place the cube on safe floor beside the pad, verify the button remains
inactive, then pick it up, realign, release, and show sustained activation. Do
not force an unsafe failure. Recovery clips should show a separate failed
pickup or reacquisition followed by a changed corrective action, with the
original attempt and context retained. Search clips should show last-seen
context, turning or scanning, loss of view, and either reacquisition or a clear
failed search. Vary routes, camera headings after spawn, object visibility and
interaction timing across at least two physical recording sessions. Starting
pose variation remains unavailable until cube-layout named starts are
validated.

Plan about 120–180 minutes total across two sittings. Within a sitting, use one
shared collection-session ID for every map and category; use a new ID at the
next physical sitting. Review the first sitting before deciding whether the
second needs all planned clips. Keep the 5/10/20/30 progressive training
checkpoints; start the next fit from approved data at about ten episodes per
map without waiting for any later quota. The full command forms below were
validated offline for all four maps and all four skill-focus categories using
`parse_args()` and `validate_args()`; they do not start Portal 2.

For complete-solution episodes, use one command per map so failed attempts on
one map cannot consume the next map's quota. This command shape was validated
offline with `parse_args()` and `validate_args()`; it does not start Portal 2:

```bash
.venv/bin/python record_dataset.py \
  --no-launch --map shionn_cube_layout_dev01 --episodes 1 --max-attempts 3 \
  --duration 180 --ordered-camera-frames --log-puzzle-progress \
  --output DP-1 \
  --collection-session-id human-curriculum-devtrain-s04 \
  --episodes-root model_attempts/human_curriculum/session04/complete
```

Repeat with `dev02`–`dev04`, changing `--map` and using the same output
category and session ID. For one focused skill episode on one map, use:

```bash
.venv/bin/python record_dataset.py \
  --no-launch --map shionn_cube_layout_dev01 --episodes 0 --max-attempts 1 \
  --duration 120 --ordered-camera-frames --log-puzzle-progress \
  --output DP-1 \
  --skill-focus interaction_recovery \
  --collection-session-id human-curriculum-devtrain-s04 \
  --episodes-root model_attempts/human_curriculum/session04/interaction_recovery
```

Repeat with the map and skill category from the table. Run the carry/place
command twice per map, using separate output subdirectories for the stable
placement and missed-seat correction clips. Use 60 seconds for approach/pickup,
90 for carry/place, 120 for recovery, and 60–120 seconds for search based on
the intended behavior. In focused mode press `K` only after the target attempt
and its corrective behavior (if any) have been recorded; `K` means the media
segment was finalized, not that it succeeded. These commands do not vary the
initial pose: do not use `--registered-start` until a validated cube-layout
start is available. If commands are run in separate physical sittings, use a
new session ID for each sitting.

**Acceptance:** video frames and action rows match; camera frames and IDs are
ordered; hashes and session/map/start provenance are retained; target behavior
is visible in preceding context; failure and corrective behavior are both
present for recovery; object last-seen/search/reacquisition state is visible
for exploration; and cleanup releases input, finalizes artifacts, and verifies
main-menu return. Retain invalid captures as excluded artifacts. After review,
propose exact hash-pinned membership before caching/fitting; do not add these
episodes to validation or sealed evaluation. Expected dependency: the paired
v4/v6 result is complete. After exact-hash train-only membership approval,
the dependent experiment is a progressive next fit near ten episodes per map
on the preserved validation set. This recording batch is independent of the
automated mouse-preflight issue. A validated cube-layout named start is needed
only before claiming reproducible initial-position or initial-heading
variation.

### Focused v9 follow-up assignment: release and corrective placement

The two bounded v9 fine live runs showed pickup/reacquisition and learned
`use` decisions, but neither showed verified stable placement or button
activation. The focused three-clip follow-up was recorded on 2026-12-10 and
reviewed below. Its clips remain outside the active split pending the
exact-hash membership decision; they do not authorize phase annotation fitting.

**Purpose and priority:** capture visually clear release outcomes and, where a
first seat fails, a changed corrective action. This directly tests whether
additional temporal examples help the policy distinguish pickup, release, and
placement verification. Keep the existing CNN/GRU baseline and independent
evaluation boundaries.

**Quantity and maps:** one focused clip each on `shionn_cube_layout_dev02`,
`dev03`, and `dev04` (three clips total). Use the same physical session ID for
all three commands below. Estimated effort is 15–25 minutes, including menu
transitions and short visual checks. Use a new session ID if the recordings are
split across sittings.

**Required behavior:**

1. Record the approach, pickup, carry, and first release attempt continuously.
2. For a recovery example, make a safe first attempt near the edge of the
   visible pad. If the cube remains detached but the pad stays inactive or the
   cube visibly slides/falls off, leave the failure visible for about three
   seconds. Then re-grasp it and make a changed correction, such as adjusting
   camera aim or player position before releasing again.
3. Keep the camera and cube visible through the correction. On a successful
   second seat, show that the carry beam is gone, the cube has settled on the
   pad, and activation remains visible for at least five seconds.
4. If the first attempt succeeds, do not manufacture a failure afterward.
   Finalize the clip as ordinary manipulation; it is not a recovery example.
   If the correction fails, retain the attempt and let review classify it.

A valid recovery must show one continuous sequence containing a failed
interaction, visible inactive-button or off-pad evidence, a changed corrective
action, and the result. A repeated `use` press without a visible correction,
a skill-focus tag alone, brief pad activation while the carry beam remains, or
a cut that removes the failed attempt is not sufficient. Leave uncertain
detachment or contact intervals unlabelled. `--skill-focus` records intent only;
it does not create semantic training labels.

Run these fish-compatible commands one at a time from the repository root.
Each records at most one focused attempt on one map, stays on that map, and
uses `K` to finalize after the target sequence. No batch loop or map rotation
is involved.

```fish
.venv/bin/python record_dataset.py \
  --no-launch --map shionn_cube_layout_dev02 --episodes 0 --max-attempts 1 \
  --duration 120 --ordered-camera-frames --log-puzzle-progress \
  --output DP-1 --skill-focus interaction_recovery \
  --collection-session-id human-curriculum-v9-release-recovery-s06 \
  --episodes-root model_attempts/human_curriculum/v9_release_recovery/session06/dev02
```

```fish
.venv/bin/python record_dataset.py \
  --no-launch --map shionn_cube_layout_dev03 --episodes 0 --max-attempts 1 \
  --duration 120 --ordered-camera-frames --log-puzzle-progress \
  --output DP-1 --skill-focus interaction_recovery \
  --collection-session-id human-curriculum-v9-release-recovery-s06 \
  --episodes-root model_attempts/human_curriculum/v9_release_recovery/session06/dev03
```

```fish
.venv/bin/python record_dataset.py \
  --no-launch --map shionn_cube_layout_dev04 --episodes 0 --max-attempts 1 \
  --duration 120 --ordered-camera-frames --log-puzzle-progress \
  --output DP-1 --skill-focus interaction_recovery \
  --collection-session-id human-curriculum-v9-release-recovery-s06 \
  --episodes-root model_attempts/human_curriculum/v9_release_recovery/session06/dev04
```

**Acceptance and use:** require valid ordered video/action alignment, hashes,
map/session provenance, continuous context, a visually supported failed
interaction, and a visible corrective result. Confirm that all inputs are
released and Portal 2 returns to the main menu after each recorder process.
Review each clip before assigning ordinary or recovery semantics; propose
exact-hash train-only membership separately before fitting. Keep the three
clips out of validation, independent evaluation, sealed data, promotion, and
deployment. The v9 live comparison and repeat are recorded in
[`puzzle_bc_v9_live_diagnostic_20261208.json`](reviews/puzzle_bc_v9_live_diagnostic_20261208.json).

**2026-12-10 recording review:** dev02 and dev04 show an inactive first seat,
the cube visibly detached during the failed interval, and a later re-grasp with
changed movement/aim followed by button activation. They are recovery examples.
Dev03 succeeds on its first placement and is ordinary manipulation only. All
three captures have matching 24-fps video/action row counts, contiguous unique
frame IDs, strictly increasing timestamps, no reused frames or input discards,
and verified cleanup/menu return. The two recovery clips show the corrected
active-button state through capture end, but only for about 1.9 seconds in
dev02 and 2.5 seconds in dev04, below the requested five-second observation
target. Exact release frames remain uncertain. The exact-hash train-only
proposal is
[`puzzle_bc_human_release_recovery_session06_train_proposal_20261210.json`](proposals/puzzle_bc_human_release_recovery_session06_train_proposal_20261210.json);
v9 remains unchanged while approval is pending.

### Recorder semantics

`--episodes N` means N goal-reached episodes **per map**. Failures retry the
same map, while `--max-attempts N` caps total finalized attempts. With
`--skill-focus`, `K` finalizes the bounded segment as
`skill_segment_complete`; this checks capture integrity only. Retain all
attempts, review behavior and alignment, and obtain explicit membership approval
before fitting. The cache loader uses four-frame observation stacks and the
recurrent policy uses eight-step sequences with four-step burn-in, so short
clips need no new loader behavior. Phase labels still require separate visual
review; engine events are only candidate frame cues.

### Recorder command semantics verified from the CLI and implementation

`record_dataset.py --help` and the implementation were checked on 2026-11-30;
the commands below were not run against Portal 2. `--episodes N` means N
goal-reached episodes **per map**. The recorder advances to the next map only
after `goal_reached`; failures retry that same map. `--max-attempts N` caps the
total number of finalized attempts and returns to the menu. Time-limit episodes
are capture-valid but still require outcome/quality review. With
`--skill-focus`, pressing `K` finalizes the current clip as
`skill_segment_complete`, records
`capture_validity_scope=focused_segment_integrity_only`, and continues to the
next bounded attempt. This indicates intact capture, not successful skill
execution; review the actual behavior and boundaries before proposing training
membership. `Ctrl+C` and `K` without a skill focus still invalidate the active
episode. All attempts remain in their output root. `--skill-focus` is
provenance about intended focus, not an automatic training label. Include 5–10
seconds of observation/action context before the target event, then press `K`
after the attempted skill or corrective behavior. Use one map per targeted
invocation so a timeout does not accidentally concentrate attempts on only the
first map. Reuse the same explicit
`--collection-session-id` for every invocation from one physical sitting; use a
new ID when the human recording session changes. This prevents split logic from
treating per-map processes as independent sessions.

Assignment A session02 and all 12 one-map Assignment B command combinations
were parsed and passed `validate_args()` offline on 2026-12-01, including
explicit session IDs and category durations. The already assigned named-start
candidate command also passes argument validation. These checks do not launch or
contact Portal 2 and do not verify runtime capture or cleanup. Earlier Assignment
A and Assignment B templates passed the same argument check on 2026-11-30. The
revised Assignment B command passes argument validation and offline smoke
checks verify that focused `K` differs from ordinary interruption and that two
focused clips reach the attempt cap. Actual media finalization and live capture
have not been exercised. Any capture still requires the authorized human
recording session and the normal input-release, artifact-finalization, and
main-menu cleanup procedure.

#### Assignment A — one training-candidate session and one held-out development session

Record two separate physical sessions, each requesting one success on each map
and allowing at most twelve finalized attempts. Session 1 is a training
candidate only; it still needs capture review and hash-pinned membership
approval. Session 2 is held out for development validation and must never enter
training or annotation tuning. It uses the same four layouts, so this is
session-held-out validation, not unseen-configuration evaluation. Use each
layout's ordinary map spawn and camera; do not restore a registered position or
customize the spawn. Run each session from Portal 2's main menu.

For training-candidate session 1:

```bash
.venv/bin/python record_dataset.py \
  --map shionn_cube_layout_dev01 --map shionn_cube_layout_dev02 \
  --map shionn_cube_layout_dev03 --map shionn_cube_layout_dev04 \
  --episodes 1 --max-attempts 12 --duration 180 --ordered-camera-frames \
  --collection-session-id human-complete-devtrain-s01 \
  --episodes-root model_attempts/human_complete_campaign_v1/session01
```

For held-out development-validation session 2, use the command below in a
different physical sitting. Keep this session entirely out of training and
annotation-driven tuning:

```bash
.venv/bin/python record_dataset.py \
  --map shionn_cube_layout_dev01 --map shionn_cube_layout_dev02 \
  --map shionn_cube_layout_dev03 --map shionn_cube_layout_dev04 \
  --episodes 1 --max-attempts 12 --duration 180 --ordered-camera-frames \
  --log-puzzle-progress \
  --collection-session-id human-complete-devval-s02 \
  --episodes-root model_attempts/human_complete_campaign_v1/session02
```

After session02 is captured and reviewed, preprocess it into a new full base-cache
revision and create a new split version that retains all prior entries and assigns
the entire `human-complete-devval-s02` session to `validation`. Extra cache groups
are train-only in the current split contract; do not pass these held-out clips as
`--train-extra-cache-dir`. This creates session-held-out development validation
on known layouts, not independent configuration evaluation. The four-map command
was revalidated offline on 2026-12-01; validation proves argument compatibility
only, not live capture or cleanup. The four installed development BSPs and their `shionn_layout_events.nut`
script match the hashes in the workstation-local layout install manifest (not published with this research context).
Their manifests still say `compiled_installed_pending_live_validation`, so
milestone emission has not been confirmed in a live human capture. When present,
`--log-puzzle-progress` records pickup/button activation/release events with a
`time.monotonic()` receive time that shares the action CSV's monotonic clock;
use these as candidate frame-boundary cues for visual review, not as policy
inputs or automatic semantic labels. The cache loader consumes only screenshot
arrays and action arrays; `puzzle_events` is not read by the model pipeline.
When using the recurrent phase head, `--puzzle-phase-labels` separately requires
reviewed `[pickup_frame, placement_frame]` boundaries (or `null`) for every
active episode. Event times may guide frame review, but each boundary must be
visually checked and written to that explicit annotation file. Missing events
do not invalidate an otherwise valid recording.

#### Assignment A session 1 capture review — 2026-12-01

Session 1 produced one `goal_reached` episode on each of `dev01`–`dev04`, all
under session ID `human-complete-devtrain-s01`. Each episode is marked
`capture_valid=true`. The four 1920×1080, 24 FPS videos contain 308, 258, 282,
and 298 frames; the corresponding action files contain the same row counts.
Frame indices and source frame IDs are contiguous, timestamps increase
strictly, no frame is marked reused, and input discard counts are zero.
Eight evenly spaced frames per recording show broad progression from the
ordinary start through cube approach/pickup and carry, cube placement on the
button, and the exit/goal transition. This sampled check does not supply
frame-level interaction labels or establish exact action-to-render causality.
Each clip begins with 15–16 near-black frames (under 2 mean pixel intensity);
the same 15–16-frame lead-in occurs in all four Nov. 28 human candidate clips,
consistent with the recorder startup fade. No trim or event labels are
proposed for that lead-in.

The exact SHA-256-pinned membership request is
[`puzzle_bc_human_complete_session01_addendum_20261201.json`](proposals/puzzle_bc_human_complete_session01_addendum_20261201.json); the user approved these four clips for train-only use. They are cached under `model_attempts/puzzle_bc_human_complete_session01_20261201/cache` and registered in the new split `data/splits/puzzle-bc-dev-2026-12-v3.json`, preserving v1/v2. No model has been fitted with them. Capture-time BSP hashes were not recorded. The `cleanup.json` sidecar is timestamped 15:51:17Z, before all four clips (16:01:30Z–16:02:21Z), and is not cleanup evidence for this batch. The post-capture retry at 16:04:44Z submitted input release but got no Source disconnect acknowledgement; the status query at 16:09:36Z returned no output. Portal 2 remained running; main-menu return is unverified. The retry record is `cleanup_recovery.json`. The user must verify/restore the menu before the next capture.

#### Assignment A session 2 capture review — 2026-12-01

The separate `human-complete-devval-s02` sitting produced one valid
`goal_reached` episode on each known layout. All four 1920×1080/24 FPS videos
match their action-row counts (282, 235, 221, and 267; 1,005 total). Frame and
source IDs are contiguous, sample timestamps increase, and there are zero
reused frames or input discards. Eight evenly spaced screenshots per clip show
ordinary-start progression through the cube/button interaction and exit/goal
corridor. This is a completeness check, not phase-boundary annotation.

The server log contains four `cube_picked_up`, five `button_activated`, and one
`button_released` milestone records. The action files contain 19 positive `use`
ticks in eight contiguous spans (five two-tick and three three-tick spans).
These are separate measurements: button activation is not a stable-placement
label, and event receipt times only bracket candidate frames. In dev03,
activation, release, and activation records arrive within about 50 ms; do not
interpret that sequence as three stable puzzle outcomes. The session remains
unlabeled for recurrent phase boundaries to avoid annotation-driven tuning.
Per-episode event-frame candidates, action distributions and SHA-256 values are
in [`puzzle_bc_dataset_statistics_20261201.json`](reviews/puzzle_bc_dataset_statistics_20261201.json).

The four layouts each have one ordinary-start episode. Capture metadata records
no start IDs, configuration fingerprints, or BSP hashes, so this adds session
diversity but no configuration diversity. The recorder cleanup sidecar verifies
input release and a Source-acknowledged menu return; Portal 2 was left running.
The hash-pinned validation-role addendum is
[`puzzle_bc_human_complete_session02_validation_addendum_20261201.json`](proposals/puzzle_bc_human_complete_session02_validation_addendum_20261201.json).
The clips are cached in `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261201_v4/base`
and registered as `base`/`validation` in
`data/splits/puzzle-bc-dev-2026-12-v4.json`. The v4 split preserves v3, keeps
all four session02 clips out of training and annotation tuning, and has 29
training episodes, five validation episodes, and no evaluation episodes.
`training_approved=false` is retained in cache metadata; the trainer now applies
that gate to the training partition while permitting an explicitly assigned
validation role. The v4 phase map carries prior reviewed train labels and keeps
all four held-out session02 labels null.

After the user approved the eight Assignment B clips train-only, immutable
split v5 was created. Its phase-label map is
[`puzzle_phase_boundaries_fullsplit_v5_split_aligned_20261202.json`](../data/annotations/puzzle_phase_boundaries_fullsplit_v5_split_aligned_20261202.json):
it preserves the exact v4 entries and adds `null` for each of the eight
action-only skill clips. This satisfies the trainer's exact active-episode key
requirement without inventing phase boundaries. A future recovery group needs
the same explicit action-only entries in a new map aligned to its new split.

Session02 improves the validation evidence but adds no training examples; v4
training remains at 13,572 usable action rows and 98 positive `use` ticks over
60 spans. Review Assignment B’s targeted pickup, carry/place, and
interaction/recovery clips next. Do not wait to fill the provisional 30-clip
quotas, and do not fit until the first targeted batch has been reviewed for
actual behavior, temporal context, and failure coverage.

If either cap is reached before all four maps succeed, inspect the per-map
summary and make a new bounded invocation only for the incomplete map(s), using
a new output subdirectory and the same session ID if it is still the same
physical sitting. Use a new ID if the human returns later. Both sessions should
cover approach, pickup, carry, placement/re-alignment when needed, sustained
button activation, and exit; retain failed attempts for review. Allow about
30–60 minutes total across both sessions. The held-out session provides a fresh
same-layout human trajectory check for the first learned action-selection
cycle; it is not formal acceptance evidence or unseen-layout generalization.
Target completion is before the first bounded learned-policy gameplay
diagnostic, planned for December 2026; this is a scheduling target, not a hard
deadline.

#### Assignment B — first targeted skill batch (12 clips)

Run this exact batch only after Portal 2 is confirmed at the main menu. It starts
one bounded invocation for each map/category pair. Reuse the one session ID for
all twelve commands in this physical sitting. The commands passed offline
`parse_args()` and `validate_args()`; this does not verify live capture or
cleanup.

```bash
set -euo pipefail
session=human-skills-2026-12-session01
maps=(shionn_cube_layout_dev01 shionn_cube_layout_dev02 shionn_cube_layout_dev03 shionn_cube_layout_dev04)
for skill in approach_pickup carry_place interaction_recovery; do
  case "$skill" in
    approach_pickup) duration=60 ;;
    carry_place) duration=90 ;;
    interaction_recovery) duration=120 ;;
  esac
  for map in "${maps[@]}"; do
    printf 'Recording %s on %s\n' "$skill" "$map"
    .venv/bin/python record_dataset.py \
      --map "$map" --episodes 0 --max-attempts 1 \
      --duration "$duration" --ordered-camera-frames --log-puzzle-progress \
      --skill-focus "$skill" --collection-session-id "$session" \
      --episodes-root "model_attempts/human_skill_campaign_v1/$skill/$map"
  done
done
```

This produces at most one segment per map/category (12 total). Implementation
review confirms `--episodes 0` still loads and records the selected map; it
means there is no goal-reached quota. `--max-attempts 1` caps the one finalized
attempt. With `--skill-focus`, physical `K` finalizes the current segment and
the runner then reaches that cap and returns to the menu. If a goal event or
capture failure ends the attempt first, that finalized outcome is retained
under its corresponding outcome folder. Press physical `K` after the target
behavior plus its correction/outcome, retaining 5–10 seconds of preceding
context. A clip may end as a failed or incomplete skill attempt;
`--skill-focus` records intent and `K` records an integrity-checked segment, not
success or frame-level labels. Keep failed attempts. Do not deliberately create
unsafe drops. For diversity, vary cube bearing/range and approach direction;
carried-cube visibility, pad bearing and release timing; and failed pickup or
missed seating followed by recovery. Complete all four maps in one category
before moving to the next. After reviewing this first batch, adjust future
counts from action/event coverage instead of filling quotas with repetitions.
Allow about 45–75 minutes for this sitting.

Accept a candidate only after ordered video/action alignment, target behavior,
preceding context, and failure/success outcome have been reviewed. These clips
feed a later train-only skill cache proposal; recording does not automatically
approve membership.

#### Assignment B review — 2026-12-01

The `human-skills-2026-12-session01` sitting produced all 12 requested clips,
one per map/category pair. All 12 are capture-valid `goal_reached` recordings
with 3,061 aligned action rows. Keyboard counts are 1,658 forward, 317 left,
178 right, 4 backward, and 59 positive `use` ticks; jump, crouch, and portal
fire were unused. The action labels contain 24 contiguous `use` spans. Separately,
engine logs recorded 12 `cube_picked_up`, 13 `button_activated`, and one
`button_released` receipt. Receipts, spans, and ticks are distinct measures;
none provides exact action-to-render causality or a stable-placement label.
Every video is 1920×1080 at 24 FPS; frame counts match action rows, frame
indices and source IDs are contiguous, sample times increase, and there are no
reused frames or input discards. `collection_focus` records the intended
category; it is provenance, not a frame-level label.

Sparse visual review and event-candidate windows support using the four
`approach_pickup` and four `carry_place` clips as behavior-cloning candidates:
they show the approach/pickup and carry/button progression. These eight clips
contain 2,096 rows, 39 positive `use` ticks, and 16 spans. Their exact-hash,
train-only membership request is
[`puzzle_bc_human_skill_batch_session01_train_proposal_20261201.json`](proposals/puzzle_bc_human_skill_batch_session01_train_proposal_20261201.json).
The user approved these exact eight clips for train-only behavior cloning on
2026-12-02. Their source metadata remains unchanged; a dedicated cache stores
the hash-bound review approval. Split
`data/splits/puzzle-bc-dev-2026-12-v5.json` preserves v4 byte-for-byte and
registers these eight under `human_skill_batch_session01`. The verified v5
membership is 37 train, five validation, and zero evaluation episodes. The
new group contributes 2,096 raw rows (1,655 after the existing leading-idle
trim), including 39 positive `use` ticks in 16 spans. No model was trained.

The four clips recorded with `interaction_recovery` intent (965 rows, 20
positive `use` ticks, eight spans) do **not** establish recovery: sampled
timeline/contact-sheet review and event windows show successful pickup,
button activation, and exit progression, without a clear failed interaction
followed by corrective behavior. Separately, they are useful ordinary
manipulation candidates: all four are capture-valid `goal_reached` clips, with
visible cube-to-button puzzle progression, and their actions include 152
left-strafe ticks (15.8% of their rows), compared with 165 left-strafe ticks
(7.9%) in the eight approved clips. This is a coverage observation, not
training approval. They remain outside v5 until an exact-hash ordinary
train-only proposal is approved; do not relabel their intent as recovery.
The focused review, per-episode hashes, action counts, and classification are
recorded in
[`puzzle_bc_assignment_b_recovery_review_20261202.json`](reviews/puzzle_bc_assignment_b_recovery_review_20261202.json).

A separate exact-hash train-only addendum proposes these four episodes as
ordinary manipulation candidates:
[`puzzle_bc_assignment_b_ordinary_manipulation_addendum_20261206.json`](proposals/puzzle_bc_assignment_b_ordinary_manipulation_addendum_20261206.json).
The user approved that exact membership on 2026-12-06. It remains separate from
recovery labels and is approved for ordinary behavior-cloning actions only;
annotation-tuning use is excluded. Its four source files were re-hash-verified,
preprocessed into the dedicated external cache
`${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261206_cycle/v8/human_skill_batch_session01_ordinary_manipulation_addendum`,
and registered train-only in immutable v8 at
`data/splits/puzzle-bc-dev-2026-12-v8.json`. V8 preserves v7 and its five
validation episodes unchanged; it contains 47 train, five validation, and no
evaluation episodes. The cache's review approval is tied to the exact source
metadata/video/action hashes.

Collect a distinct recovery batch with one benign missed pickup or missed
seating followed by visible correction on each layout; do not deliberately
drop a cube into an unsafe location. Candidate event frames are timestamp
brackets, not exact action/render causality. All 12 Assignment B clips come
from one physical sitting and ordinary starts on four known layouts; each
layout has one clip per focus category. No start IDs, configuration
fingerprints, BSP hashes, or object/button pixel coordinates were recorded, so
the campaign adds no measured within-map spatial coverage or independent
evaluation.

Input release and virtual-device detach succeeded for all 12 runs. Ten cleanup
records verified menu return, including the final run. The first two records
lack a Source disconnect acknowledgement before timeout, so their menu return
is unverified even though input release succeeded. No further live check was
run. Full per-episode hashes, action counts, candidate event frames, and cleanup
status are in [`puzzle_bc_dataset_statistics_20261201.json`](reviews/puzzle_bc_dataset_statistics_20261201.json).

#### Assignment B.2 — interaction-recovery correction clips (4 clips)

**Status (2026-12-04): recorded, reviewed, approved train-only, cached, and added to immutable v6.**
The batch contains one clip each on `dev01`–`dev04` from physical session
`interaction-recovery-20261202-s02`. The review found visible missed-pickup
corrections on `dev01` and `dev02`, and missed-seating corrections on `dev03`
and `dev04`. The exact hashes and event-frame brackets are in
[`puzzle_bc_human_recovery_session02_train_proposal_20261202.json`](proposals/puzzle_bc_human_recovery_session02_train_proposal_20261202.json).
The user approved this exact-hash proposal for behavior-cloning training only
on 2026-12-04. Membership and cache fingerprints are recorded in
[`puzzle_bc_human_recovery_membership_20261204.json`](reviews/puzzle_bc_human_recovery_membership_20261204.json).
The original v5 split remains unchanged; v6 adds the four clips to train and
leaves the five development-validation episodes untouched.

An earlier dev01 attempt, `episode_20261202_204505_187729`, is excluded: FFmpeg
failed to finalize the video (exit 255). Preserve it under `invalid/` for
provenance; do not cache it. All four accepted capture files are structurally
valid, with 1,725 aligned frame/action rows total, contiguous frame indices
and ordered frame IDs, increasing sample times, no reused frames, and no input
discards. Cleanup released input and detached devices on all four completed
attempts. Menu return was verified on three; dev02 did not receive a Source
disconnect acknowledgement before timeout. The final dev04 cleanup separately
verified return to the menu.

Future recovery batches should use the examples below as acceptance criteria.
Target missed pickups and failed seating across different layouts, but record
a naturally occurring failure if a planned miss would be unsafe or visually
ambiguous.

**What counts as a recovery example:** show the initial attempt and enough
context to see why it failed, then show a changed corrective action and the
result. For a missed pickup, the cube remains on the floor after the first
`use` attempt; the player then changes aim or position, tries again, and the
cube visibly attaches to the carry beam. For a missed seating, the cube is
carried to a safe spot beside the button, the first placement leaves it off the
pad and the button inactive, then the player picks it up, realigns it, and
places it on the pad so activation is visible. Keep the cube on safe floor;
never drop it into a pit or inaccessible location. A second press without a
visible failure and corrective behavior is not a recovery demonstration.

Keep 5–10 seconds before the failed attempt and 5–10 seconds after the
correction/outcome. Press `K` after the result is visible. A clip qualifies for
recovery review only when video and action history show the failure, changed
correction, and outcome; a successful puzzle outcome or `--skill-focus` tag
alone is insufficient. Allow about 20–30 minutes. The completed command used
one process per map, `--episodes 0 --max-attempts 1`, a shared collection
session ID, and a distinct per-map `--episodes-root`.

#### Recovery recording batch — completed 2026-12-07

The assigned four-map recovery sitting is complete. Session05 dev02–dev04 each
show a failed initial seat, changed re-grasp/alignment, and later activation;
these are supported recovery examples. Dev01 does not clearly show a failed
interaction followed by a changed correction and remains ordinary manipulation
only. The three stable-placement clips from session04 and the four session05
clips are registered train-only in v9 under exact-hash approval. Their batch
does not add validation, independent-evaluation, or sealed examples. Do not
request a dev01 recovery replacement unless later evidence isolates a
recovery-specific weakness; v9 currently identifies release action selection
as the concrete gap. The next controlled model comparison uses the approved
v9 action data and does not wait for more recordings.

The commands below are retained as a record of the completed assignment. Each
invocation was bounded to one finalized attempt; incomplete attempts were
retained for review rather than silently retried or promoted to positive
recovery labels. A recovery label still requires the initial failure, changed
aim/position or carry alignment, and observable result. The terminal dev01
sequence did not satisfy that visual acceptance criterion.

```fish
set session human-curriculum-devtrain-s05-recovery

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev01 \
    --episodes 0 --max-attempts 1 --duration 120 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus interaction_recovery \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session05/recovery/dev01

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev02 \
    --episodes 0 --max-attempts 1 --duration 120 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus interaction_recovery \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session05/recovery/dev02

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev03 \
    --episodes 0 --max-attempts 1 --duration 120 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus interaction_recovery \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session05/recovery/dev03

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev04 \
    --episodes 0 --max-attempts 1 --duration 120 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus interaction_recovery \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session05/recovery/dev04
```

Budget about 30–45 minutes including setup and review markers. Keep the player,
cube, and pad visible during the failed attempt and correction where possible;
avoid cutting away immediately after the corrective action. Acceptance requires
aligned, ordered video/action records; 5–10 seconds of preceding context; a
visibly failed first attempt; a materially changed corrective action; and an
observable result (cube attached after a corrected pickup, or sustained button
activation after a corrected placement). Mark unclear clips as ordinary
manipulation or excluded, not recovery. This batch can enter the next
progressive training cycle after integrity/behavior review and separate
train-only membership approval; it does not wait for the full per-chamber
quotas.

#### Deferred recovery replacement for dev01

Do not replace session05 dev01 now. The v9 coarse result did not identify a
recovery-specific failure; its concrete failure is missed release selection
(0/6 release events). Finish the matched fine-phase comparison first. If later
event evidence isolates recovery recognition, record only one dev01 example,
not another four-map batch. A valid example must show either (a) a first
pickup that misses with the cube remaining on the floor, followed by changed
aim/position and successful pickup, or (b) a placement that loses button
activation with the cube visibly off the pad, followed by re-grasp, changed
alignment, and sustained activation. A second `use` press without a visible
failure and changed behavior is not recovery. If no naturally safe miss
occurs, record ordinary manipulation and do not stage a risky drop.

```fish
set session human-curriculum-devtrain-s06-recovery-dev01

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev01 \
    --episodes 0 --max-attempts 1 --duration 120 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus interaction_recovery \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session06/recovery/dev01
```

If eventually authorized as useful, budget 10–15 minutes. Keep a failed attempt
if the correction does not succeed; it can be reviewed as a negative example,
but still needs exact-hash train-only approval. A positive recovery label
requires aligned ordered frames/actions, visible failure, materially changed
corrective behavior, and visible pickup or sustained placement outcome.

The four Assignment B.2 clips described above were approved train-only and
added as one session group in immutable v6. The four earlier Assignment B
clips are approved for ordinary manipulation in v8, not as recovery; their
approval excludes annotation-tuning use. Any future recovery clips need their
own behavior review and hash-pinned membership approval before caching.

#### Targeted-clip path into training

Keep these captures in their original outcome folders. Review video, ordered
action rows, the intended event, and the preceding context; media integrity and
`--skill-focus` do not establish that the intended skill occurred. Preprocess
reviewed candidates into a dedicated skill cache. Preserve one stable session
ID across that sitting's map-specific invocations. To fit any candidate, obtain
hash-pinned training-membership approval, then create a new version of the
puzzle split that retains all prior versions (currently v1–v9) and registers
the skill cache under its own non-`base` `cache_group`, with each capture
assigned `train` and its actual session ID. Keep all existing split versions
immutable and keep development-validation or independent-evaluation sessions
out of this extra training group. The training CLI accepts an extra cache only
when its episode IDs and group are registered in the selected frozen split;
pass that cache through
`--train-extra-cache-dir`. This preserves provenance and prevents a focused
clip from entering the learned cohort merely because it has clean media.

#### Assignment C — sealed session-independent evaluation (8 demonstrations)

This assignment is separate from Assignment A session02: session02 is the
same-layout development-validation set and may inform model decisions. Record
Assignment C only after the model/checkpoint, action decoding, scoring code, and
any decision thresholds for that evaluation have been frozen. Do not inspect
clips for annotation-driven tuning or use them for fitting. The four map
configurations are represented in training, so this measures transfer to new
human sessions on known layouts; it does not measure unseen-layout
generalization. Keep `eval01` sealed and untouched.

Record one `goal_reached` episode on each of `dev01`–`dev04` in each of two
separate physical sittings (eight successful episodes total). Use the same
session ID across the four map-specific invocations within a sitting, and a new
ID for the second sitting. Each map command allows at most three finalized
attempts; failed and timed-out captures remain in the evaluation candidate
root and must be retained for outcome accounting. If a map does not reach its
success target within the cap, stop that sitting's command for the map and
report the partial result rather than rerunning it under a different session
ID. No custom starts are needed for this known-layout evaluation.

Run the following loop once per physical sitting, replacing `session_id` and
`session_root` with the values shown below. Start from the Portal 2 main menu.
Do not combine the two sittings.

```bash
set -euo pipefail
session_id=human-puzzle-independent-eval-s01
session_root=model_attempts/puzzle_bc_independent_eval_v1/session01
maps=(shionn_cube_layout_dev01 shionn_cube_layout_dev02 shionn_cube_layout_dev03 shionn_cube_layout_dev04)
for map in "${maps[@]}"; do
  .venv/bin/python record_dataset.py \
    --map "$map" --episodes 1 --max-attempts 3 --duration 180 \
    --ordered-camera-frames --log-puzzle-progress \
    --collection-session-id "$session_id" \
    --episodes-root "$session_root/$map"
done
```

For the second physical sitting, set `session_id=human-puzzle-independent-eval-s02`
and `session_root=model_attempts/puzzle_bc_independent_eval_v1/session02`.
The commands passed offline argument validation on 2026-12-01; this did not
launch Portal 2 or validate capture, event emission, or cleanup. After the
checkpoint and scoring freeze, review each retained attempt for integrity and
independent outcome labels, then create a hash-pinned evaluation-only proposal.
Do not cache these clips into any training group. Report results by map and
session, including failures and missing success targets. The later autonomous
gameplay evaluation still requires its own live authorization and must use the
frozen learned policy to make meaningful actions.

**Current human recording order (updated 2026-12-10):** the focused session06
release/recovery batch is recorded and its exact-hash train-only membership is
pending approval. The eight Assignment B clips and four Assignment B.2
recovery clips remain train-only in v5/v6; the four earlier recovery-intent
clips are ordinary manipulation only. The session03 examples and the seven
session04/session05 clips are reviewed and approved train-only in later
immutable splits. Session04 supplies three stable detached placements;
session05 dev02–dev04 supply three visible failed-seat corrections. Session05
dev01 remains ordinary manipulation because the recording does not establish a
failed interaction followed by changed corrective behavior. Do not ask for a
dev01 replacement now: neither the v9 training results nor the Dec. 8 live
diagnostic isolate a recovery-recognition failure. In the Dec. 8 run, the
learned policy picked up and carried the cube to a visually plausible pose over
or beside the visible red pad. It kept the cube tethered, emitted no `use` in
the late apparent placement interval, and its raw interaction score remained
below 0.086; exact pad contact is uncertain. This identifies release action
selection as the current failure while leaving data insufficiency unresolved.
First compare the already approved data/model arms when training is explicitly
resumed. If later evidence isolates recovery recognition, use the existing
dev01 recovery assignment below: retain 5–10 seconds of context, show the cube
remaining on the floor after a missed pickup or the button inactive with the
cube off-pad after a failed seat, then show materially changed aim/position or
re-grasp/alignment and a visible corrected outcome. A second `use` press alone
does not qualify. Keep unclear clips as ordinary manipulation or exclude
them. Assignment C remains sealed until the model, decoder, and scoring
procedure are frozen; it does not gate training or exploratory diagnostics.
The missing named-start recording remains worth locating for
configuration-level coverage but does not gate the next model comparison.

## Capability coverage plan

| Capability | Existing usable evidence | Missing coverage and proposed environment variation | Collection / annotation | Evaluation, split and dependencies | Target |
|---|---|---|---|---|---|
| Teacher approach, pickup, carry, placement, exit | Human pilot and several full solves; frozen and diagnostic teacher indices. `shionn_cube_button_v1` has a 4/6 frozen-bundle result. | Repeat from varied headings/distances, and object positions on both sides. Current teacher fails mainly at pickup aim, pad cue loss and exit reacquisition. | Use the calibrated teacher with its exact fingerprint; initially 5–10 valid attempts per development layout, retaining every failed attempt. Index automatically; visually audit pickup, release and persistent activation. Add human demos for states teacher cannot safely reach. | Compare stages by layout/start; reserve a full layout/session group. Depends on reproducible layout configuration. | Ongoing through December. |
| Object detection and state | Cube heatmap has 18/18 visible recall and 16/18 bearing within 16 px on exposed footage. Color pad and exit cues are hand-designed. Held/settled/activated examples exist in human videos. | Independent layouts, partial occlusion, red distractors, pad behind/left/right, open/closed/absent exit, and cube held versus grounded. | Reuse existing recordings first. Review 120–200 frames from ≥3 train sessions and ≥2 development sessions; label category, center/bounds, visibility/occlusion, state, absent/uncertain. Do not convert uncertain views into coordinates. | Per-session recall, bearing error, absent false positives, state confusion and latency; no neighboring frames across split roles. Requires varied views, not left-action demonstrations. | November–December. |
| Persistent awareness and exploration | Recurrent policy/memory exists; chamber-specific detectors and bounded scan rules exist. No integrated multi-object memory/exploration success is established. | Objects initially unseen, target leaving view, carried-cube occlusion, camera turns, and reacquisition from different headings. | Record complete sequences including all camera/action history. Annotate object visibility and last reliable bearing/state, plus confidence/uncertainty; retain unknown where location cannot be judged. Generate via varied starts and bounded scans; human input only for labeling ambiguity. | Measure discovery rate/time, reacquisition after occlusion, false reacquisition and calibration of confidence on held-out layout/session groups. Depends on environment variation. | December–January. |
| Learned manipulation | General CNN/GRU imitation stack and visual-goal components are implemented. Puzzle GRU phase head is offline. No learned puzzle manipulation success is verified. | Diverse approach directions, left/right target relations, pickup readiness positives/negatives, carrying, placement attempts, successful and failed interaction states. | Candidate first cohort: 20–40 complete teacher/human episodes over ≥4 layouts and ≥2 starts/layout, plus reviewed state annotations. Do not force every action class per layout; deliberately ensure both turn directions, waits, movement starts/stops, interactions and recovery across the cohort. Estimate 1–2 hours review after automated indexing. | Split by whole configuration/session (at least one layout group untouched). Evaluate offline only as triage; require live pickup, carry, stable placement and activation. Depends on reproducible layouts and teacher-index provenance, not the old steering pilot. | December–January. |
| Corrective imitation | Human correction capture and supervised recovery tooling exist; prior left/right readout lacks trustworthy left support. | Policy mistakes and low-confidence/occluded states across varied layouts, not just one pad bearing. | Once a learned policy reaches useful states, record teacher/human corrections with preceding context and exact action timing; validate alignment, and fit only development groups. Collect 5–10 corrections per recurring failure mode as an initial development target. | Add corrections only to development groups; compare matched held-out recovery and task metrics. Human intervention is needed only where the teacher cannot reach or safely correct the state. | After a competent learned baseline. |
| RL fine-tuning | Portal event/reset instrumentation exists; no verified Gym interface, reliable high-throughput reset, or RL rollout pipeline. | Bounded approach, pickup, placement or reacquisition states with randomized layouts and starts. | First measure reset/episode throughput, action repeat and observation latency. Use engine events for reward/termination in harness only; test for repeated-use/drop reward exploits. | Start only from an imitation policy that works on the selected skill. Compare against fixed teacher on matched resets and held-out configurations. Hardware: RTX 4060 8 GB; do not assume unlimited gameplay throughput. | Assess in January; optional before March. |

Initial counts and dates are planning targets, not external submission rules.
Adjust them after measuring teacher throughput, layout validation, annotation
cost and the March deadline. If safe object placement cannot be produced from
existing geometry, request manual Hammer work only after giving exact entity,
dimension, wiring and validation specifications. Do not stop independent work
while waiting for map construction.

### Button landmark detector data requirement

The current floor-button cue selects the largest red connected component.
Reviewed interaction frames show that cube-top details can pass the shape
filter, distant pads can split into separate components, and close pad/cube/beam
regions can merge. The qualitative files
`docs/experiments/cube_detection/button_start_frame_visual_labels_20261128.json`
and `button_candidate_visual_review_20261128.json` do not provide continuous
ground-truth centers and both explicitly remain unapproved for detector
training. No reliable screenshot-only cue is established for the ambiguous
views, so do not change controller selection from those labels alone.

The next detector comparison should use the existing
`scripts/diagnostics/train_button_heatmap.py` workflow with a new
`shionn_button_bearing_review_v1` manifest. The trainer requires hash-pinned
videos grouped by complete session into `train` and `evaluation`, with visible,
partial, absent, or uncertain frame labels; visible/partial frames need a
reviewed normalized pad center. Build an initial 120–200-frame set across at
least three training sessions and two development sessions, including distant
and close pads, cube/beam occlusion, red distractors, and genuinely absent or
out-of-view pads. Compare visible bearing error and recall plus false positives
on absent frames against the existing color baseline. Keep it offline and
research-only. The named-start recording candidate, if located, remains
validation-only; do not use `eval01` or move any reserved evaluation clip into
training. A detector-only membership proposal pins 11 train clips, 4 evaluation clips,
150 candidate frame indices, and 5 train / 2 evaluation session groups in
`docs/proposals/button_heatmap_data_proposal_20261129.json`. The user approved
these exact hash-pinned roles on 2026-11-30. Visibility triage for all 150
samples is in `docs/reviews/button_heatmap_visual_triage_20261130.json`: 39
visible, 62 partial, 42 absent-from-view, and 7 uncertain after source-frame
corrections. All 15 video hashes and frame counts match the proposal and all 150
selected frames decode. Thirty-nine visible centers were annotated; partial
frames without a defensible complete center and uncertain frames were excluded
from localization loss. The prepared manifest is
`docs/experiments/cube_detection/button_heatmap_feasibility_v1.json` (59 train
frames: 32 visible / 27 absent; 22 evaluation frames: 7 visible / 15 absent).

One 180-step CPU fit of the existing `CubeHeatmap` was compared at threshold
0.5 with the classical color baseline; see
`docs/reviews/button_heatmap_feasibility_20261130.json` and the generated
`model_attempts/button_heatmap_feasibility_v1/` artifacts. On the small holdout,
the heatmap detected 7/7 visible frames and had 0/15 absent false positives,
but localized only 3/7 within 16 output pixels (median detected error 24.16 px).
The color baseline detected 4/7, localized 4/7 within 16 px (median error
0.945 px on detections), and had 0/15 false positives. Median latency was 6.23
ms for the heatmap versus 1.19 ms for color. Decision: retain the learned
checkpoint as research-only; do not integrate or promote it. The recall gain
came with materially worse bearing localization, and the evidence is too small
for generalization. The two evaluation session groups and repeated room
geometry permit feasibility screening only. A future detector cycle needs a
specific explanation for spatial mislocalization and additional diverse
annotations; do not threshold-tune on these evaluation clips or repeat a fit
without that hypothesis.

A visual pass at one frame per second through the two approved Nov. 29
train-role human clips found candidate ranges in both videos. In `dev01`, frames
48–312 show the pad at distant-to-near bearings; 336–360 show a right-edge
clipped pad; 384 shows it beside the held cube; 408–456 are partly occluded or
merged; and 480–504 show exit views without a visible pad. In `dev02`, frames
48–240 show the pad, 264–312 show it clipped at the left edge, 336–360 show no
pad, 384–456 are increasingly occluded by cube/beam/foreground, and 480–504
show exit views without a visible pad. These sampled frames are candidates for
individual annotation only; they do not label the intervening frames or prove
that an occluded pad center can be estimated. The two clips remain training
material under their existing approval and cannot serve as independent
evaluation sessions.

## Initial chamber family proposal

Begin with the existing simple one-cube, one-pressure-button, one-exit room.
First determine whether its clear floor area supports legal entity placement
variation. The pinned candidate manifest defines four deterministic
development layouts (baseline, mirrored left/right, and two diagonal
arrangements) and one reserved fifth arrangement. They vary object placement;
they do not yet vary player start or heading. Add those conditions only after a
repeatable reset mechanism is verified. This is a proposal pending geometric
and live-solvability checks, not a claim that the layouts already work.

`scripts/preparation/generate_cube_button_layouts.py` accepts a source-hash-pinned layout
manifest and emits separate VMFs plus provenance sidecars. It rewires the
chamber to the separate `shionn_layout_events.nut` functions, preserving the
frozen teacher's installed `shionn_events.nut`. The candidate set is in
`configs/cube_button_layouts_v1.json`; all five candidates compiled through
VBSP/VVIS/VRAD and were installed under new map names. Their status is
`compiled_installed_pending_live_validation` in
the workstation-local layout install manifest (not published with this research context). On
2026-11-24 each of the four development maps received one valid, fingerprinted
teacher smoke attempt. All loaded, spawned, emitted `chamber_ready`, and passed
capture/focus/input checks. `dev01` and `dev03` reached cube pickup; `dev02`
stopped at pickup aim and `dev04` lost the cube target before pickup. No attempt
reached button activation or exit traversal. Sampled frames showed no obvious
spawn clipping or missing geometry; this does not prove collision clearance,
button operation, reset repeatability or full mechanical validity. The fifth
`eval01` remains reserved and untouched. Compile success and smoke attempts are
not sufficient to mark any layout ready for automated collection.
`configs/registered_starts_v1.json` and `configs/cube_approach_starts_v1.json`
are not verified varied object-placement resets. Extend the versioned manifest
with verified bounds, start/camera conditions and compiled BSP hash. The
current generator checks source identity, coordinate syntax/range, duplicate
map names and minimum cube-button separation; it does not validate collision
geometry. Preserve source maps and the frozen teacher. Compile under unique
map names and verify start, pickup, button activation, goal/failure events,
hand-solvability and repeatable reload before collection. Use separate
geometry maps only when the existing room cannot produce useful spatial
diversity.

Current authoring steps and local compiler/game paths are documented in the
[chamber authoring guide](guides/CHAMBER_AUTHORING.md). No repo VMF source or
verified configurable family is currently available; installed
`goal_choice_v1.vmf` is the hash-pinned candidate source, but its runtime
entity clearance and variations remain to be validated. No manual Hammer
request is needed until that inspection shows the existing room insufficient.

## Human recording queue

### Completed — standard-spawn development-layout validation (2026-11-28)

The human recording batch completed one full solve on each development layout.
All four original captures remain unchanged under
`model_attempts/human_layout_validation_v1/goal_reached/`; the two failed
camera-sampling attempts remain under its `invalid/` directory. The first
placement on `dev03` did not seat; the demonstrator picked the cube up and
realigned it. Preserve that corrective segment as successful development
evidence.

| Layout | Episode | Ordered frames | Action/video frames | Event milestones |
|---|---|---:|---:|---|
| `shionn_cube_layout_dev01` | `episode_20261128_122854_606432` | yes | 286 / 286 | pickup, button activated |
| `shionn_cube_layout_dev02` | `episode_20261128_122912_334924` | yes | 302 / 302 | pickup, button activated |
| `shionn_cube_layout_dev03` | `episode_20261128_122930_668387` | yes | 306 / 306 | pickup, corrective re-pickup, button activated |
| `shionn_cube_layout_dev04` | `episode_20261128_122949_081027` | yes | 304 / 304 | pickup, button activate/release/reactivate |

All four metadata files say `capture_valid=true` and `goal_reached`; frame IDs
are contiguous, sample times increase, decoded videos are 24 FPS, and each BSP
SHA-256 matches its layout installation record. The offline capture reviewer
found candidate transition anchors. A chronological 4 fps visual overview, screenshots at all 629 distinct
action-run starts, targeted intermediate frames, and a full 24 FPS contact-sheet
review paired with all 1,198 action rows support the visible progression. No
obvious large-scale action/video phase mismatch was seen. This review does not
establish exact input-to-render timing, individual action causality, or every
continuous action effect. The third episode's repeated pickup is intentional per the
user; preserve the failed first seating, pickup and realignment segment.
The user confirmed on 2026-11-29 that all four episodes were recorded by them
in one session. This is review-level provenance in the audit; raw capture
metadata remains unchanged and has no embedded demonstrator or session ID. The
user separately approved these four hash-pinned episodes for development-only
training. Their approval is recorded in the proposal and derived cache metadata,
not by rewriting the raw recordings.

A source-hash-pinned input-window audit found that on 1,191/1,198 rows the
camera frame's complete-receipt time falls between adjacent input-snapshot
bounds. Median receipt-to-next-snapshot-start was 9.7 ms in `dev01` and about
28.7–29.4 ms in the other three clips; maximum sampled-frame age was 25.9–58.0
ms. The CSV records snapshot-call bounds, not individual input-event times, and
frame receipt is not exposure time. This supports the existing ordered-frame
integrity check but does not establish same-frame action causality or a fixed
shift. Do not relabel, shift, or split the human actions based on event receipts;
see the [input-window timing audit](reviews/human_layout_validation_v1_timing_20261128.json).

An initial-view audit at video frame 48 found the cube and button visible in
all four standard-spawn clips. `dev01` and `dev03` show the cube left and
button right; `dev02` and `dev04` show the reverse. The first logged forward
action precedes the first `mouse_dx` correction in each clip; both correction
signs occur across the cohort, but these are not turn-before-movement examples
and do not cover initially off-screen targets or varied player starts. Target
the next assignments at those missing behaviors rather than repeating only the
already represented bearing arrangements. Per-episode frame/action references
are in the [capture audit](reviews/human_layout_validation_v1_audit.json).

The old standard-spawn captures have no embedded demonstrator source or
`collection_session_id`. The user confirmed that all four were theirs and came
from one session; this is recorded as review-level evidence in the audit, not
backfilled into source metadata. Keep them grouped as one session, preserve the
raw files unchanged, and do not split them as independent sessions.
Future human recordings now receive `source`, `action_owner`, a
recorder-session UUID, `training_approved=false`, and a pending-review dataset
role at capture time. Preprocessing now preserves those provenance and
configuration fields in cached metadata and pins source-metadata, source-video,
and source-actions hashes. Cache preprocessing also marks any source under
`model_attempts/` as development-only and pending unless its source metadata
explicitly approves it. Split generation, the trainer, and shared frozen-split
verification reject `training_approved=false`, including `--unfrozen-split` and
custom experiment training paths. A reviewed cache-level
approval must identify the reviewer, date, evidence, and all three exact source
hashes; it leaves the source recording metadata untouched. Changed media with
verified prior hashes forces a cache rebuild and fresh review, with the
existing cache marked pending before arrays are replaced. Older caches without
creation-time media hashes are marked `legacy_unverified` rather than claiming
that their arrays match current source files; `--overwrite` can rebuild and
verify them. The default frozen manifest still controls normal membership for
legacy entries. The shared `FrozenSplit.verify_cache` path also rejects entries
that are explicitly pending, covering custom training scripts that use frozen
cache groups directly. This prospective metadata change does not rewrite raw
provenance for the existing human cohort. Their raw artifact hashes, installed
BSP fingerprints, invalid retry
reasons and frame-alignment review candidates are recorded in the
[read-only capture audit](reviews/human_layout_validation_v1_audit.json). The
audit confirms byte-level video/action/metadata identities, ordered transition
candidates, full-frame contact-sheet review scope, and the user-confirmed shared
session grouping; it does not establish exact action causality or the effect of
every continuous action. Original recording metadata remains unchanged; the
separate development approval is bound to hash-verified cache metadata and the
frozen split. Preserve `eval01` as held out.

### First cube-manipulation BC pilot — approved and offline fit completed

`docs/proposals/puzzle_bc_data_proposal_20261129.json` records the user's
2026-11-29 approval of both hash-pinned cohorts for a development-only fit. The
versioned membership is `data/splits/puzzle-bc-dev-2026-11-v1.json`: four human
episodes from one user-confirmed session and 19 teacher episodes are training;
the separately collected `fingerprinted-teacher-Nov24-Js4HWF` session is the
single development-validation group. Eleven legacy teacher recordings remain
training-only because their original session/configuration fingerprints are
unavailable. `eval01` and sealed assessment data are excluded. Approval is
bound to cached metadata, video, and action hashes; it does not authorize
checkpoint promotion or live deployment.

The human captures are valid complete episodes across four installed layouts,
with one source session and reviewed frame/action structure. They are not
independent-session evidence. The teacher index adds 20 review-ready recordings
(9 full solves, 11 placement-only, 11,571 action ticks); video/log hashes and
the one-warmup-frame mapping were reverified. The audited converter
`scripts/preparation/convert_teacher_puzzle_episodes.py` converted all 20
teacher sources. The 24 episodes were preprocessed into
`data/datasets/puzzle_bc_dev_20261129/base`; source hashes verified and cached
array lengths match metadata before approval was applied to cache metadata.

The initial experiment uses screenshot-derived 12-channel frames, GRU internal
state, binary movement/interaction heads and binned mouse deltas. Human/teacher
actions supervise behavior; engine events remain external labels/evaluation.
The fixed cube-to-button objective is constant, so this pilot does not claim
generalized goal selection or unseen-layout competence. The
`RecurrentBinnedPolicy` baseline completed three epochs on the RTX 4060 using
the 23/1 split, uniform sampling, 256-unit GRU, eight-step sequences and four
burn-in frames. Validation loss fell from 2.053 to 1.864 to 1.771. The held-out
episode has 707 usable frames but only 89 sequence chunks; it contains no
positive labels for A/S/jump/fire and only one D and two use positives. Thus
their high raw accuracies are majority-class behavior, not evidence of useful
interaction control. Forward balanced accuracy is 0.567 (18 predicted-positive
frames versus 92 positive labels); mouse-bin agreement is 0.557 for dx and
0.874 for dy. These metrics are teacher-forced offline diagnostics on one
session, not independent evaluation or gameplay success. Checkpoints and epoch
metrics are under
`model_attempts/puzzle_bc_dev_20261129/recurrent_baseline/checkpoints/`.
The initial 12-clip phase pilot was followed by a masked-label comparison on
the full 24-episode approved split: all 23 training episodes contribute action
loss, while 13 visually reviewed full solves contribute phase loss and 11
placement-only clips receive no phase labels. With the same frozen CNN trunk,
seed and six-epoch schedule, the baseline's single-episode validation action
loss was 1.323; the progress model's action-only loss was 1.312 and its
sequential phase accuracy was 99.3% on 707 frames. Stage-wise action agreement
was mixed, and both models missed the two positive `use` rows; the progress
model predicted none of the 15 carry-phase forward positives. These results do
not establish interaction competence or gameplay benefit. Keep both models
research-only. See the complete configuration, output hashes and stage
metrics in `docs/reviews/puzzle_phase_fullsplit_20261129.json`; raw offline
replays and checkpoints are under
`model_attempts/puzzle_phase_fullsplit_20261129/`.

A follow-up `--binary-class-weighting balanced` run applies the existing
per-action class weights. On the same held-out video it recovered all 92
forward labels and one of two `use` labels, with 107 forward false positives
and four false `use` predictions. Since this is one episode and the global
weights also change several other heads, it does not support live control.
Keep the checkpoint research-only; the complete comparison is in
`docs/reviews/puzzle_phase_weighting_20261129.json`.

The two user-approved supplemental clips were then added train-only through
the separate cache group and split v2. Matched six-epoch baseline and progress
fits both used all 25 training episodes and retained the same single teacher
validation episode. Action-only validation loss was 1.313 for the baseline and
1.304 for the progress model; both still missed both validation `use` labels,
and stage movement results were mixed. See
`docs/reviews/puzzle_phase_human_v2_20261129.json`. A use-specific positive
weight override is being tested against the same progress model; the newer
human clips remain action-only in this fit, although reviewed visible-held and
open-exit boundaries are ready in
`data/annotations/puzzle_phase_boundaries_fullsplit_v2_reviewed_20261129.json`.
After the four approved Assignment A session01 clips were added train-only to
December split v3, their visible-held/open-exit boundaries were reviewed and
added in
`data/annotations/puzzle_phase_boundaries_fullsplit_v3_reviewed_20261201.json`.
The v2 annotation map remains unchanged; the v3 review record is
`docs/reviews/puzzle_phase_session01_boundaries_20261201.json`. This adds
candidate recurrent phase supervision but does not justify an immediate fit;
the next planned skill batch and session02 validation should be reviewed first.

The reproducing command was:

```bash
.venv/bin/python record_dataset.py --no-launch --ordered-camera-frames --map shionn_cube_layout_dev01 --map shionn_cube_layout_dev02 --map shionn_cube_layout_dev03 --map shionn_cube_layout_dev04 --episodes 1 --duration 90 --log-puzzle-progress --output DP-1 --episodes-root model_attempts/human_layout_validation_v1
```

Expected effort is approximately 20–30 minutes for four successful episodes,
including reloads and retries. Captures stay under `model_attempts/` and are
development-only until video/action alignment, event receipt and capture
validity are reviewed. Do not train from them automatically. This assignment
validates mechanics and supplies positive manipulation examples; it does not
establish varied player-start positions.

### Supplemental assignment — recorded and approved train-only, 2026-11-29

This supplemental assignment is complete. It requested one standard-spawn
episode on each of `shionn_cube_layout_dev01` and `dev02`, without custom
position or angle commands. The cube begins visible in both starts, so these
are mid-episode look-away/reacquisition examples, not initially unseen-target
discovery or varied-start data. The dev01 clip contains a stationary turn-away
and return after initial movement; dev02's initial turn overlaps movement, with
a later camera return. Neither supports clean mouse-to-bearing calibration.
The user approved both for train-only behavior-cloning use under the
hash-pinned addendum. They are not validation data and must not be promoted or
live-deployed.

The two completed captures are approved by the user for train-only use after
the exact raw hashes, ordered action rows, decoded frame counts, and cleanup
sidecars were verified. They are isolated in
`data/datasets/puzzle_bc_human_reacquisition_20261129/` and registered as the
`human_reacquisition` train group in
`data/splits/puzzle-bc-dev-2026-11-v2.json`; the original v1 split and cache
remain unchanged. The first matched v2 fits used null phase labels for these
clips. A later screenshot-reviewed boundary fit added conservative
visible-held/open-exit labels, but did not improve held-out `use` predictions
or show consistent stage movement gains. Both clips remain train-only and
outside promotion, independent evaluation, and live deployment.
Shared human-session provenance is unconfirmed, and dev02 is mixed movement /
camera reacquisition rather than a clean stationary-turn pair. See the
hash-pinned approval record at
`docs/proposals/puzzle_bc_human_reacquisition_addendum_20261129.json`.

The two command blocks below were parsed and passed `validate_args()` against
the current recorder on 2026-11-29. This confirms their flags and pending roots
are valid; it does not verify a live netconsole connection or camera capture.
Because each command uses `--no-launch`, Portal 2 must already be running with
netconsole on port 8020. Both were run successfully; each recording cleanup
acknowledged the main-menu return.

```bash
.venv/bin/python record_dataset.py \
  --no-launch --ordered-camera-frames \
  --map shionn_cube_layout_dev01 \
  --episodes 1 --duration 90 --log-puzzle-progress \
  --output DP-1 \
  --episodes-root model_attempts/human_stationary_turn_reacquisition_v1/dev01
```

After the first run returns to the main menu, start the second map only as a
separate invocation:

```bash
.venv/bin/python record_dataset.py \
  --no-launch --ordered-camera-frames \
  --map shionn_cube_layout_dev02 \
  --episodes 1 --duration 90 --log-puzzle-progress \
  --output DP-1 \
  --episodes-root model_attempts/human_stationary_turn_reacquisition_v1/dev02
```

The dev01 episode `episode_20261129_132700_449245` is capture-valid and
goal-reached, with 515 ordered action rows and 515 decoded video frames at 24
FPS. Its early forward movement is frames 67–81; it then turns while stationary
at frames 90–106 and reverses while stationary at frames 257–277. The reviewed
contact sheet shows the cube/button view replaced by a wall view, then restored
by frame 280. This is useful camera-reacquisition context after moving into the
room; it does not demonstrate turn-before-any-movement from spawn.

The dev02 episode `episode_20261129_132748_541829` is also capture-valid and
goal-reached, with 523 ordered rows and 523 decoded frames at 24 FPS. Its first
turn overlaps forward movement at frames 73–88. A later stationary camera
correction precedes the target view returning by frame 321, but it does not
provide eight contiguous stationary action rows in both turn directions. Treat
this as mixed movement/camera-reacquisition evidence, not clean
mouse-to-bearing calibration. Their conservative phase boundaries were later
reviewed from screenshots and are recorded in
`data/annotations/puzzle_phase_boundaries_fullsplit_v2_reviewed_20261129.json`;
this review does not provide frame-exact action causality or independent
validation. The current split-v3 annotation map carries those earlier labels
forward and adds four visually reviewed session01 train clips; see
`data/annotations/puzzle_phase_boundaries_fullsplit_v3_reviewed_20261201.json`
and `docs/reviews/puzzle_phase_session01_boundaries_20261201.json`.

An earlier interrupted dev01 attempt,
`episode_20261129_132446_981924`, is invalid because ffmpeg failed to finalize
the video (exit 255). Exclude it. The two valid episodes have separate
invocation UUIDs in raw metadata. Their hash-pinned train-role approval is in
`docs/proposals/puzzle_bc_human_reacquisition_addendum_20261129.json`; it keeps
them together, records that shared human-session provenance is unconfirmed, and
excludes them from evaluation, promotion, and deployment. It is a proposal, not
an evaluation manifest. Approval was applied to derived cache metadata and
split v2 without rewriting raw recordings. The current installed BSP files
match the hashes in the original proposal, though capture-time BSP hashes are
absent.

### Next human assignment — named-start interaction validation candidate

The setup path now has query-level diagnostics and an 8-second bounded pose
stabilization window, with each console query capped at 2 seconds. Candidate
`cube_floor_y697_yaw270_v7` at `[320.0, 697.778564, 64.03125]` passed two-sample
pose restoration after two separate map loads on the BSP pinned by SHA-256
`d60fee0165612e5d38d10e06430e591aaa4fcbfe13c014a5ca72da5e724f7360`. The
focused ordered captures v15 and v16 show the cube and red pressure plate from
this heading, with open floor between them; the cube is partly behind the
portal gun. These checks establish repeatable pose restoration and visible
objects. They do not prove collision clearance or successful interaction.
Reproduction details and hashes are in
`docs/reviews/registered_start_candidate_v15_v16_20261129.json`.
Yaw 90 faced the closed exit. The yaw 0 capture was the desktop terminal and is
excluded from visual review.

The user reports that this assignment has been recorded. The expected output
root `model_attempts/human_named_start_validation_v1/` and recent episode metadata
remain absent from the current worktree. A targeted search of the checkout and
`${SHIONN_ARTIFACT_ROOT}/local_storage/model_attempts/` also found no matching
human episode; that external root contains only the automated v17 approach
recording. Do not issue a duplicate assignment. A targeted worktree search
found the earlier four-episode
`human_layout_validation_v1` cohort on `shionn_cube_layout_dev01` through
`dev04`; those Nov. 28 standard-layout episodes are not this registered-start
validation assignment. The completed v7 capture remains unlocated.
Automated named-start approach v17 reached `pickup_alignment_candidate` after 59
ticks, including 16 forward updates, then returned to the menu. Its video shows the
cube near the player and the pressure plate visible. This supports approach access
from the BSP-pinned pose but does not verify human pickup, collision clearance, or
full interaction reachability. Logs and verified cleanup are in
`model_attempts/named_start_approach_v17/`; the concise hash-pinned review is
`docs/reviews/named_start_approach_v17_20261129.json`. Locate the user's completed recording
before reviewing or preparing validation membership.

The assignment was one complete human episode as an **independent validation
candidate**. It must remain out of all training and promotion cohorts pending
visual review and a hash-pinned membership proposal. The task tests whether the
objects are actually reachable from this start and supplies an interaction-rich
held-out trajectory for offline model scoring. Do not inspect or use `eval01`.

Set `SHIONN_LOCAL_MAP_ROOT` to the workstation map directory; that BSP is
local-only and is not included in this repository. Run this command while
Portal 2 is at its main menu:

```bash
.venv/bin/python record_dataset.py \
  --no-launch \
  --map shionn_cube_button_v1 \
  --registered-start cube_floor_y697_yaw270_v7 \
  --start-config configs/cube_approach_starts_v8.json \
  --map-file ${SHIONN_LOCAL_MAP_ROOT}/shionn_cube_button_v1.bsp \
  --ordered-camera-frames --log-puzzle-progress \
  --episodes 1 --duration 180 --restart-delay 2 \
  --output DP-1 \
  --episodes-root model_attempts/human_named_start_validation_v1
```

During the recorder's five-second startup countdown, focus the Portal 2
gamescope window. Verify that the chamber view, rather than the terminal, is
being captured. Do not press movement or interaction controls until the runner
prints `--- STARTING RECORDING ---`; it restores the named start first. Then:

1. Pick up the ground cube.
2. Carry it across the visible floor to the red pressure plate and align it
   over the plate.
3. Release it, then wait long enough to see whether the plate activates.
4. If it misses, pick it up and realign it; keep each correction in the same
   episode.
5. Continue only until the goal event. The runner returns Portal 2 to the main
   menu and has only this one map configured, so it will not enter another
   chamber. Press physical K to stop early if the start appears unsafe or the
   cube cannot be reached; cleanup still releases input and returns to the menu.

Target: one goal-reached episode, retaining all failed/retried attempts. Allow
roughly 5–15 minutes depending on retries. This recording is for independent
held-out scoring of approach, pickup, carry, release, plate activation, and
full-solve behavior. It is **not** to be added to the training cohort. After
capture, inspect video/action alignment and cleanup first; then prepare the
exact hash-pinned validation proposal for user review.

### Waiting for chamber preparation

Do not record or inspect `shionn_cube_layout_eval01` during development. Keep
it held out until the evaluation protocol, training membership and scoring
freeze are reviewed. Additional geometry-specific demonstrations wait until a
layout requires correction or the four development maps prove insufficient.

### Optional additional coverage

After the first validated cohort, record two short development episodes for
each uncovered condition: cube initially outside view, button initially
outside view, and button reacquisition after the held cube masks it. Annotate
uncertain locations as unknown. This supplements coverage and does not block
teacher calibration or other skill work.

### Completed, awaiting validation

The two 2026-11-29 human episodes above have approved train-only membership,
verified capture integrity, and conservative screenshot-reviewed puzzle phase
boundaries. The phase-conditioned fit using those boundaries still missed both
interaction labels on the sole held-out teacher clip, so learned interaction is
not established. Keep the clips out of independent evaluation. The four
automated teacher smoke attempts are valid gameplay failures/stage examples,
not human demonstrations or positive placement labels.

An event-level sequential replay of the use-weighted checkpoint clarifies its
earlier frame metrics: its five predicted frames (130–134) form one continuous
key state, beginning two frames before the approach press at row 132. The
wrapper emits key transitions only on state changes, so this is one early
interaction event rather than four separate false presses. It misses the later
carry/place press at row 495; the unweighted model emits no use event. This is
still a single teacher-forced validation clip, not evidence of successful pickup
or release in gameplay. A frozen-state next-onset readout trained on all 25
approved v2 train episodes then replayed all 710 held-out screenshots from frame
0 and produced alert spans beginning 7 and 48 frames before the two presses; it
matched 0/2 events under the fixed 1–4-frame rule. The causal elapsed-time
baseline also matched 0/2, while the existing weighted action head matched the
approach press only. An earlier replay reset at the first non-idle action label
and is preserved as superseded evidence, not used for conclusions. Do not tune
this readout against the same validation clip. A fresh interaction-rich session
is needed to assess an alternative onset model. Full experiment details are in
`docs/reviews/puzzle_use_event_replay_20261129.json` and
`docs/reviews/puzzle_use_onset_readout_20261129.json`; the readout remains
separate from live inference.

## Automated collection workflow

The bounded calibration runner retains every attempt and writes a
session-scoped teacher index checked against a copied configuration manifest:

```fish
.venv/bin/python calibrate_puzzle.py --check
.venv/bin/python calibrate_puzzle.py --run --attempts 1
```

Live execution remains subject to its established authorization and host
preflight. For attempts from other wrappers, index only after each output
folder contains video, action log and copied fingerprint:

```fish
.venv/bin/python -m scripts.diagnostics.index_puzzle_teacher \
    --session SESSION_ID --expected-configuration PATH_TO_SHA256SUMS \
    --output /tmp/shionn-teacher-index.jsonl PATH_TO_ATTEMPT_FOLDERS
```

Do not fit invalid input runs, manual staging, slipped drops or unverified
states as positive imitation. Use failed episodes for recovery analysis.
Maintain original episode and frozen split membership.

## Historical evidence and limits

The reviewed action/video anchors below are retained for existing fixed-chamber
annotation work. Indices are zero-based; they identify candidate windows and
do not by themselves prove readiness, pickup, release or button activation.

| Session | Episode suffix | Use onsets | Distant/free | Visible held | After release |
|---|---|---|---|---|---|
| qYSsnu | `120423_039510` | 137, 203 | 110 | 154 | 212, 223 |
| qYSsnu | `120439_162233` | 145, 198 | 120 | 151, 158 | 214 |
| qYSsnu | `120455_508043` | 111, 153 | 85 | 117, 128 | 163, 177 |
| BV2kYV | `121012_109358` | 146, 203, 226, 255 | 130 | 154, 205 | 265, 275 |
| BV2kYV | `121030_817716` | 119, 147 | 90 | 125, 138 | 163 |
| BV2kYV | `121044_615537` | 121, 183 | 90 | 128, 158 | 192, 210 |

Correction episode `Ti017Z/122924_059940` includes use onsets 246, 297, 316
and 360; review the intervening release/recovery before assigning states.
Seven completed clips supplied successful-use anchors, but no verified
out-of-range use negatives were identified. The blue-ring component grew from
roughly 29–37 connected pixels in sampled spawn views to hundreds in some
pre-use views at 640×360. This is a view-sensitive alignment cue, not a
calibrated interaction-range label.

Historical readout details: the first three-way head was trained from six
historical full solves and compared with six placement clips on 303 eligible
frames. Its teacher turns were all right; readout agreement was 85.8% against
95.7% for the bearing-rule approximation, and it turned on all 43 teacher
neutral frames. Correction session ElEWS6 supplied 9 left, 69 wait and 14
right examples in the selected carry window. The corrected model improved
wait fit on that clip but reduced correct waits on the exposed historical
comparison. These results motivated further analysis at the time; they are not
current requirements for the project.

The fixed-chamber human clips `puzzle_demo.qYSsnu`, `puzzle_correction.Ti017Z`,
`puzzle_demo.BV2kYV`, and `puzzle_demo.P6T9Od` have been exposed in development;
they are not sealed assessment data. Existing screenshots can support model
debugging but do not provide independent layout generalization.

The November 24 teacher index has 20 unique `review_ready` rows: nine
full-solve episodes and eleven placement-only episodes. A read-only artifact
audit confirmed that all 20 indexed source folders, videos and `attempt.jsonl`
logs exist; every indexed video/log SHA-256 matches, and each log contains
action-bearing ticks and a summary (11,571 tick rows total). The episodes span
six session labels and five non-null configuration fingerprints. The 11
`legacy-november-development` episodes have no configuration fingerprint;
they remain useful for skill review but cannot support exact controller
reproduction. The newer nine-row fingerprinted group is across four session
labels and five configuration fingerprints. Older metadata also lacks some
collection-session IDs. A stricter group screen
fit three fingerprinted full solves and compared five placement clips (219
eligible frames): balanced recurrent steering agreement was 77.6%, versus
84.0% for the bearing rule. Adding the exposed ElEWS6 correction produced
74.4% on that screen; on exposed LH5QKH it got 2/6 left, 17/17 wait and 21/31
right. These are development diagnostics, not held-out evidence.

The later frozen early-floor batch summary recorded 3/5; together with the
preceding one-run session, that frozen configuration completed 4/6. Its
owner-local run summary is excluded from publication.
The isolated local-vertical launcher is a diagnostic variant and remains
separately indexed. QYSGdj's 377 carry labels contain 187 waits and 190 right
turns, no left turns. Probe-enabled runs QZS8Cy/xAHq7I and the later isolated
probe did not yield trustworthy pad-visible left labels. Detailed run-level indexes and scoring files are owner-local artifacts excluded
from publication; the preceding results are historical diagnostics, not a
reproducible current baseline.
- [cube-button operational history](guides/CUBE_BUTTON_PUZZLE.md)

The left-action deficit blocks only that specific horizontal readout as
currently formulated. Reassess its research value against object discovery,
goal-conditioned movement, pickup/placement decisions and occlusion recovery;
continue unrelated teacher, awareness and chamber work.

### Memory-aware carry live comparison — 2026-11-28

One exploratory matched pair used the same map (`shionn_cube_button_v1`),
checkpoint (`e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46`),
and standard spawn. Both attempts stopped at `pickup_visual_uncertain` after
about 8.2 seconds, with no completed puzzle progress. The memory run logged 198
ticks; cube reacquisition ran for 32 stationary mouse updates from tick 166 to
198, then the inherited local pickup uncertainty stop ended the attempt. No
button reacquisition occurred. In the baseline, the external puzzle event
reported `cube_picked_up` at tick 167, but the screenshot policy did not confirm
the lift before stopping. These single attempts are exploratory, not a
reliability estimate or proof of a memory benefit.

Review of the paired logs found the memory scan starting while the local pickup
controller was in its confirmation window (`near_frames > 0` / `pickup_wait`),
overriding its local action. `MemoryAwareCubeCarry` now defers cube scanning
through that window; focused offline tests cover local confirmation and the
post-use visual receipt window. The corrected
`scripts/analysis/analyze_visual_reacquisition.py` reads cube scan fields from
the parent memory record and reports when a base policy stop interrupts a
scan. Reanalysis reports 32 active scan ticks ending in
`interrupted_by_policy_stop` (`pickup_visual_uncertain`); baseline had no
memory scan. Sixty-two focused tests pass. This code correction has not been
live-compared. Portal 2 was returned to the main menu after the baseline; no
further chamber was entered.

Raw attempt logs and videos are under
`model_attempts/live_verification_memory_20261128/{memory,baseline}/`;
the offline summary is `docs/reviews/memory_aware_carry_live_20261128.json`.
