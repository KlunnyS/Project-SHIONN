# Cube-button puzzle operations

Use the installed Portal 2 map `shionn_cube_button_v1`. It has a weighted cube,
a cube-only floor button and an exit behind the controlled door. See
[chamber authoring](CHAMBER_AUTHORING.md) for the compile and event setup and
the [original chamber procedure](../archive/previous_roadmaps/MARCH_2027_PLAN.md#generate-the-draft-chamber)
for reconstructing the draft. Run commands from the repository root with Portal 2
open and netconsole available. Set the output to the gameplay monitor and use
standard WASD, Space, E and mouse bindings.

## Record and review demonstrations

With a clean spawn, confirm the cube is loose and the door is closed. For the
negative control, approach the door empty-handed and verify that exit remains
blocked. For the positive demonstration, pick up the cube, place it on the
button, release it, and exit. This command captures one successful episode.

```sh
capture_dir=$(mktemp -d model_attempts/puzzle_pilot.XXXXXX)
.venv/bin/python record_dataset.py --no-launch --map shionn_cube_button_v1 \
  --episodes 1 --duration 60 --log-puzzle-progress --output DP-1 --episodes-root "$capture_dir"
```

Run `.venv/bin/python -m scripts.review.review_puzzle_capture PATH_TO_EPISODE`. Verify the
video and action rows align. Mark visible pickup, carry, release, activation
and exit on video. Event receipt can lag visuals. Check drop and re-pickup
cases before assigning monotonic phase labels. Keep session, spawn and map
hash with the episode. Group whole episodes and nearby captures by session
for split review. Preserve the [frozen navigation splits](DATA_SPLIT.md) and
record new puzzle membership separately.

## Evaluate an existing policy

The example uses the deployed navigation checkpoint as a baseline. Use a
separate directory per run. Leave all human controls untouched during control.

```sh
eval_dir=$(mktemp -d model_attempts/puzzle_baseline.XXXXXX)
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
  --checkpoint models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt \
  --output DP-1 --virtual-policy-input --keep-focused --mouse-preflight \
  --max-seconds 60 --record-video --recording-dir "$eval_dir" \
  --log-file "$eval_dir/attempt.jsonl"
.venv/bin/python score_puzzle_attempt.py "$eval_dir/attempt.jsonl"
```

Review video and logs together for observation integrity, input ownership, and
the first failed transition. Record infrastructure-invalid runs with reasons.
Retain valid failures. Scoring checks pickup followed by sustained button
activation and exit. Video confirms placement, release and uninterrupted
autonomous control. Keep the map/checkpoint hashes and exact command with results.
Use the [delivery gates](../MARCH_2027_DELIVERY.md) and
[current queue](../NEXT_ACTIONS.md) to decide when to run a new evaluation.

## Carry and placement pilot

Two autonomous spawn attempts lifted the cube. The repeat confirmed pickup
from screenshots, providing the trigger for the carry-only integration.
The pilot retains the pickup path and uses the floor button's red area for
bearing. The score is based on component area and shape. Release distance
is represented by a visual candidate near the lower edge of the view,
not a measured distance. Glow near the gun supports continued held-state
confirmation. The controller pauses forward input when either cue is
missing and stops on persistent uncertainty or the movement budget. It also
stops after 12 same-kind motion updates without a visible change in a
background region outside the held cube.

Review of three clips per session showed the pad at the side of the display
on approach, then partially concealed under the held cube before release.
The lower image boundary is therefore included in the detector. Candidate
coverage was 30/54, 23/41 and 22/30 carry frames in development session
`qYSsnu`, and 76/97, 10/16 and 37/50 in comparison session `BV2kYV`.
These counts describe candidate coverage rather than labeled recall.
All sampled closed-door views rejected the button. On video playback the
placement rule found a candidate in all three development clips but in
none of the three comparison clips before their expert release. One stopped
when the carry glow was lost during the expert drop and re-pickup sequence. The orange cube cue with
loss of carry glow was visible 7–11 frames after the expert's final use in
all six clips. Independent chamber telemetry remains scoring-only. The
orange cue alone does not prove that the door opened.

Run one carry-only attempt from spawn in Fish with Portal 2 open:

```fish
set run (mktemp -d model_attempts/cube_carry.spawn.XXXXXX)
echo "$run"
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
    --cube-approach /tmp/shionn-cube-extent.JtaM4c/run/pilot.pt \
    --cube-sustained --cube-pickup-aim --cube-close-in --cube-autonomous-pickup --cube-carry \
    --virtual-policy-input --keep-focused --mouse-preflight \
    --hyprland-focus-guard --hyprland-confine-pointer --output DP-1 \
    --width 1280 --height 720 --max-seconds 40 --record-video \
    --recording-dir "$run" --log-file "$run/attempt.jsonl"
```

For a separately fingerprinted development probe of the observed pickup-area
miss, add `--cube-minimum-pickup-area 800`. The default remains 900; a non-default
value requires `--cube-autonomous-pickup` and is written to attempt metadata.
On 2026-11-29, a 900 px² reference attempt stopped at
`pickup_close_view_lost` when its local cue measured 892 px². A subsequent
800 px² pickup-only attempt reached screenshot-based pickup confirmation,
including held-cube glow and five lift frames; the independent VScript event
log recorded `cube_picked_up` at tick 146. A carry-enabled 800 px² follow-up
stopped earlier at `pickup_aim_lost_target` without pickup confirmation. These
single trials show that the lower gate can pass one near-threshold case; they do
not establish reliable pickup or its false-trigger rate. Keep the frozen
teacher at 900 px² and retain 800 as an opt-in setting. Details and hashes are
in the [pickup gate review](../reviews/pickup_area_gate_live_review_20261129.json).

### Guarding against off-center held contact

When `--cube-place` is enabled outside staged-contact mode, the runner enables
the edge-contact veto automatically. While the cube is still held, yellow
activation pixels are not sufficient for release if their center is more than
0.12 normalized image units from the visible red pad cue. This handles small,
fragmented red cues that previously bypassed the size-limited veto. A
2026-11-29 guarded run stopped at `placement_reposition_budget` with the cube
still held and made no placement release. Its held-contact counter stayed at
zero, so the run does not show the veto firing. The guard also does not solve
pad centering or placement. Keep the reposition stop bounded and record any
later release/activation result; see the
[guard review](../reviews/carry_edge_contact_guard_live_review_20261129.json).

### Optional early pad correction

Add `--cube-early-carry-correction` to an unstaged `--cube-place` carry run to
allow one turn and at most one lateral pulse when a wide, high-confidence pad
cue is exposed before close approach. The setting requires the baseline carry
offset and is recorded in attempt metadata. It remains opt-in: the Nov. 29
fixed-start trials repeatedly lost the fragmented cue, and a follow-up reached
close contact but stopped at `placement_reposition_budget`. The memory-aware
variant now continues from the specific repeated-correction occlusion stop; its
45-second run repeatedly returned a cue visually consistent with the same pad
fragment, but did not place the cube. These outcomes do not establish physical
alignment or a placement benefit. See the [correction and memory review](../reviews/early_carry_correction_memory_resume_20261129.json).

The same review records a later 800 px² carry attempt that picked up the cube,
reached the button area and logged two brief button activation/release cycles,
then stopped at `button_occluded_near_placement` with the cube still held. The
opt-in `--cube-pickup-local-aim` fallback was enabled but had zero active ticks;
that run does not verify its effect. The fallback requires two consistent local
blue centroids, detector confidence of at least 0.5, horizontal agreement with
the heatmap peak, and a vertical disagreement before it steers from the local
cue. It is disabled by default and requires both `--cube-autonomous-pickup` and
`--cube-pickup-aim`.

For a separate pickup-aim comparison, add
`--cube-pickup-vertical-deadband 0.045` with `--cube-pickup-aim`. The default
remains 0.035, and the non-default value is recorded in attempt metadata. A
reproducible fixed-observation replay on `JdhBAE` suppresses 28/68 nonzero
vertical commands and reduces command-sign reversals from 9 to 1. It does not
simulate changed gameplay frames and has not been validated live. Run this
comparison separately from the pickup-area change; see the [failure audit](../reviews/pickup_aim_failure_audit_20261124.json).

For the experimental uncertainty-aware button reacquirer, append
`--cube-visual-memory`. It observes the button cue during cube approach and
carry, keeps its last screenshot-derived bearing, invalidates that bearing
after an uncalibrated camera turn, and retains only a coarse look-back direction
for a bounded search. It also logs cube bearing, visibility, uncertainty, age,
and visually confirmed state transitions. While carrying, it refreshes the cube
bearing only when the existing held-ring continuity check passes. That update
uses an uncalibrated internal trust weight of 0.8, not a probability, and does
not change emitted actions. The variant now also uses cube memory during
approach: after the cube detector has stably acquired a cube, a detector loss
can trigger up to 48 stationary search turns before the base recovery budget
ends. This is limited to a previously tracked cube; initial search and
unacquired detections retain the base approach behavior. The current button
search allows at most 48 stationary turns after the cue has been missing for
three updates. An offline code-path audit found that the base carry's 16-miss
button budget previously stopped this variant before its 48-update scan could
finish. It now continues through that specific `button_occlusion_budget` stop;
other stop reasons and near-placement handling remain unchanged. This change was
not reached in the 2026-11-28 exploratory pair: the memory attempt entered cube
reacquisition for 32 stationary updates, then `pickup_visual_uncertain` stopped
it before button search. The baseline also stopped at pickup uncertainty,
although an external event reported pickup without screenshot confirmation.
This single pair does not establish benefit. Two earlier 24-turn button-search
builds confirmed pickup but failed to reacquire the button. A separate offline
review found that the look-back direction can change after each yaw update; the
reacquirer now latches its initial direction for a bounded four-phase stationary
sweep. That direction change has not been evaluated in a new live comparison.
Per-tick JSONL logs the latched scan
origin alongside button and cube reacquisition updates. See the [live
audit](../reviews/memory_aware_carry_live_20261128.json).
It does not use engine coordinates and does not change the frozen teacher.
Subsequent cube-policy attempt metadata now records whether this variant was
selected, the checkpoint SHA-256, and SHA-256 values for the runner and relevant
controller modules. Earlier attempt logs do not gain these fingerprints
retroactively.

The controlled button-loss probe is opt-in via `--cube-button-loss-probe` and
is a runtime diagnostic, not a teacher or learned-policy evaluation. On
2026-11-28, a matched pair on `shionn_cube_button_v1` used the same extent
checkpoint (`e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46`),
12 visible button observations, and a bounded seven-update mouse turn to move
the tracked pad out of view. Baseline `CubeCarry` stopped at 216 ticks after
pickup at tick 148; the first `MemoryAwareCubeCarry` build stopped at 245 ticks
after pickup at tick 162 after a stale `approach_stop` diagnostic interrupted
memory search. That diagnostic was corrected. A subsequent early-handoff run
passed the button-missing stop, reacquired the red pad at tick 239 after seven
active scan updates, and matched the candidate to the pad in the saved video.
The run timed out at 45 seconds without placement or puzzle completion; a
matched baseline stopped at the occlusion budget. This single pair shows one
successful reacquisition, not reliability or puzzle-solving benefit. See the
[early-handoff review](../reviews/button_loss_probe_early_memory_20261128.json)
and [initial probe audit](../reviews/button_loss_probe_live_20261128.json).
The active development authorization permits bounded routine runs on the
existing testbed and approved named-start variants without per-attempt approval.
The matched target-reacquisition pair has run and produced one visually verified
button reacquisition; repeat evidence across starts and successful placement are
still pending. Stay within the authorized chamber and procedure scope. Ask before
expanding beyond it. Every automated attempt must use the shared cleanup path
to stop policy actions and attempt-owned threads/processes, release input,
detach virtual devices, finalize artifacts, and verify Portal 2's return to the
main menu. Keep Portal 2 running.

An offline replay of the existing floor-button cue returned no candidate at
frame 48 in any of the four human-validated development layouts, although the
button is visible in those screenshots. In sampled `dev04` frames the cue first
appeared at frame 192, after pickup. The memory variant may therefore acquire
the button only after player movement; these same-cohort samples do not test
new thresholds or false-positive behavior. See the per-frame results in the
[human capture audit](../reviews/human_layout_validation_v1_audit.json).

Keep hands off, including after the stop. Send the output directory.
Success requires verified autonomous pickup, screenshot confirmation,
button acquisition, visible progress toward the button, and a terminal
placement pose with the cube still held. A detector stop reason alone is
insufficient. Pose and button activation events are evaluator evidence.

After the carry endpoint is reviewed, append `--cube-place` on a fresh
run to permit exactly one release after four aligned, stationary button
observations. The policy waits for the orange cue and absent carry glow,
and stops on uncertainty without a second E press. Score the release,
button activation, and door state in video and logs. Before integrating
exit traversal, review screenshots after release for visible door opening
and calibrate the visual exit bearing. The existing `PuzzleSkills` exit
stage only advances when the open-door signal and bearing are available.

### Exit cue preparation

The offline `ExitAperture` prototype compares multiscale crops of the open
corridor and closed door. Crops came from session `qYSsnu` at 320×180. The
open and closed frame anchors were respectively `240, 263, 183` and
`132, 132, 168`, one per episode in order. The prototype accepted 6/7
visibly open samples from `BV2kYV` and abstained on all five closed or
opening samples. It missed frame 327 of `121012_109358`, when the player
was already in the corridor and the aperture was largely outside the view.
The template margin is a matching score. These sampled views do not
validate reliable exit tracking or traversal. Use the prototype to begin
visual confirmation after placement and add a corridor cue before
enabling an exit motion test.

In carry trial `o42ZRP`, the policy picked up and confirmed the cube,
acquired the button, and issued 11 forward updates. The video shows the
held cube masking the pad as it approached the center of the view. The
run ended at the search budget while still holding the cube. The retry
keeps the pad on the side where it was acquired during transit and
uses a short in-place reveal turn after occlusion. It still releases
forward on loss and leaves placement disabled in the carry-only command.

The next run, `GRhOuZ`, added upward pitch correction and advanced 22
carry updates. Video shows the pad beside the cube before it disappeared
from the view. The evaluator observed the player's height rise near the
pad. The retry latches an earlier stop on a large low red component and
holds forward released while yaw aligns. The carry-only endpoint remains
a candidate for video review. Release still requires the stronger
placement view.

Carry run `Ssw4gX` stopped with the cube still held and centered over the
visible strip of the pad. It used 18 forward carry updates. The last four
pad observations met the stronger alignment gate at x=0.469–0.475 and
y=0.962–0.965. A transient press and release occurred earlier while the
cube was still held. This supports a one-release trial from spawn.
Sustained activation after release and actual door opening remain the
placement acceptance evidence.

Placement trial `momMkY` applied use to pick up at tick 144 and to
release at tick 438. The final activation event was at tick 445 and did
not release before stop. Video shows the cube resting on the pad and
turning orange. The visual controller confirmed placement ten updates
after use, with the carry effect gone. The door was outside the view.
To replicate placement and score the door directly, use the same
command with `--cube-place --cube-verify-exit /tmp/shionn-open-exit.UVzYBZ/exit-crops.npz`.
This adds an in-place look after visual placement confirmation. The
aperture matcher abstained on three frames from the first placement
view. It requires three consistent open views before it reports success.
Do not move or press use after the run.

Run `LwC9vF` replicated placement and verified the open door. Autonomous
use occurred at ticks 137 and 408. The cube pickup event arrived at 138,
and the final button activation at 418 persisted through the stop. Visual
placement confirmation came at 422. Three open-door observations ended
the run at tick 496, and the last video frame clearly shows the open
threshold. No focus losses, cursor exits, or input failures were reported.

For an end-to-end pilot, append `--cube-traverse-exit` to that same
spawn, placement and exit-verification command. It turns toward the
visually open aperture and advances in eight-update bursts. It releases
forward on a missing view and stops after six consecutive misses.
The runner retains the real goal event for evaluation. Score success
only with sustained activation, the terminal goal event and video
that shows unassisted traversal. A matcher stop counts as a failure.

### First end-to-end completion

Run `model_attempts/cube_carry.spawn.k3mUjQ` reached the real chamber goal
in 30.32 seconds of policy control. The first use was at tick 128, pickup
at 129 and visual pickup confirmation at 141. The second use released
the cube at 410. Final button activation arrived at 413, visual placement
confirmation at 418, and the goal event at 727. No button release followed
final activation. The final recording shows entry into the exit corridor.
Preflight passed and the runner reported zero focus losses, cursor exits
or injection failures. This is one demonstrated full solve from the
original spawn with the chamber-specific screenshot controller.

Use the carry command above with `--cube-place --cube-verify-exit
/tmp/shionn-open-exit.UVzYBZ/exit-crops.npz --cube-traverse-exit` to
reproduce. Byte-verified local copies of the two model inputs are in
`docs/local/puzzle-first-completion-k3mUjQ/` if the temporary paths expire.

| Input | SHA-256 |
|---|---|
| Installed BSP | `d60fee0165612e5d38d10e06430e591aaa4fcbfe13c014a5ca72da5e724f7360` |
| Extent detector | `e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46` |
| Exit crops | `51ef2d5ffb48b5bd9c53a56c224808c1da9e704e01ebca204165ae3d0428b390` |

The first complete repeat batch after the pad reveal and preflight retry
changes scored 3/5 valid gameplay runs. `qOFzgs`, `lSDuT4` and `LQUARR`
cleared the goal in 26.00, 26.63 and 31.00 seconds. Video confirms corridor
entry on all three. `2knZRJ` ended with pickup confirmation uncertain and
`FS6AAI` stopped after losing the color cue during carry. Both show the
cube still held. All five passed preflight with no reported focus,
cursor or injection failures. The next development version supplements
pickup glow with the observed near-ring expansion and subsequent settled
ring. It allows short turn-only recovery on a tracked ring if glow fades
during carry. Forward and release still require the stronger carry cue.
Keep this batch separate from any retry with the updated controller.

The next development batch scored 2/5. `e7NkiH` and `flvFUy` reached
the goal in 29.49 and 29.52 seconds. `gv67uH` and `mlayAC` dropped the
cube short of the pad with no post-release activation. `ldE3Gy` confirmed
pickup but exhausted turn-only recovery with weak glow and the cube still
held. All attempts passed preflight with no focus, cursor or injection
failures. The next version adds four visually gated forward updates at
the aligned placement view, settles and reacquires alignment before E,
and lengthens the ring-supported turn-only recovery. Verify a new batch
before drawing a reliability conclusion about those changes.

The four-update placement adjustment regressed to 0/5. Four runs lost the
pad after 3–4 trim updates and never released. The fifth exhausted pickup
aim before use. All five passed preflight without an input or focus
failure. The trim is removed. As an alternative before the existing
alignment release gate, the controller pauses on a visible orange held
cube in the near-pad phase, then presses E once if the contact cue
persists for three observations. Earlier footage shows that cue during
transient game-reported contact. The revised release still needs live
validation. Run one development attempt before another full batch.

Trial `VPW0cC` released at tick 391 and activated the button at tick 400
without a subsequent release. It stopped eight forward exit updates
later. The final video still shows the open threshold. After a
three-observation open confirmation, traversal now matches near the most
recent accepted bearing and rejects upper-screen matches. Acquisition
keeps its original score and separation gates. All six recorded frames
that caused the stop produced a tracked aperture on offline replay.
The actual traversal improvement still needs live evidence.

Run `m6hj8L` briefly activated the button after release, then the cube
rolled off. The exit remained closed. The controller no longer releases
on orange contact with the pad far off-center, and now requires a longer
stationary post-release confirmation. The aperture matcher rejects
upper-screen matches during initial acquisition as well as tracking.
The updated acquisition check rejected all nine sampled closed-door
frames from this failure and retained all eight sampled open views
from the prior two trials. These are development replays.

In `Hmsyly`, the pad strip was aligned at release, but the cube was blue
and fell short. The controller no longer treats strip alignment alone
as release permission. It lowers the held cube in place for up to 20
updates while the pad remains visible and aligned, and requires three
orange contact observations before one release. Absent contact or a
lost view produces an explicit stop rather than dropping the cube.

### Offline placement alignment check

The [pad tracker](../../scripts/diagnostics/track_placement_pad.py) projects
an earlier image point to the logged release time using room features.
A manual review used two anchors 0.35 seconds apart for each of seven
development runs. The pad center remained partly hidden, so the marks
approximate the midpoint of its visible rear rim. The cube reference is
the center of its front ring shortly before release. Positive offsets
put the projected rim to the right of that ring at 640×360.

| Attempt | Post-release button | Horizontal offset from the two anchors |
|---|---|---|
| `k3mUjQ` | Stayed active | −5, −5 px |
| `QKc2gI` | Stayed active | +12, +11 px |
| `qOFzgs` | Stayed active | −10, +24 px |
| `lSDuT4` | Stayed active | −19, −7 px |
| `EyZmsV` | Never activated | +17, +31 px |
| `Hmsyly` | Never activated | −20, +30 px |
| `gv67uH` | Never activated | +15, +8 px |

The ranges overlap, and changing the anchor reversed the inferred correction
direction in two runs. This prototype stays offline. A placement gate based on
these offsets would require a more repeatable floor reference or a clear pad
view closer to release. Sustained post-release activation remains the scoring
criterion.

### Expert pickup-to-carry replay

Replay the six existing expert recordings from the final recorded pickup
input with the normal visual pickup confirmation enabled.

```sh
.venv/bin/python -m scripts.diagnostics.replay_cube_handoff \
  model_attempts/puzzle_demo.{BV2kYV,qYSsnu}/goal_reached/*
```

All six clips entered carry 6–13 updates after the recorded E input. The
earlier replay that initialized carry directly had stopped before movement
in three clips. With the visual handoff, the controller proposed release
16–23 frames early in three clips, 2 frames late in one, and issued no
release in two. Disabling the early correction changed actions in one clip
and left all six release outcomes unchanged. These timings describe
decisions on human-controlled footage. The policy's actions cannot change
the subsequent frames. Use the replay to identify what warrants inspecting
in a live recording, and use sustained post-release activation to score
actual placements.

### Sustained held contact

Placement-only run `s0ekEQ` kept the button active for approximately 4.2
seconds while the cube was still held. The pad detector often had no
candidate during that contact. The controller now pauses on the yellow
cube and strong carry glow near the pad and requires 16 consecutive
observations before releasing. Post-release visual confirmation and
button-event scoring remain required.

In `v1y3lB`, both button contacts lasted about one update. The stationary
check correctly withheld release, and the controller reached the
repositioning budget with the cube held. The run tested rejection of a
brief contact. A release from sustained held contact remains unverified
in gameplay. Camera telemetry is used only to compare poses offline.

The red-pad detector also excludes yellow highlights. A before-and-after
screen on six expert videos changed 43 of 1,556 detections by frame,
mostly by removing candidates. The reviewed changes were yellow cube
faces. In `s0ekEQ` the filter changed 55 of 536 frames and could return
the remaining red strip when visible. This is an offline detector
correction. The sustained-contact drop still needs live validation.

### Frozen sustained-contact trial

The local `docs/local/puzzle-first-completion-k3mUjQ/` bundle preserves the
first solve's video, complete JSONL with recorded runtime settings, map,
detector checkpoint, exit crops and SHA-256 checksums. The recorded map and
model hashes matched the installed map and preserved model inputs on
November 22. The historical controller source revision was unavailable
from Git history and the existing artifact bundle. The first solve is an
evidence baseline, and its command and assets alone cannot recreate that
revision. The current candidate has its own source snapshot and fingerprint.

A retrospective screen counted the longest streak with at least 400 yellow
pixels and 48 carry-glow pixels before the first release in each of 51 logged
attempts with carry observations. This does not require the runtime's
near-pad latch, so the counts are upper bounds on release opportunities.
Thresholds of 3, 8, 12, 16, 24 and 32 updates yielded 10, 5, 1, 1, 1 and 1
candidate attempts respectively. The only streak at 12 or above was
`s0ekEQ` at 102. That run never dropped the cube. Keep 16 as the trial
setting. This screen separates the observed long contact from brief
contacts but cannot establish the best dwell time or the outcome of a drop.

Run from the repository root with Portal 2 already open. The wrapper verifies
the frozen source, installed map and scripts, model and launch command
before and after the trial, and stores the expected fingerprint with the log.
The local bundle also retains the source archive and Python environment
inventory.

```fish
fish docs/local/placement-contact-nov22/run.fish
```

The trial starts from the original spawn and runs at 24 Hz for up to
40 seconds. Keep hands off the controls and leave the final game view
untouched. The goal is one live release with at least 16 sustained
held-contact observations, followed by screenshot confirmation of the
settled cube. The controller requires at least 18 updates after release and
nine consecutive frames with yellow activation and carry glow absent.
Independently check that the button remains active through the end of
recording. It may already be active at release, in which case an additional
activation event is unnecessary. Score a deactivation or a visible slip
as a failure after release. A pose-based release or an attempt with no
sustained-contact release is inconclusive for this experiment, even if
the cube is placed successfully through the other route. Retain all results.

The forensic scorer separates pre-release events, the applied release,
post-release events and visual confirmation. A button event produced
while the policy is still holding the cube cannot establish placement.
Review the video before attributing a failed drop to an offset or changing
the controller. Keep the detector, movement and confirmation rules fixed
for the next release-timing comparison. A single positive result does
not qualify the controller for the March acceptance batch.

Trial `q4MQQO` matched the frozen fingerprint and passed input preflight
with zero focus losses or injection failures. It picked up the cube at
tick 142. The button activated at 370 and deactivated at 371 while the
cube was held. The yellow cue appeared in one frame at 372, before the
close-pad latch, and disappeared on the next update. There was no release
and no visual placement confirmation. The controller stopped on the
repositioning budget and the final video frame shows the cube still held.
This is a valid placement failure and inconclusive for the release from
sustained contact. The controller and frozen fingerprint are unchanged.

The approach audit compared 18 recordings with a camera sample within
0.12 seconds of the final forward update and another within 0.12 seconds
of the half-second mark after it. Median planar displacement between those
samples was 39.4 game units. It ranged from 15.0 to 53.7 units and included
35.5 and 46.6 units in two successful drops. This displacement is an
offline diagnostic, not a release threshold.

The first contact in `q4MQQO`, `s0ekEQ` and `8m6m93` was transient.
In `s0ekEQ`, the sustained contact began 74 updates after the last
forward command, after the camera turned from roughly +18 to −23 degrees
of yaw. In `q4MQQO`, movement had also settled before the final
repositioning attempt, but contact did not recur. After forward motion
stops, camera alignment remains consequential for where the held cube
rests. The recorded poses and motion timings do not justify a fixed
walk count, yaw or release delay.

A staged follow-up can isolate the release: start with the cube visibly
held on the active pad, hand off with inputs released, and evaluate only
the stationary visual confirmation and drop. Record the setup separately
from autonomous control. A staged run would be diagnostic evidence and
would not count toward the spawn-based March gate.

The staged release diagnostic is now prepared. Use the versioned wrapper
from the repository root with the game already open.

```fish
fish docs/local/placement-contact-staged-nov22/run.fish
```

Leave inputs untouched during preflight. After **STAGING READY**, use Portal
2 to hold the cube against the pad until the cube stays yellow. Stop moving,
keep holding the cube and press P once. Keep all controls untouched after
P. There is a 60-second staging window and an eight-second policy limit.
After the handoff the policy can wait or release once. It stops on contact
loss and uses the same post-release image confirmation as the spawn trial.
Save the run folder and review its video and event sequence. Manual setup
makes this a release diagnostic only.

The earlier frozen spawn trial remains runnable from its isolated local
snapshot at `docs/local/placement-contact-nov22/rollback/` with the same
relative wrapper command documented for that trial. Each wrapper verifies
its own source and installed assets before starting.

In staged run `5r1YI8`, the handoff succeeded and the button stayed active
for the entire recording. At policy tick 3, the still-visible tether
briefly fell below the pixel threshold (90, 168, then 28 pixels), while
yellow activation held at 714–715 pixels. The run stopped before use.
The next staged variant tolerates isolated low-glow observations while
yellow remains continuous, requires strong glow in the release frame,
and stops on consecutive low-glow observations. The 16-update minimum,
pad detector, movement rules and post-release confirmation are unchanged.
Use `fish docs/local/placement-contact-staged-glow/run.fish` with the same
staging instructions. The original staged version retains its separate
source archive and checksums.

Staged run `QqATwI` passed the release diagnostic. It applied one use at
tick 16 and visually confirmed placement at tick 34. The button was
already active at release and stayed active through the recording. The
final frame shows the cube resting on the pad with the tether gone.
There were zero input injection failures and focus losses. Every
pre-release glow reading exceeded the threshold, so this run confirms
release from sustained contact but did not exercise the isolated
low-glow allowance. Repeat on the same fingerprint before using this
single staged result to guide spawn-route changes.

The same staged variant passed again in `6MQHyZ`. It issued one use at
tick 16 and visually confirmed at tick 34. The button stayed active.
Neither successful staged drop exercised the low-glow allowance. Both
staged release positions were about 26–30 units to the side of the
settled `q4MQQO` pose along the chamber's Y axis. One staged run released
at the same floor height as the autonomous run. These are evaluator
measurements from a small set of different approaches.

The next frozen spawn trial reduces only the visual carry approach offset
from 0.14 to 0.08 of the screen width. The detector, near-pad alignment,
16-update contact gate and post-release confirmation retain the behavior
of the previous frozen spawn trial. This tests whether walking toward a
more centered pad yields a better line before the held cube obscures it.
Compare the last forward command, stable held contact, autonomous drop
and sustained button activation. The result is development evidence.

```fish
fish docs/local/placement-centered-nov22/run.fish
```

The first centered trial, `l7Vrzh`, picked up the cube but timed out
after only two carry-forward updates. It alternated between aiming at a
small red fragment and recovering when that fragment vanished. There
was no button activation or drop. The next frozen variant retains the
original offset during early carry and applies the smaller offset
only when the pad occupies a sufficiently large, wide component in
the final approach. Use
`fish docs/local/placement-centered-clear-nov22/run.fish`.
The release and confirmation rules are unchanged. The runner now prints
the diagnostics path on its own line under a separate heading.

The first clear-pad-gated carry trial, `4qH6Hh`, passed preflight and
matched the frozen fingerprint. It carried the cube to the pad after
15 forward updates and generated two short button activations while
still holding it. Visual contact reached three qualifying observations.
The controller stopped on near-placement occlusion without releasing.
Repeat this configuration without edits before judging whether the
offset schedule improves placement reliability.

The unchanged repeat `vW6EBU` picked up the cube and dropped it at tick
402 through the ordinary visual alignment gate. Its button activation
at 344–346 was while carrying. The pad never activated after the drop,
and final video shows the blue cube off the pad. The pair of frozen
centered trials scored 0/2, with one occlusion stop and one drop miss.
At the missed release the detected pad was 7.5% of the screen width.
Across 19 recorded autonomous release frames with pad detections,
requiring 8% width would keep 4 of 10 successful drops and 5 of 9 misses.
The width alone does not justify a new gate. Neither centered offset
variant is promoted. Both staged contact releases remain positive
evidence for the release itself.

Expert recording `puzzle_contact_demo.4UNB1X/goal_reached/episode_20261122_130127_641424`
is valid and completed the chamber. It records a second useful placement
route. After pickup, forward was active for 15 frames and right strafe
for 10, with overlap. Translation input ended at frame 172. The expert
continued camera adjustments and pressed use at frame 189. The cube
was blue in the pre-release view and turned yellow after release.
The visible red pad at release was left of the cube (detected X about
0.34). The footprint cannot be inferred from that centroid alone.
This clip demonstrates final positioning and placement from a blue
held cube rather than the requested stationary yellow-contact interval.
Keep it in development footage.

In the seven successful expert clips, all three right strafes coincided
with camera yaw. They started 7–16 frames after the final pickup event;
the pad was far right in two first-strafe views and undetected in the
other. The three failed autonomous sidesteps were standalone pulses
after prior walking, at detected pad X 0.70–0.75. That overlap in
screen positions does not make the isolated sidestep equivalent to
the expert maneuver. Two expert drops used forward alone.

A second offline screen used 15 logged autonomous releases with
visible pad candidates and no strong yellow cue at release. Using a
pad X maximum of 0.45 would retain only three of nine successful drops.
Relative pad-to-blue-ring X also overlapped between good and missed
drops (approximately −0.09 to −0.01 for successes, −0.10 to −0.02 for
misses). Neither cue justifies a new standalone release gate. Preserve
the frozen behavior pending evidence for a coordinated carry maneuver.

The frozen coordinated-start variant uses the original carry offset.
It can issue one combined right turn and right strafe before the
fifth forward update when a broad pad candidate is clear on the
right. It then settles and reacquires the pad. A version gated by
elapsed carry updates never triggered on 55 prerecorded carry
inputs, so the frozen variant gates on movement progress. It would
issue the pulse in 51 of those 55 open-loop traces. These are
trigger-coverage results. The recordings cannot show the response to
the new movement. Use the exact checked wrapper for the live test.

```fish
fish docs/local/placement-coordinated-nov22/run.fish
```

`Xf083E` used the coordinated pulse at tick 212, retained the pad view,
and reached sustained contact from spawn. The button activated at 336.
The policy released at 390 after 16 qualifying images, and the button
deactivated at 399 as the cube slid to the left of the pad. The
pre-release image shows the visible pad well to the right of the yellow
held cube. The button remained active for about 2.25 seconds before
the drop, so more dwell alone has no support from this run.

The next coordinated variant rejects held contact when a broad pad
candidate is clearly off-center. It falls through to the existing visual
alignment instead. All 16 pre-release qualifying readings in `Xf083E`
would have been vetoed. No qualifying readings in the two successful
staged runs or the sustained `s0ekEQ` contact would have been vetoed.
No movement offset, detector, dwell, or post-release rule changed.

```fish
fish docs/local/placement-coordinated-edge-nov22/run.fish
```

In `2xjSw8` the screen-centered veto rejected early edge contact, but a
smaller component passed it and the cube slid off seven updates after
release. The pre-release video still shows the cube left of the pad.
An offline screen comparing the existing yellow-cube image center to
the pad separated the final release views of these two slips from the
two staged successes. The next variant uses that relative offset to
veto visibly off-center contact. It leaves the color masks, movement
rules, 16-update dwell and post-release confirmation unchanged.

```fish
fish docs/local/placement-coordinated-relative-nov22/run.fish
```

`mXo8rZ` passed placement from spawn on the relative-veto variant.
The coordinated pulse fired at tick 227. Two sampled views met the
relative-veto conditions. The policy subsequently released through the
ordinary visual alignment route at 507, activated the button at 509,
and visually confirmed at 525. The final video shows the cube settled
on the pad and the log has no subsequent button deactivation. No
sustained-contact release occurred. Repeat the frozen variant before
attributing the result to the veto or advancing to full-route testing.

The unchanged repeat `uGjcyB` passed preflight, used the coordinated
pulse and matched the candidate fingerprint. Fifteen recorded held
views met the relative-veto image criteria. Both carrying contacts ended
before any release. The controller exhausted its repositioning budget
with the cube still held. The candidate has one successful placement
and one failure across two valid spawn trials. Keep this development
screen separate from the March acceptance batch.

The five-attempt frozen relative-veto screen finished at 1/5. All five
matched the fingerprint and passed mouse preflight with zero focus or
injection failures. `mXo8rZ` placed successfully. `uGjcyB`,
`FUNGab`, and `hez77I` picked up the cube and ran out of
repositioning updates without ever authorizing a repositioning step or
a release. `mXaUnW` stopped on the pickup-aim budget before pickup.
This candidate did not meet the isolated placement gate. Do not advance
it to the sealed March assessment or pool its results with other versions.

A comparison after the 1/5 relative-veto screen found no qualifying
repositioning-step pad view in any of its four carry runs. The one
successful drop used visual alignment without a repositioning step.
Earlier successful full solves released roughly 64–84 game units from
the pad center in camera telemetry. The latest stopped carry poses
span roughly 74–86 units. The ranges overlap, so no release-distance
rule follows from them. Exact code hashes are missing for the early
full solves. Their logs remain useful evidence for camera and carry
comparisons but cannot establish which later rule changed the outcome.

### Direct-placement comparison

The direct variant removes the extra camera reveal and forward
repositioning maneuver for a partial pad. It restores the earlier
direct alignment path: a narrow strip can qualify only after a prior
close observation and four stable aligned updates. Existing held
contact, edge veto, full-view release veto, and post-release confirmation
remain in effect. The frozen 1/5 candidate is runnable from its own
isolated local rollback snapshot.

On the four recorded carry traces, the unchanged controller reproduced
the three repositioning stops and the release at tick 507. With the
direct branch, the successful trace proposed a release at 476 and
FUNGab proposed release at 432 instead of stopping at 466. The other
two traces still stopped. New actions would change the next screenshot,
so neither earlier release can be counted as successful offline.

```fish
fish docs/local/placement-direct-nov22/run.fish
```

Run from spawn with no intervention. Score the final pad state and
visual confirmation after release. This is a placement development
trial, so retain the full results before considering a March candidate.

Direct trial `C1oQ0Z` matched the frozen fingerprint and passed input
checks. It picked up the cube and briefly activated the button while
carrying it. It never saw a qualifying aligned strip, then stopped on
near-pad occlusion without attempting a drop. Thus it did not exercise
the direct-release branch. A repeat on the same fingerprint can test
whether that branch is reachable from spawn. Keep release criteria
fixed until a drop on this variant is observed.

The unchanged direct-placement repeat `tWCbir` succeeded. It released
at tick 409 from a stable narrow pad strip, the button activated at 418,
and visual placement confirmation arrived at 428. The video shows the
cube on the pad with the button still active. The old reveal path would
have pitched the camera at 406 and 409 on the prerecorded observations.
This identifies the branch under test, but cannot score the opposite
behavior in gameplay. The direct variant is 1/2 on valid trials. Finish
the five-attempt placement screen on the same fingerprint before
adding exit traversal or changing its release rules.

On November 23 the direct variant finished its frozen placement screen at
1/5. All five runs passed input checks. C1oQ0Z stopped on pad occlusion,
and tWCbir placed successfully. F7CLOw and mEjZoD exhausted recovery
before any forward command. The live detector toggled between the visible
cube at Y about 0.58 and a non-cube top-edge peak at Y about 0.022.
The remaining run, wlcuOk, stopped when the local pickup cue moved from
902 to 895 pixels at the start of its steady-view check. Do not pool
these cases as placement failures after a drop.

The next frozen direct variant restricts the detector's peak selection
to the lower 80 percent of the image until its first forward update
from spawn. It retains the original heatmap and reselects among its
remaining cells. Close-range pickup and placement rules are unchanged.
A deterministic heatmap check reproduces the alternate-peak selection.
On decoded archived startup frames, the unmasked detector already chose
lower peaks in the sampled runs. The recorded live top-edge failures
therefore could not be reproduced on the saved pixels. Live evidence is
required. Use the placement-only wrapper once and compare acquisition
and first forward movement before reporting the downstream outcome.

```fish
fish docs/local/placement-direct-floor-nov23/run.fish
```

Floor-limited spawn trial `gR4XVa` matched the frozen fingerprint,
first walked at tick 16, picked up at tick 141, released at 436, and
visually confirmed placement at 454. Button activation after release was
at 444 and persisted through the recording. Zero input failures or focus
losses were reported. This is one successful placement on the variant.
It does not establish how often the floor mask prevents the startup
failure seen on other sessions.

The unchanged repeat `u3yRWN` also passed placement, releasing at tick
471, activating the pad at 476, and visually confirming at 489. The
button stayed active to the end. The floor-limited direct variant is
2/2 in valid placement-only trials. Keep it frozen for the remaining
three attempts in the isolated placement screen.

The frozen floor-limited placement screen passed its development gate
at 3/5. gR4XVa, u3yRWN and Bo9mbU placed the cube and kept the button
active. mR5WgA dropped without post-release activation. acAySh reached
seven forward updates before recovery exhausted, with a top-edge peak
after the spawn-only restriction had expired. All five fingerprints and
input checks matched. Retain those failures.

The full-route development wrapper adds visual exit verification and
traversal to the same placement controller. It pins the exit crop
fingerprint and gives the run 45 seconds. This run is development
evidence and is separate from the sealed March test.

```fish
fish docs/local/full-puzzle-direct-floor-nov23/run.fish
```

The first full-route trial on this fingerprint, XkX9HS, reached the
goal at 25.50 seconds. It picked up at tick 135, made sustained held
contact, and released at 431. Visual placement confirmation arrived at
449 and the button remained active. The controller confirmed the
open exit from screenshots and walked through it. The final video
shows the player in the exit corridor. Preflight passed with no focus
losses or injection failures. The exact configuration and evidence
are preserved in the full-route local bundle. The aligned teacher clip
is indexed as development-only. Finish the five-attempt development
screen on this fingerprint before considering the sealed March batch.

The next five valid full-route runs on the direct-floor fingerprint
scored 1/5. 6yhhf7 solved in 24.68 seconds. Lt8B2J placed and opened the
exit but lost the exit view during traversal. R1D5Fu, WzdR0A and sbveT5
exhausted early approach recovery. Their logged peaks repeatedly
selected the upper edge while moving, with one bottom-edge peak and
no ring support on those outliers. The earlier floor restriction
had expired on the first forward command.

The next comparison restricts peak selection to image Y 0.20–0.86
through the first 16 forward updates, before pickup aiming. Pickup,
placement and exit behavior follow the frozen full-route baseline.
The synthetic shape test checks that the selector can reject both
edge peaks. The live check first scores whether the cube remains
tracked through early walking, then reports any subsequent failure.

```fish
fish docs/local/full-puzzle-early-floor-nov23/run.fish
```

### Agent-operated calibration

From the repository root, calibrate_puzzle.py can run the frozen
development wrapper serially, verify each fingerprint, score pickup,
placement and full completion, and retain the transcripts and results.
It stops the batch on an interruption or input failure and counts
ordinary gameplay failures. It records development sessions under
docs/local/calibration-sessions. At batch end it also writes a
`teacher-index.jsonl` under that session, using the session timestamp and
copied configuration manifest to verify each attempt. The summary records
index status and review-ready outcomes. It does not select or promote a
checkpoint.

- Read-only readiness check: run calibrate_puzzle.py with --check.
- Historical scoring: use --audit followed by attempt folders and
  --bundle pointing to their frozen configuration.
- Authorized live trial: use --run --attempts 1. Use up to five attempts
  only for an authorized batch. Add --launch only when game launch is
  authorized. The default requires an existing Portal 2 netconsole.

The agent can invoke the runner when instructed. Live runs require
host desktop access to Hyprland, the input devices and the capture
output; the sandbox lacks those resources. Desktop readiness can be
checked without launching the game or injecting input. Use a separate
sealed configuration and protocol for March acceptance.

When the runner launches Portal 2, startup is considered ready only after the
configured local netconsole TCP port accepts a connection. A detected game
process without that listener is not sufficient; if it is already running,
restart it with the requested `-netconport` option before retrying. The launcher
does not start a second Portal 2 instance to work around a stale or
unreachable process.

Every automated runner must stop policy actions and attempt-owned telemetry or
monitor threads, terminate remaining attempt-specific child processes, release
held policy and replay inputs, detach attempt-owned virtual devices, and finalize
gameplay recordings and logs before sending Source `disconnect`. It must verify the server-drop
acknowledgement. This returns Portal 2 to the main menu without closing the
game process. The gameplay summary is finalized before menu cleanup; a separate
`cleanup.json` sidecar records the verified menu result and post-menu controller
disconnect. Batch runners provide a final cleanup attempt when a child
runner exits without verified cleanup. On parent interruption, they forward
SIGINT to the child process group, wait up to 15 seconds, then escalate through
SIGTERM and SIGKILL with bounded waits before running the parent fallback.
Cleanup status is logged separately from `stop_reason`; cleanup input and
transition frames are excluded from the episode and policy score. A forced
SIGKILL cannot run in-process cleanup, so the supervising batch must perform
the fallback. Steam-launched Portal 2 is intentionally left running; cleanup
terminates attempt-owned runner children, not the game process. The recovery
handoff is the one continuity case: its child
defers menu return while the human correction remains in the same chamber, and
the parent returns to the menu when that overall recovery session ends.

The full-route calibration on 2026-11-28 completed in 28.11 seconds on the
existing `shionn_cube_button_v1` pilot (attempt
`model_attempts/cube_full.early_floor.rPln9X`, session
`docs/local/calibration-sessions/20261128T183310.431065Z`). Its attempt log
records input release and a Source-confirmed `disconnect`; a saved screenshot
in the session shows the Portal 2 main menu, and the game process remained
running. The batch supervisor then sent a redundant second `disconnect`; that
second request had no acknowledgement and caused the batch to exit with a
cleanup error even though the attempt cleanup was verified. The supervisor now
reuses verified attempt-level menu evidence and checks that Portal 2 remains
running before skipping its duplicate fallback. Focused offline tests cover
this path and fallback behavior. Keep work within the active user's chamber
scope; do not load a next chamber.

`record_dataset.py` also writes `cleanup.json` under its invocation's
`--episodes-root`, including when connection or setup fails before an episode
starts. Recorder construction, game-process/netconsole preflight, and controller
startup all run inside the same cleanup scope. This sidecar contains cleanup
step outcomes and whether the menu return was acknowledged and a recursively
computed `overall_status`; if Portal 2 is no longer running, record the menu as
unverified rather than treating process exit as a successful menu return. Keep
the run folder for failed preflights so the netconsole and cleanup evidence is
available for diagnosis.

Structured cleanup results with `status=failed` also mark their outer step as
failed while preserving nested details. For input cleanup, the sidecar keeps
the console release results and virtual-key/button release results separately;
these report submission attempts, not proof that Portal 2 consumed them. A
failed input-release step does not suppress the separate menu-return attempt.
The fallback always tries `disconnect` after recording the release failure, and
records the two outcomes separately. A refused or unavailable netconsole remains
a cleanup failure, and the main-menu acknowledgement stays unverified when
`disconnect` cannot be sent or confirmed. If the controller is already gone,
closing its attempt-owned virtual devices is the remaining best-effort release;
the supervisor cannot prove engine-side input state.

The next one-attempt batch used the same pilot and current execution fingerprint
`32315da3ff39c17934cc27809b75758426a7edb8c57fbae22f2ba6f7e14564be`.
`O856yr` confirmed pickup, briefly activated and released the button while
carrying the cube, then released at tick 433 without post-release button
activation or visual placement confirmation. The controller stopped at
`placement_visual_uncertain` after 19.51 seconds. This is a valid placement
failure; the video does not establish the cube's final physical position. The
batch reused the attempt's verified menu acknowledgement, confirmed Portal 2
was still running, skipped the redundant disconnect and exited successfully.
The session is `docs/local/calibration-sessions/20261128T184317.912700Z`.

### Repeat the no-direct reveal trial

The first no-direct attempt stopped before release at
`placement_reposition_budget`; a frame-aligned candidate overlay shows a jump
from x=0.481 at tick 434 to x=0.745 at tick 436 with little visible scene
change. This supports unstable localization between image regions but does not
prove a physical target switch; most of the pad remains occluded. The current
cue picks the largest red component independently each frame, so component
replacement is plausible but not demonstrated as the cause. The saved
contact sheet is `docs/reviews/teacher_placement_candidate_overlay_20261129.jpg`.
Repeat that branch with the same checkpoint,
1920x1080 capture, pickup/carry settings, and no exit traversal. This is a
repeatability and target-identity check, not a matched comparison with `O856yr`,
which used 1280x720 capture and exit traversal. The current source adds
component-list diagnostics, so its execution fingerprint differs from the
November 28 attempt; code inspection shows this logging preserves the selected
largest-area candidate and actions. Keep placement budgets and release thresholds
unchanged. The command omits `--cube-direct-placement`,
loads only `shionn_cube_button_v1`, and uses `--no-launch` so a missing netconsole
cannot start another game instance. On exit, inspect `cleanup.json` for a
verified main-menu return before treating the attempt as clean.

```fish
set -l run (mktemp -d model_attempts/cube_placement_reveal_repeat.XXXXXX)
or exit 1
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
    --cube-approach docs/local/puzzle-first-completion-k3mUjQ/pilot.pt \
    --cube-sustained --cube-pickup-aim --cube-close-in \
    --cube-autonomous-pickup --cube-carry --cube-place \
    --cube-coordinated-carry-start --cube-reject-edge-contact \
    --cube-spawn-floor-search --cube-early-floor-tracking \
    --virtual-policy-input --keep-focused --mouse-preflight \
    --hyprland-focus-guard --hyprland-confine-pointer --output DP-1 \
    --width 1920 --height 1080 --fps 24 --max-seconds 45 \
    --record-video --recording-dir "$run" --log-file "$run/attempt.jsonl"
or exit 1
.venv/bin/python -m scripts.diagnostics.score_placement "$run/attempt.jsonl"
.venv/bin/python -m scripts.review.overlay_carry_candidate \
    "$run/attempt.jsonl" --output "$run/candidate_overlay.jpg" \
    --start-tick 380 --stride 2
```

Before running, Portal 2 must already be open with netconsole on port 8020.
The runner does not advance to another chamber and its shared cleanup returns
to the main menu when the attempt ends. The overlay tool verifies one warmup
frame plus one encoded frame per policy tick before drawing candidate centers;
newer `CubeCarry` logs also include yellow markers for alternative accepted
components, while red marks the selected largest-area component. These markers
show detector regions, not confirmed pad identity. If an attempt ends before
tick 380, lower `--start-tick` to include its final frames.

The first agent-operated live calibration on November 24 completed in
29.55 seconds (Js4HWF). The agent recovered missing desktop environment
settings, launched Portal 2 through Steam, waited out shader processing,
then ran and scored the frozen early-floor variant. The session
20261124T074642.197120Z records one valid pickup, placement and full solve.
The button stayed active and the video ends in the exit corridor.
This verifies the agent-operated workflow on one trial.
