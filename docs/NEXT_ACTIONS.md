# Next actions

Updated 2026-12-12. This is the single active queue; experiment records below
are historical evidence, not additional priorities. The current capability gap
is still visually grounded release followed by detached placement and sustained
button activation. Two bounded v9 live attempts showed pickup/reacquisition but
no verified placement. The fine arm remains paused. See the [v9 training
review](reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md) and [live
diagnostic](reviews/puzzle_bc_v9_live_diagnostic_20261208.json). Recording,
candidate, import, subset, and benchmark details are in the existing
[`SHIONN-Training campaign guide`](https://github.com/KlunnyS/SHIONN-Training/blob/main/docs/BALANCED_CAMPAIGN.md).

## Unified balanced campaign queue

The latest owner-authored dev05–dev08 VMFs are instrumented, compiled and
installed. Geometry and visual edits were preserved; stock entrance/cube/button/
exit instances now have fixed spawn and portal-gun startup, readiness and goal
triggers, SHIONN pickup/button event outputs, and existing counter/indicator
wiring. VBSP, VVIS, HDR VRAD, static BSP checks, and recorder BSP/VScript checks
pass. Build logs and hashes are in
[`owner_authored_dev05_dev08_20261212`](../chambers/owner_authored_dev05_dev08_20261212/README.md).
Manual in-game acceptance remains the next physical action; compilation does
not establish safe spawning, solvability or recording readiness. The earlier
generator batch remains preserved under
[`manipulation_foundation_20261212`](../chambers/manipulation_foundation_20261212/README.md).
The earlier three-map D1 allocation is superseded. Current v9 evidence remains
pickup/reacquisition without verified stable placement. Fine-arm training stays
paused.

The portable campaign package is prepared in the existing
[`SHIONN-Training` repository](https://github.com/KlunnyS/SHIONN-Training): all eight owner
maps, editable VMFs, required VScript, Linux recorder/runner sources, import and
annotation transfer, deterministic subset and benchmark tools, and R0–R8
recipes are checksum-registered. Its 135-file package manifest verifies, and
the synthetic subset and benchmark smoke checks pass. No clips were added to
approved membership. Gameplay acceptance and real recording import remain
untested; the current host lacks PyTorch, and the friend's Windows capture path
is unsupported. See the [campaign guide](https://github.com/KlunnyS/SHIONN-Training/blob/main/docs/BALANCED_CAMPAIGN.md).

| Priority | Workstream | Next deliverable | Dependency / owner |
|---:|---|---|---|
| 1 | Eight-chamber gameplay acceptance | Owner manually accepts dev01–dev08: safe entrance spawn, portal gun, door, movement, readiness, pickup, button activation/release/indicator, gated exit, goal receipt, reset and menu cleanup. | Physical owner action; compilation and BSP checks are not gameplay acceptance. |
| 2 | Operator calibration | Calibrate owner and friend on all eight maps; independently inspect the friend's capture timing, mouse-to-camera semantics, alignment and event receipts. | Recorder currently supports Linux desktop only. Friend Windows capture/input remains unsupported; no large friend batch until their platform is accepted. |
| 3 | Balanced training cohort | Complete exactly 30 approved train episodes on dev01–dev08 (240 total). Current approved dev01–04: 35 (10/9/8/8); dev05–08: zero. Missing 205. Keep the 19 pilot clips supplementary and session06/unapproved proposals excluded. | Recording authorization and exact membership approval; assignments are owner 103, friend 102 after calibration. |
| 4 | Fresh validation | Capture three separate validation episodes per map (24 total) in session groups absent from training; approve validation-only. Existing five v9 validation clips remain historical. | Separate recording and validation-role approval. Sealed data and eval01 remain excluded. |
| 5 | Controlled screens | R0 frozen v9 reference; R0-S v9 from scratch; R1 DS-FULL from scratch; R2 DS-FULL warm-start from coarse v9; R3 DS-BASE; R4 DS-MIX. Use matched 1,500-update screens, then decide whether conditional R5–R8 justify effort. | Frozen approved cohort, fresh validation, manual chamber acceptance, and explicit fit authorization. No training authorized by this queue. |

Verified semantic coverage currently includes three stable detached placements, three genuine failure/correction examples, and one ordinary manipulation example. Other existing dev episodes remain behavior-unclassified pending review. Use the provisional per-map balance (10 complete, 5 approach/pickup, 7 carry/stable placement, 5 recovery, 3 exploration/reacquisition) only after reviewing those clips. Clip-level intent is not frame annotation. Stable placement requires a visibly detached, settled cube and at least five seconds of sustained button activation.

## Owner actions and planning dates

These are working targets, not authorization or fixed external deadlines.

- **By Dec. 22 — chamber acceptance:** 60–90 minutes for all eight maps; manual
  solvability and live event receipts remain the actual gate.
- **By Dec. 27 — calibration:** roughly 30–45 minutes per operator plus review;
  the friend's first eight short clips remain calibration until timing passes.
- **By Dec. 31 — balanced training capture:** 205 additional episodes. At 2–3
  minutes per attempt plus review, estimate 11–16 total person-hours including
  setup/review, split about evenly across multiple sittings.
- **By Jan. 5 — fresh validation:** 24 separate-session clips plus review and
  explicit validation-only approval; estimate 2–3 hours total.
- **By Dec. 31 — object-feature feasibility:** about 2–4 hours to prepare and
  review source-pixel labels across three sessions; no label fitting before
  exact purpose approval.
- **January — controlled screen:** first measure throughput on one approved
  1,500-update run. Five primary arms imply 7,500 updates total, batch 8, about
  60,000 nominal sequence slots. No local throughput log exists, so wall time
  and VRAM remain measured outputs, not estimates.
- **By Jan. 20 — optional gameplay comparison:** 45–90 minutes after separate
  gameplay authorization, with full cleanup and event scoring.

Do not start training because recordings have arrived: review the data, freeze
approved membership, and meet the feature and authorization gates first. No
recording, gameplay, annotation-use approval, training, checkpoint promotion or
sealed-data access is authorized by this queue.

## V9 data and phase-supervision experiment — coarse arm complete

### Dec. 7 human placement and recovery batch

All seven session04/session05 recordings have one-to-one action/frame rows,
contiguous unique ordered frame IDs, increasing capture times, and no recorded
frame reuse or input discards. The three session04 clips visibly end with the
cube detached on an active button. Session05 dev02–dev04 each show a failed
initial placement followed by re-grasp or realignment and later activation.
Session05 dev01 is useful ordinary manipulation footage, but the first failure
and changed correction are not clear enough to call it recovery. It remains
ordinary manipulation only. All seven exact-hash train memberships are
approved in the active v9 split, `data/splits/puzzle-bc-dev-2026-12-v9.json`
(SHA-256
`41177d653f24973be3c404d1cad9f3c6891b82fd22af6f6259b1bb68373beede`). V9 has
54 train episodes and the same five development-validation episodes as v8.
The seven clips add no validation, independent-evaluation, or sealed examples.
The v9 coarse-phase action arm completed; its report is
[`puzzle_bc_v9_coarse_training_cycle_20261207.md`](reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md).

The originally approved annotation file,
`data/annotations/puzzle_manipulation_events_session04_session05_prepared_20261207.json`,
has hash `44ca15b4e3d949dcc6e29bd3e3ee4e100c79687d708f397f78cb26d0ef7811a8`,
but its overlapping supervised intervals fail the production target loader.
A refined non-overlapping version,
`data/annotations/puzzle_manipulation_events_session04_session05_prepared_v2_20261207.json`,
preserves uncertain masks and adds carry/alignment distinctions. Its formal
schema and production target loading have been validated. The user approved
the exact hash
`6adea467a5843a41b98a30393e87dd7868556a662ec098ebcc72e09a2d0bd112` for
auxiliary phase training on six specified train-only episodes. The completed
fine arm used this approval; its record is
`data/annotations/puzzle_phase_fit_approval_session04_session05_v2_20261207.json`.

The event contract is [`puzzle_manipulation_events_v1.schema.json`](../data/annotations/puzzle_manipulation_events_v1.schema.json). Its semantic event labels are pickup, release, failed interaction, pad contact, stable detached placement, and recovery. A release needs visible beam absence with the cube remaining in the world; button activation alone is only pad contact. Stable placement needs detached, settled cube plus sustained activation. Recovery needs an observable failure, changed corrective behavior, and outcome. Engine milestones are external brackets, never policy inputs. Unknown intervals stay masked rather than receiving guessed labels.

An opt-in fine auxiliary head and approved frame-target loader are implemented
in the recurrent training path. It accepts `--puzzle-manipulation-annotations`
and `--puzzle-phase-fit-approval` together with the existing coarse phase
labels and a frozen split. Only high-confidence intervals whose
`fit_approval_id` matches the approval can contribute loss. The separate
approval is bound to the annotation file hash, split ID/digest, session, role,
and video/action/metadata hashes; its schema is
[`puzzle_phase_fit_approval_v1.schema.json`](../data/annotations/puzzle_phase_fit_approval_v1.schema.json).
The fine readout never conditions actions. For a matched arm comparison, set
`--validation-selection-objective action_only` on both v9 arms so an extra
phase loss cannot change checkpoint selection. The original annotation hash has user approval but its overlapping intervals
are rejected by the production loader. The corrected v2 annotation passes
schema and target-loader checks against the separate exact-hash user approval.
It was used only for the six approved train episodes; dev01 remains ordinary
manipulation only.

An analysis-only event annotation draft now covers the two approved session03
clips at
[`puzzle_manipulation_events_session03_prepared_20261207.json`](../data/annotations/puzzle_manipulation_events_session03_prepared_20261207.json).
The missed-seat clip contains a visually supported failed interaction followed
by re-grasp, realignment, activation, and a seated cube at the exit transition;
it is the one genuine recovery example. The other clip is labeled as an
ordinary reseat, with no recovery label. Exact release frames remain unknown,
and the draft has no phase intervals or fit approval. Do not use it for an
auxiliary loss until the exact annotations and training purpose are approved.

Phase annotation preparation is versioned separately at
[`puzzle_manipulation_events_session03_prepared_v2_20261207.json`](../data/annotations/puzzle_manipulation_events_session03_prepared_v2_20261207.json).
It labels only the visually bounded missed-seat failure, corrective recovery,
and medium-confidence placement-verification windows; all fit approvals remain
null. It does not convert the ordinary reseat clip into recovery or infer the
uncertain release action. The one-session annotations are exploratory, not a
held-out score and not permission to fit an auxiliary loss. Obtain a fresh
recovery batch across the assigned maps and the separate annotation-use
approval before using these targets in training.

Two source-reviewed, previously approved teacher demonstrations add recovery
examples from separate session groups. Both show a transient contact while
carrying, changed camera alignment, later release, and button activation
through the exit transition. Exact release frames remain bracketed rather than
assumed. The combined hash-pinned draft is
[`puzzle_manipulation_events_prepared_v4_20261207.json`](../data/annotations/puzzle_manipulation_events_prepared_v4_20261207.json).
It covers four episodes across three train sessions, including the two
session03 human clips. This supplements annotation coverage but does not
replace the new human recovery batch. All phase-fit approvals remain null; the
existing behavior-cloning membership does not authorize annotation
supervision.

The fine phase targets are `approach_unheld`, `pickup_interaction`,
`carry_transit`, `button_alignment`, `deliberate_release`,
`placement_verification`, `failed_interaction`, `recovery`, and `reach_exit`.
Keep the current three-class head (`approach_pickup`, `carry_place`,
`reach_exit`) as a baseline. No rule-based phase controller is added.

The approved v9 split and coarse arm are complete. The matched fine auxiliary
arm used the approved corrected v2 annotation hash and was paused at 19/20
epochs by the user. Its preserved best checkpoint is epoch 8. The event and
validation comparisons are documented in the v9 cycle review. The overall goal resumed on 2026-12-08; the fine training process remains
paused at the user's explicit training hold. Do not restart training
automatically. First run the already authorized bounded neural-only live
diagnostic when the Portal 2 main-menu preflight is satisfied, then decide
whether the incomplete final epoch matters and whether additional phase data
are needed. Current v9 evidence is mixed and mostly in-sample. Compare:

1. Frozen v8, the preserved action baseline.
2. The completed coarse-phase v9 data arm.
3. The paused fine-phase v9 arm using the same episodes, action targets,
   initialization, seed, optimizer budget, action weights, and fixed 0.5
   decoder as arm 2.

Keep the existing three-class phase head and its action-conditioning path in
both v9 arms. The fine arm adds a separate nine-class auxiliary readout from
the same GRU state; its loss trains the shared representation, but its output
never selects or conditions actions. This preserves identical action logits at
initialization and avoids assigning `failed_interaction` or `recovery` to one
coarse parent: either can occur during approach/pickup or placement. Preserve
the v7 checkpoint and coarse architecture as the action baseline.

Fit the same analysis-only nine-class linear probe on frozen GRU states from
each v9 arm, using identical train labels and a session-held-out development
group. The held-out group needs separate exact-hash annotation approval for
development-only scoring; it must not enter the auxiliary loss. Compare probe
balanced accuracy and per-phase recall to test whether the representation
improved. Report the fine head's training metrics as descriptive only. Score
event-level action precision/recall only where the action-to-event interval is
visually supportable, plus false `use` on carry-only intervals.
Keep the 0.5 decoder fixed. Compare frozen-v7, coarse-v9, and
fine-v9 raw interaction scores around pickup, release, failed interaction,
pad contact, and recovery. A phase with fewer than two distinct annotated
episodes across two training sessions remains exploratory. Treat the five
existing validation episodes as reused development validation, never as
independent evaluation or sealed data. If labels are sparse or ambiguous,
report counts and defer a class-level conclusion rather than inferring a win.

Use the same fixed optimizer-step endpoint in the coarse and fine arms; disable
validation-loss early stopping and scheduling for this matched comparison, or
select with a common action-only validation objective. Do not select one arm
with an objective that includes an extra phase loss. Compare representation
probe scores between coarse-v9 and fine-v9 using the same session-held-out
labels, and separately compare action/event outcomes. Evidence for the
fine-phase arm requires improved held-out probe balanced accuracy and better
verified release-event recall, without lower event precision or more
than a five percentage-point rise in carry-only false-use rate. Only then run
the bounded neural-only live diagnostic, reporting visible
detachment, sustained activation, failure stage, and cleanup. No threshold
tuning or checkpoint promotion uses sealed evaluation data. Annotation-derived
phase targets require explicit membership approval when a source set's current
approval excludes annotation tuning; the four ordinary clips added to v8 are
approved for action behavior cloning only.

## Bounded v7 learned diagnostics — completed 2026-12-06

Two bounded attempts used the v7 checkpoint on `shionn_cube_button_v1`: a
20-second run and a 45-second-cap follow-up (the runner's 10-second inactivity
guard stopped the latter after 677 ticks / 28.2 seconds). Both used the neural
policy, passed guarded mouse preflight, and verified input release, virtual
device detachment, and main-menu return. No other chamber was loaded, no
threshold was changed, and no teacher action was used. The follow-up established
pickup followed by transient button activation and deactivation, not a stable
placement. See the linked review above for event timing, action counts, visual
review, baseline comparison, and artifact paths. Use it as exploratory failure
evidence; do not promote the checkpoint or claim reliable placement.

## Bounded v8 learned diagnostic — completed 2026-12-07

One 20-second exploratory run on the same pilot used v8 with the unchanged
0.5 binary threshold and argmax mouse decoder. It recorded cube pickup at tick
137; the four `use` actions at ticks 136–139 bracketed that receipt. The policy
made five forward ticks after pickup, then mostly turned its view; it emitted
no later `use`, button activation, or placement. Its coarse phase head changed
to `carry_place` by tick 143, six ticks after pickup, while the maximum later
raw `use` score was 0.166, below the unchanged 0.5 threshold. The inactivity
diagnostic fired at 13.3 seconds and the runner ended at the 20-second cap.
Mouse preflight passed, with no focus loss or input-injection failure; input
release, device detachment, and main-menu return were verified. This confirms pickup in the
single run but does not show improvement over v7's two trials, which had 19
and 20 forward ticks after pickup. One unpaired run is insufficient to call a
regression. Review and artifact hashes:
[`puzzle_bc_v8_live_diagnostic_20261207.json`](reviews/puzzle_bc_v8_live_diagnostic_20261207.json).

## Historical recording assignment — superseded for the current D1 batch

The following legacy dev01–dev04 assignments remain as prior research context.
Use the four-map commands in the current D1 section above for new collection.

Run these three commands from the repository root in Fish while Portal 2 is at
the main menu with netconsole on port 8020. They capture one focused
carry/place segment per map in the same physical sitting. Change the session ID
for a later sitting; keep each output directory separate. Press `K` after the
cube is released and the button has remained visibly active for at least five
seconds. The skill-focus tag only records intent; the video and action history
must prove the release and sustained activation.

```fish
set session human-curriculum-devtrain-s04-stable-place

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev02 \
    --episodes 0 --max-attempts 1 --duration 90 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus carry_place \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session04/stable_place/dev02

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev03 \
    --episodes 0 --max-attempts 1 --duration 90 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus carry_place \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session04/stable_place/dev03

.venv/bin/python record_dataset.py --no-launch --map shionn_cube_layout_dev04 \
    --episodes 0 --max-attempts 1 --duration 90 --ordered-camera-frames \
    --log-puzzle-progress --output DP-1 --skill-focus carry_place \
    --collection-session-id $session \
    --episodes-root model_attempts/human_curriculum/session04/stable_place/dev04
```

Acceptance: capture-valid video and action rows align; the cube visibly leaves
the carry beam and settles on the pad; activation persists for at least five
seconds; failed placement attempts are not discarded; and cleanup releases
input, detaches devices, and verifies return to the menu. These three clips are
proposed training candidates only. I will review them and prepare a hash-pinned
train-only membership proposal before fitting; do not place them in validation
or evaluation. Fish syntax and `record_dataset.py` argument validation passed
offline for all three commands on 2026-12-06; no recording was started.

## Historical corrective-recovery assignment

After the stable-placement sitting, record one recovery-focused clip on each
development map using the four commands in the [data plan](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md#next-recovery-recording-batch).
Budget 30–45 minutes. Prefer benign missed-pickup corrections on dev01/dev02
and safe missed-seat realignments on dev03/dev04. Each example must show a
failed first attempt, a changed corrective action, and a visible result, with
context before and after; focus metadata alone does not count. Keep failed or
unclear clips for review but do not label them as recovery unless the behavior
is visible. Review and exact-hash train-only approval are required before the
next fit. Once the planned clips are collected and approved, use them with the
already approved training cohort for the next progressive cycle; do not wait
for the 30-per-map target.

## Historical collection batch

The per-chamber curriculum, assignments, and tested recorder semantics are in
[`DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md).
Targets are provisional: 30 training episodes per development chamber at first,
with a justified option to expand to 60. Train near 5, 10, 20, and 30 episodes
per chamber rather than waiting for the full campaign. The completed v4/v6
comparison shows fixed-threshold `use` recall remains low; prepare the next
human batch now; it is independent of mouse preflight. The bounded live v6 run
has demonstrated one learned pickup, then stalled without movement-key actions
while carrying. Favor movement while carrying, button-approach and
placement/corrective clips, plus the per-map gaps described in the data plan.
The four Assignment B.2 recovery clips
are now approved train-only and recorded in immutable v6. Preserve Assignment
A session02 as development validation. Assignment C remains a sealed
session-independent evaluation set; never route it through training, annotation
tuning, or checkpoint selection.

## Experiment limits and reporting

Start each investigation with a capability question, baseline, hypothesis,
data requirement, and decision rule. Target 30–90 minutes; extend only when a
specific next step remains justified. Use exploratory, controlled, and formal
gameplay evaluations distinctly. The 4/5 threshold is for formal capability
milestones, not a precondition for a bounded learned-policy diagnostic. Any
live run must stay within existing authorization, use meaningful neural action
selection when testing the learned policy, and perform full input-release and
main-menu cleanup.

Report validated data coverage, event-level model results, capability stages,
and gameplay outcomes. Software tests are implementation evidence, not proof
of improved intelligence. Compare progress with
[`reviews/2026-11-29_DEVELOPMENT_AUDIT.md`](reviews/2026-11-29_DEVELOPMENT_AUDIT.md).

## Repository and board

Stabilization is time-boxed and separate from research effort. Current checkout
changes are extensive and mixed; do not bulk-stage or push them. Use the current
topic branch `codex/shionn-followup-cleanup-20261201`, stage only reviewed coherent
files, keep generated recordings/caches/checkpoints out of Git, and push only
to an explicitly named repository URL. Update the existing SHIONN Development
project; do not create another board or duplicate issue cards.
