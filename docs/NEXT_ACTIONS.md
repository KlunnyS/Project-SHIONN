# Next actions

Updated 2026-12-11 under the revised per-chamber data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. The v4/v6, matched v6/v7, v8, and v9 coarse-data training cycles
are complete. Two bounded v7 and one bounded v8 learned-policy diagnostics
have run on the pilot with verified cleanup; stable release and sustained
button activation remain undemonstrated. Four v9 fine live starts on
2026-12-08 include two preflight stops (`getpos` timeout, then 0.00-degree yaw)
and two bounded 20-second neural runs. With the focus guard retained but
`--hyprland-confine-pointer` omitted, mouse preflight passed at +/-4.055
degrees. This suggests, but does not prove, an interaction between the
temporary confinement rule and Gamescope relative capture. The first run picked
up the cube at tick 210, then held it over or immediately beside the visible red
pad with the carry beam attached; no `use` was emitted in approximate ticks
360–443, and exact cube-pad contact is uncertain. In the repeat, the policy
emitted 12 `use` ticks and received two pickup events (ticks 157 and 382), but
no button activation; the late `use` spans had no deliberate-release phase
argmax. Neither run achieved verified stable placement. Cleanup and menu return
were verified after both gameplay runs. The v9 fine auxiliary
arm was paused
by the user after 19/20 epochs. Its best checkpoint detected 11/11 pickups and
6/6 releases on the seven training clips, but these results are in-sample; the
fine phase head classified 0/12 release frames correctly. Reused validation is
mixed. Detailed evidence and limits are in
[`puzzle_bc_v9_coarse_training_cycle_20261207.md`](reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md).
The initial live attempt and same-map repeat evidence, action counts, visual
review, artifact hashes, and limitations are in
[`puzzle_bc_v9_live_diagnostic_20261208.json`](reviews/puzzle_bc_v9_live_diagnostic_20261208.json). Same-frame offline replay of v8, coarse v9, and fine v9 yielded zero decoded `use` actions in the first run's plausible pad window at the fixed 0.5 decoder; fine scores were modestly above coarse (mean 0.0256 vs 0.0177). The repeat emitted 12 `use` ticks in four spans and had two pickup receipts, but no button activation or stable placement. Same-frame replay found 2/2 pickup-receipt overlap for fine v9 versus 1/2 for v8/coarse v9; in ticks 370–410 the fixed decoder emitted 10 fine-v9, 5 v8, and 0 coarse-v9 use ticks. The unmatched spans are not semantically labeled releases, and fine phase argmax never selected deliberate release at emitted use ticks. This is an action-selection difference, not verified placement or release precision; it does not justify threshold tuning or checkpoint promotion. Keep training paused.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | The seven session04/session05 clips and the Dec. 10 session06 batch are reviewed. Session06 dev02 and dev04 show failed-seat corrections; dev03 is ordinary manipulation only. The three session06 captures pass row/frame alignment, timestamp, frame-ID, and cleanup checks. Their exact-hash train-only proposal is pending. | Obtain approval for [`puzzle_bc_human_release_recovery_session06_train_proposal_20261210.json`](proposals/puzzle_bc_human_release_recovery_session06_train_proposal_20261210.json). If approved, create immutable v10 with three train-only clips (two recovery, one ordinary), preserve all five reused validation episodes, and prepare the matched controlled training cycle. | The two recovery clips show button activation for only about 1.9 and 2.5 seconds, below the five-second target; exact release frames remain uncertain. No session06 data enter training until the proposed hashes are approved. Preserve all independent/sealed roles. |
| 2 | Learned manipulation | Coarse v9 completed; the user paused matched fine v9 during epoch 20 after 19 complete epochs. Fine epoch-8 best reduced action-only validation loss to 2.7367 vs 2.7476 coarse. On the seven train clips, fine detected all 11 pickup and 6 release events at the unchanged 0.5 decoder; coarse detected 8/11 pickup and 0/6 release. These are in-sample. On reused validation, fine action exact accuracy was 83.41% vs 82.33% coarse, recall was unchanged at 10/21, precision was lower (0.435 vs 0.556), AP higher (0.555 vs 0.471), and Brier slightly worse (0.01233 vs 0.01153). The fine auxiliary phase head still confused release: 0/12 labels correct, mostly predicted as placement verification. A second same-map 20-second live run emitted 12 `use` ticks in four spans and received two pickup events (ticks 157 and 382), but no button activation; stable placement remains unverified. These two live runs show pickup/reacquisition and some learned interaction selection, not successful placement or a model gain. | Overall goal resumed on 2026-12-08; fine-arm training remains paused under the explicit training hold. The v9 coarse/fine comparison and both bounded live traces are now reviewed. Do not restart training while the hold remains or tune the 0.5 decoder from these two trials. Any new data request should target the demonstrated gap: temporally clear deliberate release onto the pad, followed by detached stable placement and sustained button activation. | v8 and coarse v9 are preserved. Fine best checkpoint: `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/fine/checkpoints/best.pt` (epoch 8); last: `.../last.pt` (epoch 19). Two earlier starts failed preflight; the no-confinement run passed at +/-4.055 degrees, ran 444 ticks, picked up at tick 210, and held the cube near the pad late without a verified release. Cleanup and menu return were verified. Preserve all independent/sealed boundaries and do not promote based on reused validation or train-only events. |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A targeted search of the checkout and `${SHIONN_ARTIFACT_ROOT}/local_storage/model_attempts` found no `human_named_start_validation_v1` episode; only the automated v17 approach artifact is present. | Obtain the location of the user-reported human recording and review its hashes, frame/action integrity, start provenance, and cleanup before assigning any membership role. Do not request a replacement recording. | Requires the supplied artifact path if it is outside the searched roots. The named-start pose is BSP-pinned and repeatedly restored, but interaction clearance is not established by the automated approach. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

The v8 behavior-cloning candidate was trained on the same 47-episode train
roster as its selected checkpoint and the same five reused development
validation episodes as v7. On the fixed 0.5 decoder, v8 increased recorded
`use`-tick recall (9/21 vs 4/21) and action-span recall (5/10 vs 2/10), while
lowering precision (0.391 vs 0.667 tick precision; 0.625 vs 1.00 span
precision). Average precision and calibration summaries were slightly worse.
This is a validation tradeoff, not evidence of generalization or semantic
release improvement. See the paired comparison in the external cycle directory
and the architecture note.

A checkpoint-weight counterfactual on the v7 carry follow-up and v8 live log
found that the coarse phase residual modestly lowers `use` odds in carry, but
does not explain the missing placement decision: zeroing that residual offline
still leaves the maximum carry/contact scores below 0.052, with no 0.5-decoded
action. Do not spend the next cycle retuning this residual or threshold. Use
the assigned stable-placement and recovery examples to test whether the
policy learns release timing and event distinctions. Full method and exact
source fingerprints are in
[`puzzle_bc_v8_live_diagnostic_20261207.json`](reviews/puzzle_bc_v8_live_diagnostic_20261207.json).

An in-sample event-score replay of the four reviewed train clips found v8
crossed the unchanged 0.5 interaction decoder in 6/8 unique annotated pickup
or release action intervals, compared with 4/8 for v7. Two of three release
intervals were detected by v8; none were detected by v7. Annotation-relative
span precision stayed 0.667, while frame precision and calibration worsened.
This is diagnostic only because both models trained on the same episodes; it
does not support threshold tuning or checkpoint selection. See
[`puzzle_bc_v7_v8_train_event_score_replay_20261207.json`](reviews/puzzle_bc_v7_v8_train_event_score_replay_20261207.json).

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

## Next human recording task — stable placement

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

## Following human recording task — corrective recovery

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

## Collection batch and next human session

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
