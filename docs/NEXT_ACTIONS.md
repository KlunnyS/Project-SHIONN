# Next actions

Updated 2026-12-06 under the revised per-chamber data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. The v4/v6 and matched v6/v7 training cycles are complete. Two
bounded v7 learned-policy diagnostics have now run on the pilot with verified
cleanup; the next learning target is stable release and sustained button
activation. A cohort audit found abundant generic `use` labels but few
individually reviewed release/correction sequences; the full evidence and
qualification are in
[`puzzle_bc_v7_live_diagnostic_20261206.json`](reviews/puzzle_bc_v7_live_diagnostic_20261206.json).

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 remains train-only; session02 remains development validation. Assignment B has 12 valid clips. The four ordinary-manipulation clips are now cached and train-only in v8 under a separate exact-hash group; they are not recovery labels and their approval excludes annotation tuning. Assignment B.2 recovery clips remain train-only in v6; two Dec. 6 dev01 clips (ordinary carry/place and one genuine missed-seat correction) remain train-only in v7. | Record one stable carry/place demonstration on each of `dev02`–`dev04`, then one corrective-recovery clip on each development map as assigned below. Keep the same physical session ID across each sitting's map commands. | Stable-placement and recovery batches are estimated at 45–60 and 30–45 minutes. Keep video/action alignment and cleanup; retain failed attempts. Both new batches need behavior review and exact-hash train-only approval before the next fit. Full 30-per-chamber targets remain provisional and do not gate training. |
| 2 | Learned manipulation | V7's matched v6/v7 fit improved `use` ranking (AP 0.444→0.501) but not fixed-threshold recall (4/21 ticks) or matched spans (2/10). Two v7 live diagnostics both picked up the cube and issued 19–20 forward ticks while carrying; one had transient button activation, but the cube remained tethered. A frozen representation probe reached 0.667 balanced accuracy across approach/carry/pad-contact, but misread 6/9 pad-contact frames as carry; it is exploratory because v7 trained on all clips. | After the stable-placement and recovery batches are reviewed and approved, make v9 from v8 plus those clips. Run a matched coarse-phase data arm and fine-grained auxiliary-phase arm from the same v7 initialization, then an event-level analysis and bounded neural-only placement diagnostic. | The four ordinary clips are already in v8 (47 train, five validation, no evaluation). Keep v7 immutable. The new annotation contract is [`puzzle_manipulation_events_v1.schema.json`](../data/annotations/puzzle_manipulation_events_v1.schema.json). The fine-phase arm needs explicit annotation-supervision approval for every source set whose current membership approval excludes annotation tuning. Keep the 0.5 action decoder fixed; do not add a scripted phase controller. The live v7 stage-score evidence and comparison gates are in [`puzzle_bc_v7_live_diagnostic_20261206.json`](reviews/puzzle_bc_v7_live_diagnostic_20261206.json). |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A targeted search of the checkout and `/mnt/extra/Project-SHIONN/local_storage/model_attempts` found no `human_named_start_validation_v1` episode; only the automated v17 approach artifact is present. | Obtain the location of the user-reported human recording and review its hashes, frame/action integrity, start provenance, and cleanup before assigning any membership role. Do not request a replacement recording. | Requires the supplied artifact path if it is outside the searched roots. The named-start pose is BSP-pinned and repeatedly restored, but interaction clearance is not established by the automated approach. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

## Fine-grained phase-supervision experiment — prepared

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
phase loss cannot change checkpoint selection. No fine annotation set has
approval yet, and the path has not been fitted or runtime-verified.

The fine phase targets are `approach_unheld`, `pickup_interaction`,
`carry_transit`, `button_alignment`, `deliberate_release`,
`placement_verification`, `failed_interaction`, `recovery`, and `reach_exit`.
Keep the current three-class head (`approach_pickup`, `carry_place`,
`reach_exit`) as a baseline. No rule-based phase controller is added.

After the assigned stable-placement and recovery batches are reviewed and
approved, create v9 from v8 plus the new exact-hash train groups, preserving the
same five development-validation episodes and all sealed roles. Compare:

1. Frozen v7, the existing coarse-phase reference.
2. A coarse-phase v9 data arm.
3. A fine-phase v9 arm using the same episodes, action targets, initialization,
   seed, optimizer budget, action weights, and fixed 0.5 decoder as arm 2.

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
