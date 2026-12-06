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
| 1 | Human data campaign | Assignment A session01 remains train-only; session02 remains development validation. Assignment B has 12 valid clips. Eight approach/pickup and carry/place clips are train-only in v5; its other four show ordinary manipulation, not recovery. The user approved those four exact hashes train-only as ordinary manipulation on 2026-12-06; they are not yet in v7. Assignment B.2 yielded four corrective-recovery clips, approved train-only in immutable v6. Two Dec. 6 dev01 clips—one ordinary carry/place and one genuine missed-seat correction—are approved train-only in immutable v7. | Record one stable carry/place demonstration on each of `dev02`–`dev04`: stop movement before release, drop the cube onto the visible pad, and keep activation visible for at least five seconds. Use the same physical session ID across the three commands below. | The approved four-clip addendum is `docs/proposals/puzzle_bc_assignment_b_ordinary_manipulation_addendum_20261206.json`. Stable placement is estimated at 45–60 minutes. Keep video/action alignment and cleanup; retain failed attempts. New recovery clips also require behavior review and exact-hash train-only approval before the next controlled fit. The full 30-per-chamber targets remain provisional and do not gate training. |
| 2 | Learned manipulation | The matched Dec. 6 v6/v7 fit used the same initialization, seed, architecture, five development-validation episodes, and fixed 0.5 decoder. V7 improved `use` ranking (AP 0.444→0.501) but not fixed-threshold recall (4/21 ticks) or matched spans (2/10). Two v7 live diagnostics both picked up the cube and issued 19–20 forward ticks while carrying. In the 45-second-cap run, button activation at tick 320 was followed by release at tick 340; all emitted `use` actions were confined to the pickup burst, and the cube remained tethered in reviewed contact frames. No stable placement or goal completion. | Finish semantic event review of existing approved training clips. Then review and approve both the stable-placement batch and the new recovery batch; add the already approved four ordinary-manipulation clips only to a new immutable train split. Run one matched same-architecture fit with unchanged decoder; do not wait for full quotas. Afterward, run a bounded neural-only placement diagnostic under existing authorization. | The score-by-stage evidence and controlled experiment gates are recorded in [`puzzle_bc_v7_live_diagnostic_20261206.json`](reviews/puzzle_bc_v7_live_diagnostic_20261206.json). At the only observed live pad-contact interval, `use` scores stayed near 0.02 and peaked at 0.03482, so lowering 0.5 is unsupported. Event-level placement precision/recall is not estimable yet: no visually verified cube-release event occurred in either run. The explicit `carry_place` phase label merges carrying and placement; latent GRU separation remains untested without visually verified state labels. The v6-to-v7 gameplay comparison is suggestive only (separate sessions, not paired). |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A targeted search of the checkout and `/mnt/extra/Project-SHIONN/local_storage/model_attempts` found no `human_named_start_validation_v1` episode; only the automated v17 approach artifact is present. | Obtain the location of the user-reported human recording and review its hashes, frame/action integrity, start provenance, and cleanup before assigning any membership role. Do not request a replacement recording. | Requires the supplied artifact path if it is outside the searched roots. The named-start pose is BSP-pinned and repeatedly restored, but interaction clearance is not established by the automated approach. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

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
