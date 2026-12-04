# Next actions

Updated 2026-12-04 under the revised per-chamber data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. The v4/v6 training cycle and fixed-decoder comparison are complete.
The guarded Gamescope mouse-capture refresh now passes preflight twice. A
bounded 20-second v6 diagnostic demonstrated one learned cube pickup, then
stalled in carry with no movement-key actions. Keep the existing guarded
preflight and use the fresh data to target the next cycle.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 remains train-only; session02 remains development validation. Assignment B has 12 valid clips. Eight approach/pickup and carry/place clips are train-only in v5; its other four are ordinary manipulation, not recovery. Assignment B.2 yielded four corrective-recovery clips, approved train-only in immutable v6. | Record the prepared batch toward 10 episodes per chamber: dev01/dev02 add four each; dev03/dev04 add five each. Include two distinct carry/place clips per map: continuous movement while carrying through button approach and stable placement, plus a missed seat followed by visible realignment and another attempt. Prioritize missed pickup on dev02/dev04 and search/reacquisition on dev03/dev04. | Initial target remains 30 per chamber: 10 complete and 5 in each of approach/pickup, carry/place, recovery, exploration/reacquisition. Expand toward 60 only if evidence supports it. Vary routes, visibility and sessions; do not claim initial-pose diversity until named starts are validated. Commands, effort, acceptance criteria, and dependent experiment are prepared in the data plan. |
| 2 | Learned manipulation | V6 has now demonstrated one engine-confirmed learned pickup in a 20-second exploratory run (four consecutive learned `use` ticks; event at tick 135). It then selected `carry_place` but issued no movement-key action across 334 ticks; mean forward probability was 0.291 under the unchanged decoder, and the button was never activated. The first five-second run moved toward the cube but stopped before interaction. This is a bounded capability demonstration, not reliability or the March milestone. The paired offline v4/v6 comparison still shows improved represented movement F1 and 2/4 pickup-aligned vs 0/4 placement-aligned action spans on the reused five-episode validation set. | Collect the approved diverse carry/place and correction clips, review integrity and genuine behavior, prepare exact hash-pinned train-only membership approval, then run the next paired fit near ten episodes per chamber. Keep v6 as baseline and compare fixed-decoder action and event outcomes without sealed data. The corrected mouse preflight has passed twice; the next useful live diagnostic follows the new fit and focuses on learned carrying/placement. | Live evidence: 473 actions applied, 0 focus losses, 0 injection failures, one `cube_picked_up`, no `button_activated`, no terminal goal. Post-pickup movement-key commands were all zero; model issued some camera turns and triggered a policy-freeze diagnostic. Both runs performed full release/device-detach/focus restoration and verified main-menu cleanup. See [`puzzle_bc_v4_v6_training_cycle_20261204.json`](reviews/puzzle_bc_v4_v6_training_cycle_20261204.json). Do not tune thresholds or select checkpoints on sealed data. |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A targeted search of the checkout and `/mnt/extra/Project-SHIONN/local_storage/model_attempts` found no `human_named_start_validation_v1` episode; only the automated v17 approach artifact is present. | Obtain the location of the user-reported human recording and review its hashes, frame/action integrity, start provenance, and cleanup before assigning any membership role. Do not request a replacement recording. | Requires the supplied artifact path if it is outside the searched roots. The named-start pose is BSP-pinned and repeatedly restored, but interaction clearance is not established by the automated approach. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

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
