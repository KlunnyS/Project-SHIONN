# Next actions

Updated 2026-12-04 under the revised per-chamber data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. The v4/v6 training cycle and fixed-decoder comparison are complete.
Two authorized v6 live attempts stopped at guarded mouse preflight with
inconsistent yaw; both verified menu cleanup and neither issued policy actions.
Do not bypass preflight or retry until the mouse-to-camera path is reliable.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 remains train-only; session02 remains development validation. Assignment B has 12 valid clips. Eight approach/pickup and carry/place clips are train-only in v5; its other four are ordinary manipulation, not recovery. Assignment B.2 yielded four corrective-recovery clips, approved train-only in immutable v6. | Prepare the next batch toward 10 episodes per chamber: dev01/dev02 add four each; dev03/dev04 add five each. Include two diverse carry/place clips per map because v6 predicted zero placement-aligned spans; prioritize missed pickup cases on dev02/dev04 and search/reacquisition on dev03/dev04. The detailed commands and acceptance criteria are ready. | Initial target remains 30 per chamber: 10 complete and 5 in each of approach/pickup, carry/place, recovery, exploration/reacquisition. Expand toward 60 only if evidence supports it. Vary routes, visibility and sessions; do not claim initial-pose diversity until named starts are validated. All 20 current command combinations passed argument validation without starting Portal 2. |
| 2 | Learned manipulation | The paired v4/v6 cycle is complete: same v2 initialization, seed, optimizer/schedule, fixed mouse bins, unchanged 0.5 decoder, and the same five v4 validation episodes. V6 adds eight approved skill and four approved recovery clips (41 vs 29 train episodes; 16,732 vs 13,572 usable action rows). Fixed decoding improved represented movement F1 (forward .884→.918; left .333→.465; right .539→.611), and v6 predicts 2/4 pickup-aligned `use` spans but 0/4 placement-aligned spans. Backward, jump and portal fire are absent from this validation set; mouse-bin gains are modest. | Keep the next human batch targeted at placement and genuine recovery, while adding varied turning/search examples only where current per-chamber coverage is missing. Once mouse-to-camera preflight has a verified cause and fix, run one bounded v6 neural-policy diagnostic with no teacher actions. Next fit near ten episodes per chamber after the prepared batch is reviewed and exact train membership approved; do not wait for all 30. | The five-episode development set gives action-label evidence only. Two live attempts stopped before policy control: -40 mouse pulses yielded +92.71° then 0.00° on retry, outside the 0.25°–20° preflight band. Both cleaned up to menu. Root cause is unknown; do not bypass or repeat preflight. Do not tune thresholds or select checkpoints on sealed data. Full evidence: [`puzzle_bc_v4_v6_training_cycle_20261204.json`](reviews/puzzle_bc_v4_v6_training_cycle_20261204.json). |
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
human batch now; it is independent of the automated mouse preflight. V6 only
predicts pickup-aligned interaction spans, so favor placement/corrective clips
and the per-map gaps described in the data plan. The four Assignment B.2 recovery clips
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
