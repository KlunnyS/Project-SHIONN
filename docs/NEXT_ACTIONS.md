# Next actions

Updated 2026-12-01 under the approved data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. One user-approved exploratory learned-policy attempt was completed;
its scope and cleanup are recorded in the linked result. Any further live run
requires separate authorization.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 is train-only in v3; session02 is validation-only in v4. Assignment B yielded 12 valid full runs (3,061 aligned rows) across four layouts and three intent categories. Ten menu returns are verified; first two Source acknowledgements timed out. | Obtain approval for the eight exact approach/pickup and carry/place candidates in `docs/proposals/puzzle_bc_human_skill_batch_session01_train_proposal_20261201.json`; arrange four true interaction-recovery clips, one per layout, in a later sitting. | The eight candidates remain `training_approved=false` until approval. The four interaction-recovery-intent clips did not establish a failure followed by correction. One session, ordinary starts only; no independent evaluation. Keep Assignment C sealed until checkpoint/scoring freeze. |
| 2 | Learned manipulation | Split v4 remains 29 train / 5 validation / 0 evaluation. On four untouched session02 clips the frozen v2 checkpoint predicts 0/19 positive `use` ticks and hits 0/8 encoded press spans; move_w recall 89.1%, move_a 15.0%, move_d 21.4%. Its raw `use` scores rank action ticks above chance (ROC-AUC 0.893, AP 0.120 vs 2.45% prevalence), but overlap and stay below the unchanged 0.5 threshold. This remains teacher-forced action scoring, not semantic event or gameplay success. Assignment B is not cached or in a split; eight proposed approach/pickup and carry/place clips add 2,096 source rows and 39 positive `use` ticks across 16 spans if approved; four genuine recovery examples remain missing. | Resolve the exact membership approval for the eight proposed clips and collect/review the four recovery examples. Then create one dedicated cache and immutable v5 train group, validate against v4, and run one bounded CNN/GRU comparison against the saved v2 replay baseline. | The score ranking suggests some action-level signal but does not justify choosing a new threshold on these same four clips. Prefer adding the approved skill/recovery evidence before a fit; do not wait for all 30-clip provisional quotas. Keep session02 as development validation and `eval01`/sealed data excluded. Live learned evaluation requires separate authorization. |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A targeted search of the checkout and `/mnt/extra/Project-SHIONN/local_storage/model_attempts` found no `human_named_start_validation_v1` episode; only the automated v17 approach artifact is present. | Obtain the location of the user-reported human recording and review its hashes, frame/action integrity, start provenance, and cleanup before assigning any membership role. Do not request a replacement recording. | Requires the supplied artifact path if it is outside the searched roots. The named-start pose is BSP-pinned and repeatedly restored, but interaction clearance is not established by the automated approach. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

## Collection batch and next human session

The assignments and tested recorder semantics are in
[`DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md).
Provisional targets are 8 additional full solves; about 30 approach/pickup,
30 carry/place, 10–15 interaction/recovery, and 15–20 search/reacquisition skill
clips; and 6–10 independent validation demonstrations. These are adjustable
targets, not permission to reuse evaluation data for training. Assignment A sessions 1 and 2 are complete. Assignment B's 12 clips are
integrity-valid; eight approach/pickup and carry/place examples await exact
train-only membership approval, while four interaction-recovery-intent clips
need a genuine correction example. The prepared next human recording task is
four clips with a safe missed interaction followed by recovery, one per layout,
in a new physical sitting (about 20–30 minutes); the exact command is in the
data plan. Assignment C remains a sealed two-session validation collection to
run only after checkpoint, decoding, and scoring are frozen. Keep candidates
out of training until review and membership approval. Human skill recording
remains separate from button-detector membership.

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
changes are extensive and mixed; do not bulk-stage or push them. Use the new
topic branch `codex/shionn-data-first-20261130`, stage only reviewed coherent
files, keep generated recordings/caches/checkpoints out of Git, and push only
to an explicitly named repository URL. Update the existing SHIONN Development
project; do not create another board or duplicate issue cards.
