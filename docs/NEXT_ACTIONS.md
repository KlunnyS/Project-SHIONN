# Next actions

Updated 2026-12-02 under the approved data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. One user-approved exploratory learned-policy attempt was completed;
its scope and cleanup are recorded in the linked result. Any further live run
requires separate authorization.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 remains train-only; session02 remains validation-only. Assignment B yielded 12 valid runs (3,061 aligned rows) across four known layouts. Eight exact approach/pickup and carry/place clips are approved train-only and registered in v5. The four Assignment B recovery-intent clips were reviewed as ordinary manipulation only; see the [classification](reviews/puzzle_bc_assignment_b_recovery_review_20261202.json). The new Assignment B.2 sitting produced four valid recovery candidates (1,725 aligned rows), visually reviewed and hash-pinned in the [session02 proposal](proposals/puzzle_bc_human_recovery_session02_train_proposal_20261202.json). One additional dev01 capture is invalid and excluded. | Obtain the user's exact-hash approval for the four B.2 clips for train-only behavior cloning. If approved, add them as one session-grouped cache group in immutable v6. | No training membership is granted by the recorder focus tag. Preserve all captures; keep all new clips out of validation, independent evaluation, promotion, deployment, `eval01`, and sealed data. One cleanup record did not verify menu return on dev02; input release and device detach succeeded, and the final dev04 cleanup verified menu return. |
| 2 | Learned manipulation | Current approved split v5 contains 37 train, five validation, and zero evaluation episodes. The approved Assignment B group adds 1,655 usable rows after the standard idle trim, including 39 positive `use` ticks in 16 spans. The v5-aligned phase map preserves reviewed v4 boundaries and assigns null phase targets to all eight new skill clips. Exact membership is recorded in [the approval report](reviews/puzzle_bc_assignment_b_membership_20261202.json). A [train-only v4/v5 profile](reviews/puzzle_bc_v4_v5_training_cohort_coverage_20261202.json) confirms 211 additional GRU chunks, 165 more left-strafe ticks, 115 more right-strafe ticks, and 39 more use ticks; these are action labels, not learned gains. No model was trained. A fresh fixed-checkpoint replay on untouched session02 scores 0.8925 ROC-AUC / 0.1201 AP; positive-score median 0.208 (max 0.344), negative median 0.064 (max 0.440). At the unchanged 0.5 decoder it predicts 0/19 ticks and 0/8 action spans (event precision undefined, recall 0). Raw Brier/ECE are 0.0282/0.0622; a fixed inverse-class-weight diagnostic gives 0.0228/0.0089 but is not selected or deployed. These are action-label metrics, not semantic interaction or gameplay success. Full score, calibration and timing audit: [report](reviews/puzzle_bc_v2_interaction_score_audit_20261202.json). | After the four B.2 episodes receive exact train-only approval, create immutable v6 and extend the phase map with action-only null entries. Run the paired controlled comparison: same existing CNN/GRU architecture, initialization, seed, optimizer, decoder and v4 validation; v4 training cohort as baseline versus v6 expanded cohort. Report per-frame score distributions, unchanged-decoder tick and event-level precision/recall, calibration, timing, and per-episode behavior. | Do not tune a threshold or select a checkpoint on sealed independent data. Keep session02 as development validation. No training until B.2 membership is approved; do not wait for full provisional quotas after this focused batch. Prepare a bounded learned gameplay diagnostic after offline scoring and request any gameplay authorization required by the current scope. |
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
targets, not permission to reuse evaluation data for training. Assignment A
sessions 1 and 2 are complete. Assignment B's 12 clips are integrity-valid; its
eight approach/pickup and carry/place examples are approved train-only in v5.
The four Assignment B.2 recovery clips are now visually reviewed, structurally
validated, and proposed for train-only membership in the linked session02
proposal. Await exact-hash approval before caching them or training. Assignment
C remains a sealed two-session validation collection to run only after
checkpoint, decoding, and scoring are frozen. Human skill recording remains
separate from button-detector membership.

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
