# Next actions

Updated 2026-12-01 under the approved data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. One user-approved exploratory learned-policy attempt was completed;
its scope and cleanup are recorded in the linked result. Any further live run
requires separate authorization.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 has four exact hash-pinned train clips in v3. Session02 produced four valid `goal_reached` clips (1,005 aligned rows) and the recorder verified input release and Source-acknowledged menu return. A hash-pinned addendum and split v4 place all session02 clips in validation only. | In a separate later sitting, record Assignment B’s 12-clip skill mini-batch: four maps × approach/pickup, carry/place, and interaction/recovery. Review actual behavior and context before proposing train membership. | User’s later physical sitting. Keep one session ID across the 12 invocations. `--skill-focus` is intent only; press `K` after the target behavior plus outcome, keeping 5–10 seconds of preceding context. Session02 covers known layouts and is development validation, not independent configuration evaluation. Assignment C remains sealed until checkpoint and scoring freeze. |
| 2 | Learned manipulation | Split v4 has 29 train episodes and 13,572 usable rows with 98 positive `use` ticks over 60 spans. Session02 adds four held-out human validation clips (776 usable rows, 19 positive `use` ticks, 8 spans) plus logged pickup/activation/release cues; event times are not exact action labels. No model has been fit on session01 or evaluated on session02. The old v2 replay on session01 had 0/22 `use` recall, 6/77 left-strafe and 15/88 right-strafe recall, with 85.1% forward recall; this is future-train diagnostic evidence, not validation. | Do not retrain yet. Review the first targeted skill batch and its temporal context, prepare a hash-pinned train proposal, then decide whether one bounded CNN/GRU comparison has enough skill coverage against v4 validation. Do not wait to fill all provisional 30-per-skill quotas. Keep session02 out of training and phase-label tuning. If a candidate wins offline, freeze checkpoint/scoring before Assignment C. | Current v4 has 23 base-train and 5 base-validation episodes; two extra groups add 6 train episodes, with no evaluation data. Training `use` density remains 0.72% and the 98 ticks are action bursts, not verified interaction outcomes. Validation has four human session02 episodes and one reused teacher clip; session02 phase labels are null. Five map labels remain represented, but only 8/29 train episodes have configuration fingerprints; no cached start IDs or map hashes. `eval01` remains sealed. Any learned gameplay evaluation needs separate authorization. |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A reported named-start capture is absent from the current checkout. | Search supplied artifacts for the already reported named-start recording; do not request a replacement yet. Establish valid starts for future varied demonstrations. | User's recording location if it is outside the checkout; collision and repeatability checks before named-start collection. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

## Collection batch and next human session

The assignments and tested recorder semantics are in
[`DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md).
Provisional targets are 8 additional full solves; about 30 approach/pickup,
30 carry/place, 10–15 interaction/recovery, and 15–20 search/reacquisition skill
clips; and 6–10 independent validation demonstrations. These are adjustable
targets, not permission to reuse evaluation data for training. Assignment A sessions 1 and 2 are complete: session01 is train-only and
session02 is held-out development validation with menu cleanup verified. The
next human assignment is the 12-clip targeted skill mini-batch in a separate
sitting; use the tested command loop in the data plan. Keep those candidate
clips out of training until behavior and membership are reviewed. Human skill
recording remains separate from button-detector data membership.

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
