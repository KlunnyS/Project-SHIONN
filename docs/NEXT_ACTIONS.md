# Next actions

Updated 2026-12-01 under the approved data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. One user-approved exploratory learned-policy attempt was completed;
its scope and cleanup are recorded in the linked result. Any further live run
requires separate authorization.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session 1 has 4/4 valid `goal_reached` captures across `dev01`–`dev04` (1,146 aligned rows/frames). User approved the exact hash-pinned episodes for train-only use; they are cached and registered in split v3. The post-capture retry submitted input release, but menu return remains unverified. The original `cleanup.json` predates the recordings and is not their cleanup evidence. | Before another capture, have the user verify/return Portal 2 to its main menu. Record Assignment A session 2 in its own held-out development-validation sitting. In a later physical sitting with a new session ID, collect a 12-clip train-candidate skill mini-batch: one clip per map for each of approach/pickup, carry/place, and interaction/recovery; review coverage before adding volume. | User's separate recording sitting and menu readiness. Session 2 uses known layouts and is not unseen-configuration evidence; neither set is independent acceptance evaluation. The session02 and targeted-skill commands request `--log-puzzle-progress`; event times share the action-frame monotonic clock and will be visual-review cues only until live emission is confirmed. Assignment C now has a prepared eight-solve, two-session protocol after checkpoint/scoring freeze; it is sealed session-independent evaluation on known layouts, not unseen-configuration evaluation. |
| 2 | Learned manipulation | Split v2 has 25 train episodes, 12,647 usable rows, and 76 `use` positive ticks across 52 action spans. Its single teacher validation episode is insufficient for another fit. The Nov. 30 live v2 diagnostic idled after 6.25 seconds, emitted no `use`, and had no interaction or goal events. A separate pre-fit replay on Dec. 1 session01 data (not yet used to train) had 0/22 `use` recall, 6/77 left-strafe recall, and 15/88 right-strafe recall; forward recall was 85.1%. This is not validation evidence. A separate probability replay on the same future-train cohort found `use` ROC AUC 0.895 but zero positive ticks at the default 0.5 decision; lower thresholds traded missed positives for many false positives. Do not tune from these clips; gather interaction-rich data and use grouped held-out comparison. The four approved session01 clips now also have visually reviewed phase boundaries in the v3 annotation map (19/30 episodes labeled across train plus validation); no model has been fitted from these labels. | Do not fit immediately: collect the first targeted mini-batch and session02 held-out demos, then review event/action alignment and coverage before a bounded CNN/GRU experiment. After fitting/model selection is complete, freeze checkpoint/scoring before recording the separate two-session Assignment C evaluation set. Preserve the same startup lead-in behavior used in the existing human cohort. Do not wait to fill all provisional 30-per-skill quotas; review this first mini-batch and session02, then decide whether a bounded fit is informative. Do not claim improvement from training loss alone or the old single validation episode. | Current split v3 has 29 train episodes, 13,572 usable rows, 98 `use` ticks over 60 encoded action spans, one reused teacher validation episode, and no evaluation episodes. Press spans are not interaction outcomes. The v3 phase map has 19 labeled and 11 null entries but does not add an independent validation session. Five map labels are represented, but configuration metadata is sparse: 8/29 fingerprints across four pilot-map configurations; no cached start IDs or map hashes, and no independent evaluation. Locate the previously reported named-start capture before considering a replacement; keep `eval01` sealed. Further live evaluation requires separate authorization; the prior approval covered one diagnostic. |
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
targets, not permission to reuse evaluation data for training. Assignment A
session 1 is complete; session 2 remains held out for development validation.
Resolve the recorded menu-cleanup failure before the next capture, then use
the session-2 command in the data plan. The first diversity-balanced skill
mini-batch follows; human recording remains separate from button detector
membership.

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
