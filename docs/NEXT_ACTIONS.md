# Next actions

Updated 2026-11-30 under the approved data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. One user-approved exploratory learned-policy attempt was completed;
its scope and cleanup are recorded in the linked result. Any further live run
requires separate authorization.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Recorder supports total-attempt caps, intent metadata, stable `--collection-session-id` values, and offline-verified (not live-verified) `K` completion of an integrity-checked focused segment when `--skill-focus` is set. No new campaign recordings are present; semantic outcomes and membership remain review-required. | Assignment A is role-separated: session 1 is a four-layout training candidate pending review and explicit membership approval; session 2 is a separate four-layout development-validation group that must stay out of fitting. Then take the bounded, diversity-first Assignment B mini-batch. After review and hash-pinned approval, add train-only skill captures through a new frozen-split version. | Human recording session and live desktop availability. Per-map commands are required for targeted clips because unsuccessful attempts retry that same map. The held-out session uses known layouts and is not unseen-configuration evidence. |
| 2 | Learned manipulation | The approved split v2 has 25 training episodes and 12,647 non-idle action rows. The train rows contain 76 `use` positives (0.60%), which form 52 contiguous action spans: 38 teacher one-tick spans and 14 spans from six human clips lasting 2–4 frames. These are encoded action spans, not independently verified successful interactions. The data also has 87 left-strafe, 68 right-strafe, 2 reverse, and no jump/fire positives. In the approved live diagnostic, the policy issued 47 forward and 51 mouse-action ticks, then stayed idle after 6.25 seconds; it emitted no `use` and produced no interaction or goal events. The focus guard stopped it at 50.03 seconds. This is one exploratory failure, not a reliability estimate; no learned manipulation is demonstrated. | Complete and review fresh Assignment A session 1 as a train candidate and session 2 as session-held-out development validation; then collect the first diverse Assignment B interaction mini-batch. After hash-pinned review/approval, train a new baseline on the versioned training cohort and evaluate it on the fresh session split. Do not repeat fits against the reused single validation episode. | Requires new event-rich recordings and membership review/approval. The previous permission covered one live diagnostic only; request separate approval before another gameplay run. The button-detector clip membership question remains separate from behavior-cloning membership. |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A reported named-start capture is absent from the current checkout. | Search supplied artifacts for the already reported named-start recording; do not request a replacement yet. Establish valid starts for future varied demonstrations. | User's recording location if it is outside the checkout; collision and repeatability checks before named-start collection. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

## Collection batch prepared for the next human session

The assignments and tested recorder semantics are in
[`DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md).
Provisional targets are 8 additional full solves; about 30 approach/pickup,
30 carry/place, 10–15 interaction/recovery, and 15–20 search/reacquisition skill
clips; and 6–10 independent validation demonstrations. These are adjustable
targets, not permission to reuse evaluation data for training. Assignment A and
the first diversity-balanced skill mini-batch are ready; human recording can
proceed independently of the button center annotations.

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
