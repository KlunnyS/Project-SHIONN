# Next actions

Updated 2026-12-06 under the revised per-chamber data-first development plan. This is the
single active queue; older investigation notes remain evidence, not competing
priorities. The v4/v6 and matched v6/v7 training cycles are complete. A fresh
readiness check found Portal 2 closed and no listener on port 8020; the next
bounded learned diagnostic is prepared but waits for Portal 2 to be opened with
netconsole enabled at port 8020.

## Current workstreams

| Priority | Workstream | State | Next deliverable | Dependency / gate |
|---:|---|---|---|---|
| 1 | Human data campaign | Assignment A session01 remains train-only; session02 remains development validation. Assignment B has 12 valid clips. Eight approach/pickup and carry/place clips are train-only in v5; its other four are ordinary manipulation, not recovery. Assignment B.2 yielded four corrective-recovery clips, approved train-only in immutable v6. Two Dec. 6 dev01 clips—one ordinary carry/place and one genuine missed-seat correction—are approved train-only in immutable v7. | Use the v6/v7 learning curves and fixed-decoder replay to prioritize the next varied batch, focusing on dev02–dev04 gaps, carrying movement, pickup correction and search/reacquisition. Avoid another nearly identical dev01 recording unless a measured weakness calls for it. | Initial target remains 30 per chamber: 10 complete and 5 in each of approach/pickup, carry/place, recovery, exploration/reacquisition. Expand toward 60 only if evidence supports it. Vary routes, visibility and sessions; do not claim initial-pose diversity until named starts are validated. Commands, effort, acceptance criteria, and dependent experiments are prepared in the data plan. |
| 2 | Learned manipulation | V6 demonstrated one engine-confirmed learned pickup, then no movement-key actions during 334 carry/place ticks. The matched Dec. 6 v6/v7 fit used the same initialization, seed, architecture, five development-validation episodes, and fixed 0.5 decoder. V7 improved `use` ranking (AP 0.444→0.501) and validation loss slightly, but fixed-threshold recall stayed 4/21 ticks and 2/10 action spans; tick precision fell 0.80→0.67. This is not demonstrated placement. | Run one bounded v7 learned-policy diagnostic on the authorized `shionn_cube_button_v1` pilot when Portal 2 and its port-8020 netconsole are available. Neural decisions must control the actions; use the existing guarded mouse preflight, 20-second limit, and release/device-detach/main-menu cleanup. Do not advance to another chamber. | Training and fixed-decoder scoring are complete; evidence is in [`puzzle_bc_v6_v7_training_cycle_20261206.json`](reviews/puzzle_bc_v6_v7_training_cycle_20261206.json). Readiness check found no Portal 2 process and no port-8020 listener; user must launch Portal 2 with `-netconport 8020` and leave it at the main menu. Sealed data were not loaded and no thresholds were tuned. |
| 3 | Button detector feasibility | The approved 150-frame roles remain 11 train / 4 evaluation clips across 5 / 2 session groups. Visibility triage retains visible, partial, absent-from-view, and uncertain cases; 39 visible centers now have source-pixel coordinates reviewed at native video resolution. The v2 180-step feasibility fit is complete. | Retain the checkpoint as research-only. Do not repeat or tune on these same two evaluation groups. Any new detector comparison needs more diverse sessions and annotation independent of red-component localization. | v2 heatmap: 7/7 visible detected, 3/7 within 16 px at 640×360 input scale, 1/15 absent false positives, median 2D center error 24.91 px. The v1 checkpoint got 3/7 within 16 px and 0/15 false positives on the same labels (median 23.51 px). Color baseline: 4/7 detected, all four within 16 px, 0/15 false positives, median 2D error 1.205 px. The annotation aid used red appearance, so comparison is partly biased; neither result supports integration or generalization. |
| 4 | Environmental awareness | Memory-aware button reacquisition has one replicated fixed-start success; cube reacquisition and placement remain unverified. The heatmap feasibility result is available. | Prioritize diverse search/reacquisition clips and test cube reacquisition on a fresh start when the environment is available; avoid repeating button threshold or heatmap fits on the same small holdout. | Requires new session/configuration coverage; fixed-start evidence does not establish reusable exploration. |
| 5 | Chamber and start diversity | Four development layouts have one Nov. 28 full human solve each. `eval01` remains reserved. A targeted search of the checkout and `/mnt/extra/Project-SHIONN/local_storage/model_attempts` found no `human_named_start_validation_v1` episode; only the automated v17 approach artifact is present. | Obtain the location of the user-reported human recording and review its hashes, frame/action integrity, start provenance, and cleanup before assigning any membership role. Do not request a replacement recording. | Requires the supplied artifact path if it is outside the searched roots. The named-start pose is BSP-pinned and repeatedly restored, but interaction clearance is not established by the automated approach. |
| 6 | Reference teacher | Frozen reference remains independently preserved. Historical 4/6 overall and 3/5 latest five-run batch; no current evidence makes teacher reliability a prerequisite. | Limit teacher work to a specific failure with a justified short comparison. | Existing bounded gameplay authorization only. |

## First bounded learned diagnostic

The v7 checkpoint loads successfully through the live inference class and emits
the ten expected action heads. Its SHA-256 is
`ff7b260587800f45b922ee6baf3a3f2861102ab0d29c52c77452b4b98ca4dc4b`.
This verifies checkpoint compatibility, not gameplay behavior. Once Portal 2 is
running at the main menu with netconsole on TCP 8020, run this single 20-second
exploratory diagnostic from the repository root in Fish. `--no-launch` prevents
the runner from starting another game instance. The neural checkpoint selects
actions; no teacher controller or learned-action substitution is enabled.

```fish
set -l run (mktemp -d model_attempts/learned_puzzle_bc_v7.XXXXXX)
echo "$run"
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
    --checkpoint /mnt/extra/Project-SHIONN/puzzle_bc_dev_20261206_cycle/v7/checkpoints/best.pt \
    --virtual-policy-input --keep-focused --mouse-preflight \
    --hyprland-focus-guard --hyprland-confine-pointer --output DP-1 \
    --max-seconds 20 --record-video --recording-dir "$run" \
    --log-file "$run/attempt.jsonl"
.venv/bin/python score_puzzle_attempt.py "$run/attempt.jsonl"
```

The run remains on `shionn_cube_button_v1`; the runner must release held
inputs, detach its virtual device, finalize artifacts, and return the game to
the main menu on exit. Review the log, video, score, and cleanup record together.
Treat the outcome as exploratory capability evidence, not an acceptance result
or a basis for threshold/checkpoint selection. Preserve the checkpoint and
evaluation boundaries regardless of outcome.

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
