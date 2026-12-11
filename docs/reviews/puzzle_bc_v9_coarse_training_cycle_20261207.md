# V9 coarse vs fine-phase training cycle

**Status:** Coarse arm complete. The matched fine-phase arm was paused by the
user during epoch 20 after 19 complete epochs. Best and latest checkpoints are
preserved. No live gameplay was run for this cycle.

## Question

Does adding the approved stable-placement and recovery recordings to v8 improve
the existing action policy under its coarse phase supervision, and what
interaction failure remains for the matched fine-phase experiment?

## Data and checkpoints

- The active frozen split is
  `data/splits/puzzle-bc-dev-2026-12-v9.json` (SHA-256
  `41177d653f24973be3c404d1cad9f3c6891b82fd22af6f6259b1bb68373beede`). It
  contains 54 train episodes and the same five development-validation episodes
  as v8. The seven new recordings are train-only; no validation, independent,
  or sealed role changed.
- The new group is
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/human_stable_recovery_session04_05`.
  It contains three visually supported stable placements, three recovery
  examples (session05 dev02–dev04), and one ordinary-manipulation example
  (session05 dev01). The latter is not counted as recovery.
- V8 remains frozen at
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261206_cycle/paired_v7_v8_action_only/v8/checkpoints/best.pt`
  (SHA-256
  `ac07b9f0677b8e9f4ef7241e23d4e04db493376d480a2b7dddfe24634468b02f`).
- The selected v9 coarse checkpoint is
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/coarse/checkpoints/best.pt`
  (SHA-256
  `99d823a4777663b73260fdea330c43a785d9941b3c7826885ed43ec04ffbb737`),
  selected at epoch 2 by the shared action-only validation objective. The last
  checkpoint is retained separately and is not selected.
- Training used v8 initialization, seed 20261207, fixed mouse bins, GRU hidden
  size 256, sequence length 8, burn-in 4, batch size 8, learning rate
  0.0002, weight decay 0.0001, uniform sampling, `use` positive weight 5,
  brightness 0.05, contrast 0.10, no horizontal flip, no scheduler, and a
  fixed 20-epoch budget. The run completed 7,100 optimizer steps in 1h 10m 50s.
  V9 had 2,833 train sequence samples and 187 validation sequence samples.

## Results

| Measure | Frozen v8 | V9 coarse best | Scope |
|---|---:|---:|---|
| Action-only validation loss | 2.6272 | 2.7476 | Same five reused development episodes; both used for checkpoint selection |
| Full binary-action exact accuracy | 82.94% | 82.33% | 1,483 usable validation frames, custom live-format recurrent replay |
| `use` precision at fixed 0.5 | 0.391 | 0.556 | Same 21 positive validation frames |
| `use` recall at fixed 0.5 | 0.429 (9/21) | 0.476 (10/21) | Same validation frames |
| `use` ROC-AUC | 0.981 | 0.933 | Reused development validation, not independent evaluation |
| `use` average precision | 0.499 | 0.471 | Reused development validation, not independent evaluation |
| `use` Brier score | 0.01275 | 0.01153 | Reused development validation |
| Coarse phase accuracy | 100.00% | 99.72% | Same validation episodes; 707 labeled frames |

The v9 train loss fell to 1.3122 by epoch 20 while validation action loss rose
to 3.1568. The best v9 checkpoint was epoch 2, before that divergence. The
frozen v8 run used a different seed and plateau scheduler, so v8-to-v9
differences are descriptive and do not isolate the causal effect of the seven
recordings.

### Interaction scores on the seven new train clips

These are deliberately labeled **in-sample** for v9 because all seven clips
belong to its training split. The v8 replay is on these same clips and is not a
held-out estimate for the v9 model.

| Measure | Frozen v8 | V9 coarse best |
|---|---:|---:|
| Binary-action exact accuracy, 4,753 frames | 64.44% | 82.66% |
| `use` precision / recall at fixed 0.5 | 0.025 / 0.250 | 0.377 / 0.442 |
| `use` ROC-AUC / average precision | 0.699 / 0.104 | 0.975 / 0.410 |
| `use` Brier score | 0.0663 | 0.0113 |
| Pickup event windows detected | 5/11 | 8/11 |
| Release event windows detected | 1/6 | 0/6 |
| All pickup/release windows detected | 6/17 | 8/17 |
| Failed-interaction windows with a false 0.5 crossing | 0/3 | 1/3 |

For the event-window summary, an interaction event is detected when any `use`
score within its annotated action interval reaches 0.5. A failed-interaction
false alarm is any 0.5 crossing inside one of the three annotated negative
windows. Those windows vary substantially in duration, so event precision
against them is an exploratory summary, not a population precision estimate.

The fixed decoder is unchanged at 0.5. V9 raised pickup interaction-window
scores (mean event maximum 0.661 versus 0.451 for v8), while release maxima
fell (0.225 versus 0.341). No v9 release event crossed 0.5. In the reviewed
release windows plus or minus eight frames, the mean per-event maximum score
was 0.225 on the labeled action span, 0.216 before it, and 0.257 after it.
This does not support a threshold-only explanation: scores stay low around the
release opportunities. On the same clips, v9's mean score over
placement-verification intervals was 0.032, versus 0.313 for v8, and its mean
over failed-interaction intervals was 0.044, versus 0.103. This indicates
stronger suppression after placement and during failures, alongside the
missed release action.

The in-sample AUC/AP and score summaries show that v9 can rank the recorded
interaction frames well after fitting, but the fixed 0.5 decoder still misses
all six release events. The seven-clip set contains only 12 release-action
frames, so class-level conclusions remain exploratory. ROC-AUC and AP here do
not establish generalization or justify threshold adjustment.

## Interpretation and next step

The coarse v9 arm improved in-sample pickup detection and validation `use`
precision/recall modestly, but it did not improve action-only validation loss
or binary exact accuracy against v8. Most importantly, pickup and release now
separate sharply: pickup scores rose, release scores declined, and no release
was decoded. The current evidence supports testing whether finer temporal phase
supervision helps the GRU distinguish carry/alignment from deliberate release;
it does not support a decoder threshold change or an architectural replacement.

The corrected phase annotation file is
`data/annotations/puzzle_manipulation_events_session04_session05_prepared_v2_20261207.json`
(SHA-256
`6adea467a5843a41b98a30393e87dd7868556a662ec098ebcc72e09a2d0bd112`). Its
formal JSON Schema validation passed using an isolated `jsonschema` install,
and the production loader accepted the exact annotation and split hashes.
The user approved this exact annotation hash for auxiliary phase training only
on the six specified train clips. The separate approval record is
`data/annotations/puzzle_phase_fit_approval_session04_session05_v2_20261207.json`
(SHA-256
`5f8950096d9c80ee719103f45799fa7966eb1b14775507d721775dba51b4ec96`).
Uncertainty masks were preserved; session05 dev01 has no phase-fit membership.

### Fine auxiliary phase arm, paused after epoch 19

The fine arm used the same v8 policy initialization, 54-episode train split,
five reused validation episodes, seed, optimizer and action-only checkpoint
selection as the coarse arm. It added only the approved nine-class auxiliary
phase loss. The action decoder remained fixed at 0.5. The user asked to pause
training during epoch 20; the interrupted epoch did not produce metrics or a
checkpoint. The `last.pt` artifact is epoch 19 (step 6,745); the selected
`best.pt` is epoch 8 (step 2,840), chosen by action-only validation loss.

| Artifact | Result |
|---|---|
| Best fine checkpoint | `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/fine/checkpoints/best.pt`, SHA-256 `49faff3abdd96cfe8407a147988b9e53c6120c677fe3913b48a5932ed9897128` |
| Latest checkpoint | `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/fine/checkpoints/last.pt`, SHA-256 `7c5d31570e1ed25fedc5a630401ca42287cf81a91ec070add46f2a889edf8f1b` |
| Training log | 19 complete epochs; 6,745 optimizer steps; last complete epoch training loss 1.3626, action-only validation loss 3.2028 |
| Best validation point | Epoch 8, action-only loss 2.7367, versus coarse best 2.7476 at epoch 2 |
| Fine-label coverage | 1,926 high-confidence frames in six approved training clips; uncertainty masks excluded |

Training loss continued to fall while action validation loss rose after the
early best point, so overfitting is evident. The small epoch-8 validation-loss
advantage over coarse is descriptive on the same reused checkpoint-selection
set, not independent evidence.

### Interaction and phase comparisons

The fixed 0.5 decoder was used unchanged. Event scoring is on the seven v9
training clips and is **in-sample** for both v9 models. It must not be read as
generalization.

| Measure | v9 coarse best | v9 fine best | Evidence scope |
|---|---:|---:|---|
| Pickup event windows detected | 8/11 | 11/11 | In-sample train clips |
| Release event windows detected | 0/6 | 6/6 | In-sample train clips |
| All pickup/release windows | 8/17 | 17/17 | In-sample train clips |
| Event recall / precision vs failed windows | 0.471 / 0.889 | 1.000 / 0.944 | In-sample; precision proxy uses only three negative windows |
| Mean event-span score, pickup | 0.625 | 0.875 | Per-event means, then averaged |
| Mean event-span score, release | 0.217 | 0.775 | Per-event means, then averaged |
| Failed-interaction windows with false 0.5 crossing | 1/3 | 1/3 | In-sample; three windows only |
| Frame `use` precision / recall | 0.377 / 0.442 | 0.419 / 1.000 | In-sample, 52 positive action frames |
| `use` ROC-AUC / average precision | 0.975 / 0.410 | 0.996 / 0.728 | In-sample |
| Binary-action exact accuracy | 82.66% | 84.30% | In-sample, 4,753 frames |
| Reused-validation binary exact accuracy | 82.33% | 83.41% | 1,483 frames, five development episodes |
| Reused-validation `use` precision / recall | 0.556 / 0.476 | 0.435 / 0.476 | 21 positive frames |
| Reused-validation `use` ROC-AUC / AP | 0.933 / 0.471 | 0.983 / 0.555 | Same five reused development episodes |
| Reused-validation `use` Brier score | 0.01153 | 0.01233 | Lower is better |

The fine arm's sampled training events show that its interaction action scores
now cross the unchanged decoder on every recorded release. This is a strong
within-cohort change from coarse v9, but all seven clips were in the fitting
set. On reused validation, recall did not improve over coarse (10/21); precision
fell from 0.556 to 0.435 while average precision increased. This mixed result
does not establish improved placement behavior or justify promotion.

For all 11 pickup and six release intervals detected by the fine checkpoint,
the first 0.5 crossing occurred at the first sampled frame of the annotated
`use` action span (0-frame offset). Coarse v9 detected eight pickup intervals,
seven at offset 0 and one at offset 1, and no release intervals. This describes
frame-index timing inside the labeled action span, not wall-clock latency or
causal visual response time. The event score analysis uses the same fixed
decoder and no threshold tuning.

The fine phase head itself does **not** yet cleanly separate release. On the
epoch-8 training confusion matrix, deliberate-release labels were predicted
correctly on 0/12 labeled frames and were instead mostly classified as
placement verification (11/12). Pickup was 10/14, carry 196/212, alignment
193/211, verification 1,443/1,457, and failed interaction 1/20. The aggregate
95.69% fine-phase training accuracy is dominated by the long verification
intervals; there are no supervised approach, recovery, or exit frames in this
annotation set. These are in-sample counts, not a held-out representation
probe. They suggest the extra phase task helped the action output on the
recorded releases, but its explicit phase readout still conflates release and
verification, with very sparse release supervision.

### Current readiness and next step

The overall development goal was paused after this review, then resumed by the
user on 2026-12-08. The training process remains paused at the user's explicit
training hold; do not restart training without an explicit resume instruction. A fresh live
preflight found no Portal 2 process and no listener on port 8020; Firefox was
the active window. The user action required for a live run is to launch Portal
2 with Steam launch option `-netconport 8020` and leave it at the main menu.
Once work resumes and live readiness is confirmed, use the existing bounded
neural-only diagnostic with the fine epoch-8 checkpoint, with cleanup and menu
return verified. Do not tune the threshold or use validation/sealed data for
selection. No additional recordings are requested until the v9 evidence
identifies a concrete weakness; the sparse release supervision is one such
candidate, but a live result should inform whether more data are needed.

## Artifacts

- Training metrics and checkpoints:
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/coarse/checkpoints/`
- Paused fine-arm metrics and checkpoints:
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/fine/checkpoints/`
- Event-score replay, including per-event window scores:
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/interaction_event_scores_v8_vs_v9_coarse.json`
- Updated v8/coarse/fine event-score replay:
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/interaction_event_scores_v8_coarse_fine.json`
- Fixed validation replay:
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/validation_metrics_v8_vs_v9_coarse.json`
- Updated v8/coarse/fine validation replay:
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/validation_metrics_v8_coarse_fine.json`
- One-off scoring scripts (kept with the ignored external experiment artifacts):
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/scoring/score_interactions.py`
  and `score_validation.py`.
- Source policy and training entry point:
  `models/imitation/inference.py`, `models/imitation/recurrent.py`, and
  `models/imitation/train_bc.py`.
