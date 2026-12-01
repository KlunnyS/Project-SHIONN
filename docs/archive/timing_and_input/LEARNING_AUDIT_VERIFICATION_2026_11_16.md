# Learning audit verification — 2026-11-16

Status: verified audit work complete. The supplied request ended mid-sentence in
the goal-to-scene section; that fragment is unavailable and no missing requirements
are inferred. The November
16 PDF was not located in the searched repository/docs or accessible attachment
file inventory. Claims below are from the prompt, not an independently read PDF.
No gameplay, GPU training, source-data changes or promotion has been performed.

## Evidence reconciliation so far

| Claim / question | Classification | Current evidence |
|---|---|---|
| Frozen visual-goal backbone may keep dropout active in training | Confirmed defect, corrected | ResidualBlock has Dropout2d; visual trunk projection has Dropout. requires_grad_(False) did not prevent run_visual_goal_epoch's model.train(True) from enabling them. VisualGoalRecurrentPolicy now keeps a fully frozen base in eval mode, including immediately after source initialization. |
| November 2 proved causal action/observation label timing correct | Incorrect reading of stronger source evidence | HISTORY_TIMING_AUDIT_2026_11_02 explicitly separates exact cache/live tensor parity from unmeasured frame exposure and causal label lag. Its flow-based offsets varied and did not justify a global shift. |
| Same-row action accumulation precedes image selection | Confirmed recording contract, not by itself a proven repair | Recorder snapshots/reset input accumulated since the previous reset, then selects latest asynchronously received image. Dataset constructs history ending at row t and returns actions[t]. Camera receive time is not render exposure. |
| Therefore +1 target shift is universally correct | Unverified hypothesis | Keyboard state persists, mouse is interval displacement, input windows are not individual event times, camera delivery/response latency remains uncertain. No alignment/caches/checkpoint semantics changed. |
| Visual-goal crops should carry appearance without privileged coordinates | Implemented interface, experimental usefulness | Shared visual trunk on repeated RGB crop, persistent embedding/readout and CPU tests exist. This does not prove representation matching, localization, navigation or autonomous goal selection. |

## Explicit timeline

Within recording tick t: physical evdev events update held key state and accumulated
mouse counts; input snapshot brackets t capture/reset those counts; the recorder
selects the latest complete camera-pipe frame; frame receive and sample times are
logged; row t writes image t and snapshot t. Mouse interval begins at the previous
snapshot/reset, except the initial window and discard boundaries. Per-event input
timestamps and actual compositor exposure are not preserved by this contract.

Training stack t is the four episode-local RGB observations through image t and
its unchanged target is row t's action. Live inference receives/selects an image,
builds the same ordered stack, predicts, then applies keyboard transitions and a
relative mouse pulse; a later game response becomes visible after engine/render/
capture latency. Equal tensors do not establish equal causal action timing.
A held movement key can remain correct after an image even when its transition
preceded it. A mouse displacement is not a held velocity. Consequently keyboard
and mouse lag evidence must be assessed separately, with episode/discard bounds.

## Frozen-backbone fix

VisualGoalRecurrentPolicy overrides train(): the adapter/projection follow the
requested mode, while a base whose parameters are all frozen stays in eval mode.
initialize_from_recurrent applies that rule immediately. Unfreezing the base
restores ordinary train/dropout behavior. State-dict/checkpoint architecture keys
are unchanged. A synthetic dropout probe tests exact repeated-crop determinism,
backbone mode/gradient freeze and intentional unfreezing. Full regression suite: 505 tests passed (23.114 seconds). This is a software fix, not a trained navigation result.

Replay/control and copycat evidence reconciliation and any additional diagnostics
remain under investigation; no expensive retraining is justified by this partial
assessment.

## Completed offline investigation

The coordinate-goal warm-start path has the same frozen-base mode safeguard as
the visual-crop path. These fixes affect experimental adapter training; they do
not establish the cause of the deployed feedforward policy's wandering.

Four exposed November 15 recordings were inspected with
`scripts/analysis/analyze_recording_timing.py`; results are in
[the input-window report](../../reviews/learning_input_windows_20261116.json).
Every noninitial image receipt falls inside its approximate mouse accumulation
window (176, 103, 83 and 75 windows respectively). Median receipt-to-snapshot
latencies are 27.83, 20.83, 23.77 and 11.69 ms. Thus labels can straddle observation
availability. Neither a uniformly retrospective target nor a universal +1 repair
is established. No labels, caches or checkpoint timing semantics were changed.

`scripts/analysis/analyze_action_transitions.py` compared existing corrected validation CSVs:
39,769 rows across 200 episodes, with identical ordered expected-target hashes.
On 1,439 binary-action-change frames, deployed/GRU exact binary accuracy was
31.97%/28.49%; on 38,130 sustained frames it was 86.60%/86.50%.
See [the cohort-verified report](../../reviews/learning_transitions_v2_20261116.json).
This confirms a transition weakness in these saved predictions. It does not
establish copycat learning: change frames have different difficulty and class
balance. Raw tiny mouse onset may quantize to zero, so raw-onset idle rates must
not be interpreted as bin-classification errors.

The earlier repeated-history intervention increased idle predictions from
19/144 to 84/144 and mouse error from 56.74 to 102.95 (October 31 report).
History dependence is supported; pathological copycat reliance remains a
hypothesis because the intervention also removes useful motion cues.

## Replay reliability and remaining measurement limits

Existing `run_expert_replay.py` already validates a successful oracle source,
source/map identity, initial pose and mouse settings, and runs raw before binned
replay using one production input pulse per tick. It rejects catch-up timing and
excessive drift. No valid completed oracle source/replay pair was found; live
fidelity therefore remains unverified. No acceleration, pulse-splitting or bin
representative changes are justified yet.

Camera telemetry now optionally logs measured XYZ from the same marked response;
it is diagnostic information only, never a policy input. Late responses discard
position as well as angles. `scripts/analysis/analyze_expert_replay.py` reports tick drift,
completion, available position and coarse camera-response windows, preserving
missing evidence explicitly. Window-level yaw/count ratios are proxies, not
per-pulse calibration. Existing human recordings lack per-frame engine pose, so
human-versus-replay accumulated route/angle drift remains unmeasured.

Follow [the existing oracle procedure](EXPERT_ACTION_REPLAY_2026_11_12.md), using
`model_attempts/expert_oracle_20261116/sources_pending` as the new source root.
It requires the desktop capture/control environment and an actual installed map
path. After one successful, reviewed recording, run:

```bash
.venv/bin/python run_expert_replay.py --episode EPISODE_PATH
```

That command validates and plans only. The same command with `--execute`, under
the documented desktop environment, is a separate user-executed live action.
After raw/binned attempts, prepare a new report with:

```bash
.venv/bin/python -m scripts.analysis.analyze_expert_replay \
  --attempt RAW_ATTEMPT_JSONL --attempt BINNED_ATTEMPT_JSONL \
  --output model_attempts/expert_oracle_20261116/replay_analysis.json
```

Do not authorize retraining merely because this infrastructure is ready.

## Visual-goal representation

CPU inspection of four exposed crops used pinned recurrent source SHA256
`338906faa5328ccbe6ace33b946b6adce1775c2cb5487ed2cecb237fd2a1f41b`.
Repeated frozen-trunk features were exactly deterministic after the fix.
Square resize versus mean-color letterboxing produced cosine similarity
0.7371, 0.9877, 0.7180 and 1.0000. See
[the feature report](../../reviews/visual_goal_features_20261116.json).
The scene trunk distinguishes these images, but aspect-ratio sensitivity and
cross-goal similarities warrant evaluation. Four development crops cannot show
semantic usefulness, generalization or superiority of a dedicated encoder.
The newly initialized projection has not been trained or evaluated for gameplay.

The persistent global crop embedding is concatenated with temporal policy
features. It provides no explicit spatial matching/localization operation.
That is an architectural limitation to measure, not a demonstrated coding defect.
Visual crops remain available at inference without coordinates or Hammer events;
telemetry remains supervision/reset/evaluation only. Preserve this interface
until controlled evidence warrants replacement.

## Separate controlled experiments, not a combined retraining run

All proposals retain the eligible source checkpoint, frozen data membership,
action semantics, optimizer, update budget, seeds and autonomous evaluation cohort.
Each comparison changes only its named factor; record configuration and hashes.

| Proposal | Sole intervention | Required checks |
|---|---|---|
| Action-change sampling | Reweight episode-local action transitions | Report sustained/change metrics separately and autonomous completion; preserve validation weighting. |
| Wider history spacing | Increase observation-history stride | Match training/inference time spacing and episode-local padding; leave action interval unchanged. |
| History dropout | Drop/repeat selected historical observations during training | Specify deterministic augmentation seed/rate; test intact and repeated history without changing targets. |
| Stationary-start exposure | Reweight eligible genuine stationary-to-moving segments | Preserve valid waits, distinguish useful movement initiation from false movement during waits. |

These are prepared hypotheses, not approved training jobs. Resolve raw replay
fidelity and collect sufficiently precise timing evidence before deciding whether
any target-alignment comparison is justified. Existing paired visual-goal work
remains intact; no new large collection batch or membership promotion is needed
for these offline findings.

## Readiness and next user action

No gameplay, recordings, GPU training or checkpoint promotion was performed.
The next informative live action is one successful oracle human demonstration,
then reviewed raw/binned replay under the existing runbook. This measures control
fidelity before attributing navigation failures to learning. The incomplete request fragment is not part of the verified scope. Navigation improvement remains untested.

## Additional claim classifications and code evidence

| Finding | Classification | Evidence / location |
|---|---|---|
| Raw recorded replay reproduces human navigation | Unverified hypothesis | Existing bounded machinery in expert_action_replay.py and run_expert_replay.py; no completed qualifying live comparison found. |
| Mouse splitting or different bin representatives improve control | Unverified hypothesis | wrapper.py apply_action uses a single relative pulse; no measured comparison justifies altering this contract. |
| Transition behavior is weaker than sustained-action behavior | Supported hypothesis, measured on saved validation predictions | scripts/analysis/analyze_action_transitions.py and cohort-verified report; difficulty/class imbalance remain confounders. |
| Excessive copycat reliance explains wandering | Supported investigation hypothesis, not established cause | Repeated-history ablation demonstrates dependence; does not distinguish useful temporal cues from shortcut learning. |
| Crop representations are nondeterministic when fully frozen | Confirmed defect, corrected for training mode | models/imitation/visual_goal.py and recurrent.py goal-policy train overrides; tests/test_visual_goal.py. |
| Existing crop encoder has proven useful semantics | Unverified hypothesis | scripts/analysis/audit_visual_goal_features.py measures frozen trunk stability and sensitivity only; no goal-conditioned gameplay test. |
| The current adapter explicitly localizes a crop in the scene | Incorrect | models/imitation/visual_goal.py combines global features; explicit spatial correspondence is absent. |
| Policy requires Hammer coordinates at deployment | Incorrect for visual-goal interface | Persistent crop and visual observation path in visual_goal.py/visual_goal_dataset.py; diagnostics do not become network inputs. |
| History/cache tensor mismatch remains the demonstrated timing defect | Already resolved in prior engineering work | November 2 tensor parity evidence; causal target selection is a separate unresolved question. |

Recording ownership is implemented in recorder.py's input snapshot/camera selection
loop. Dataset.py, recurrent sequence loading and visual_goal_dataset.py retain
same-row targets. run_imitation.py retains inference-before-input submission.
No baseline default, architecture identifier, action codec or deployed checkpoint
was changed. New diagnostic CLI files write new reports and reject nonfinite or
malformed input; they do not alter recordings or dataset membership.

## Replay preparation continuation

[The current desktop handoff](EXPERT_REPLAY_READY_2026_11_16.md) defines exact source,
plan, gated execution and analysis commands, comparison limits and evidence-based
next decisions. Source validation now requires explicit completed capture validity;
episode-name collisions fail closed. No historical data was reclassified.

## Action-label alignment continuation

The [dedicated alignment report](ACTION_LABEL_ALIGNMENT_2026_11_16.md) compares
922 frames and 2,998 historical applied live ticks, preserving labels and sources.
No fixed shift is selected; +1 remains a future-interval hypothesis rather than
a causal result. An interactive viewer and separate short calibration are ready.

## Final diagnostic preparation

The [current control/timing handoff](CONTROL_TIMING_DIAGNOSTICS_2026_11_16.md)
adds opt-in bounded event/reset tracing and source-linked ownership validation,
corrects the calibration map-load command, and defines raw/binned drift review
with explicit uncertainty.527 regression tests passed. No label offset or
checkpoint compatibility changed; live reproduction is still unverified.
