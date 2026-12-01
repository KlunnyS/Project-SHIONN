# Goal-directed navigation: current status

**November 18 current priority.** Open-loop replay review is closed provisionally. Run the six-attempt visual-policy screen on existing checkpoints (10–15 minutes). Additional demonstrations depend on the observed failure; budget one reviewed takeover first. Prior replay handoffs below are historical. [Results, commands and collection gates](../session_reports/CLOSED_LOOP_HANDOFF_2026_11_18.md).

Updated 2026-11-17. Dated reports preserve earlier knowledge; use this page for
current status and the next diagnostic.

## Current reliability result and next action

Latest handoff: [terminal movement-margin probe](../timing_and_input/TERMINAL_MARGIN_PROBE_2026_11_17.md).
The reversed release block completed with1/2 goals per condition, so release is
not a dependable cure. The source's final W is held at goal-trigger recording
termination. A new four-run diagnostic compares normal replay with up to125ms
of explicitly synthetic movement-only extension. Do not run more release-order
blocks, reinterpret historical scores or start training from this evidence.

Current handoff: [release-probe trajectory review](../timing_and_input/RESET_RELEASE_TRAJECTORY_REVIEW_2026_11_17.md).
The four-run release probe completed: explicit2/2, baseline1/2. All four used
identical320 actions and matched starts; successful-successful route variation
exceeded fail/pass variation. Release benefit is unproven. A separate reversed
four-run plan (clear/baseline/baseline/clear) tests the first-run ambiguity.
Do not repeat the original block or start a decoder/training experiment.

The [replay-order/reset review](../timing_and_input/REPLAY_ORDER_RESET_REVIEW_2026_11_17.md) supersedes
the earlier baseline handoff: the complete block was raw4/4, binned2/4, with
binned passes in first slots. All eight videos and28 pose comparisons were
reviewed. Small same-codec divergence starts near first movement, while initial
poses/idle stability/preflight match. Order and reset causality remain unknown.
Next is the prepared four-run release probe, not another8-run decoder block.
Old frozen plans are retained as historical records and reject changed code.

- [Timing calibration](../timing_and_input/TIMING_CALIBRATION_REVIEW_2026_11_17.md) passed:721 matched
  frames, valid event/reset ownership, no gaps/dropped trace events. No retry needed.
- [Human oracle source](../../reviews/expert_source_review_20261117.json) passed:320 matched
  frames and goal_reached. No additional source demonstration is needed now.
- [First replay pair](../timing_and_input/EXPERT_REPLAY_REVIEW_2026_11_17.md): raw reached the goal;
  binned exhausted its source/release budget without a terminal event. Both passed
  logged input/focus/scheduling checks. Quantization merits confirmation.
- The repeat is complete: raw2/2, binned0/2 across one frozen source. The
  [quantization investigation](../mouse_quantization/MOUSE_QUANTIZATION_DRIFT_2026_11_17.md) found
  measurable cumulative mouse-count error and route divergence, but cannot yet
  isolate codec effects from timing/run variation. The eight-attempt
  counterbalanced baseline plan is ready; no codec/label/default/checkpoint
  change or training approval follows from the offline results.

The [control/timing handoff](../timing_and_input/CONTROL_TIMING_DIAGNOSTICS_2026_11_16.md) documents
commands and gates; its calibration and source-collection prerequisites are now
completed. [Self-paced calibration](../timing_and_input/SELF_PACED_TIMING_CALIBRATION_2026_11_17.md)
remains available for future diagnosis, not a currently requested recording.

The [November16 verification](../timing_and_input/LEARNING_AUDIT_VERIFICATION_2026_11_16.md) corrected
frozen goal-backbone dropout. The [alignment investigation](../timing_and_input/ACTION_LABEL_ALIGNMENT_2026_11_16.md)
and subsequent calibration still do not establish an optimal causal target shift.
Offset0 remains the compatibility default; +1 is a hypothesis. One successful raw
route is positive evidence, not universal input reliability or learned navigation.
Persistent visual-goal development and exposed-development split restrictions remain.

## What is implemented

- Existing imitation policies and action semantics remain loadable; the deployed
  `v5_recovery_proactive_v3/best.pt` checkpoint has not been replaced.
- Optional observation gating, GRU memory, coordinate goals and persistent visual
  crop goals have separate architecture/config contracts. None of these additions
  has demonstrated an autonomous navigation improvement in this work.
- The visual-crop path has checkpoint/inference support, episode-local sequences,
  wait-loss masks, source/crop/split checks, bounded BC helpers and CPU
  counterfactual tools. Current goal datasets are not approved for training.
- Recorder failures retain invalid partials; registered starts use fresh bounded
  telemetry verification. Setup waypoint/terminal events prevent recording.
- The user built goal_choice_v1 and verified ready, A/B, exit and timeout events.
  **A is the RIGHT floor button; B is the LEFT cube.** Success means region entry,
  without interaction or a required settled stop.

## Current data and next action

Two A/B pairs have been captured and reviewed: the original doorway pair and the
registered interior_01 pair. All four trajectories remain exposed development
material, outside the proposed clean train/evaluation cohort. Per-episode crops,
annotation ledgers, source hashes and limitations are in the dated reviews below.

The next dataset is SIX individual trajectories: two complete A/B training-candidate
pairs and one complete A/B reserved evaluation pair. First register a fresh
left-side start with both targets visible and validate just its pair. Later
commands stay gated until the first pair's source-linked crop/annotation review
passes. Numeric new poses require user getpos/visibility/collision evidence.

Use the [paired collection procedure](../goal_conditioning/PAIRED_VISUAL_GOAL_COLLECTION_2026_11_15.md)
for exact registration, recording and validation commands. No larger batch,
training, live model run, membership approval or promotion is automatic.

## Maintained references

| Topic | Maintained document |
|---|---|
| First new pair and full collection matrix | [Paired visual-goal collection](../goal_conditioning/PAIRED_VISUAL_GOAL_COLLECTION_2026_11_15.md) |
| Reset configuration, tolerances and default behavior | [Registered starts](../../guides/REGISTERED_STARTS.md) |
| Model/data/checkpoint interfaces and prepared experiment tools | [Visual-goal implementation](../../architecture/VISUAL_GOAL_IMPLEMENTATION_2026_11_15.md) |
| Goal-choice map and working Hammer calls | [Chamber specification](../goal_conditioning/GOAL_CHOICE_CHAMBER_SPEC.md) |
| Proactive quantities, effort and dependencies | [Data requirements](../previous_roadmaps/DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md) |
| General build/install workflow | [Chamber authoring](../../guides/CHAMBER_AUTHORING.md) |
| Broader delivery scope | [March plan](../previous_roadmaps/MARCH_2027_PLAN.md), [research roadmap](../previous_roadmaps/SHIONN_Goal_Directed_Navigation_Roadmap_v2.md) |

## Evidence and limitations

- [Initial navigation audit](../goal_conditioning/GOAL_DIRECTED_NAVIGATION_AUDIT_2026_11_13.md).
- [Doorway pair review](../../GOAL_CHOICE_PAIR_REVIEW_2026_11_15.md).
- [Interior pair review](../goal_conditioning/GOAL_CHOICE_INTERIOR_01_REVIEW_2026_11_15.md).
- [Archived early designs/protocols](README.md).

There is no trained visual-goal candidate or demonstrated goal-directed gameplay
improvement yet. One held-out start/two trajectories is only a within-room pilot;
frames are not independent trials. FOV is unmeasured, live reset/capture checks
remain necessary for each new start, and strict frame-gap timing behavior remains
an open issue. Privileged pose/events are setup/evaluation data, never policy
inputs. PPO, a world model and hierarchical planning remain future milestones.

For the current prepared control test, use the terminal-margin command. Both
release-order probes are complete. Training and decoder promotion remain deferred.
