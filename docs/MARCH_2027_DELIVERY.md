# March 2027 research submission

March is a deadline for demonstrating learned cube manipulation in a simple
Portal 2 environment. The project is not defined by repeatedly solving only
`shionn_cube_button_v1`; that chamber's 4/5 completion result is an early
teacher calibration milestone.

## Required minimum demonstration

The learned system should visually locate and approach a grounded cube, pick
it up, carry it toward a pressure button, place it, and independently verify
placement. At least one learned component must make meaningful action
decisions during manipulation; a detector feeding a wholly scripted sequence
does not establish learned control. The demonstration must include more than
one precisely fixed spawn or memorized trajectory. Report each learned and
scripted component and its contribution. The policy may use screenshots,
action history, and internal memory only. Engine events and map configuration
remain outside policy observations.

## Submission levels and proposed evaluation

These are development proposals for review, not additional school acceptance
requirements. Keep development configurations separate from held-out
configurations and report invalid captures separately from valid failures.

| Level | Evidence to report | Suggested measurable protocol |
|---|---|---|
| Minimum learned manipulation | Independently verified pickup, carry, stable placement and button activation; identify learned decisions and scripted support | At least two object arrangements or starting conditions; five valid trials per condition; report each outcome, failure stage and videos/logs. Reserve one complete configuration group from fitting. |
| Hybrid fallback | Reusable teacher behavior across layouts and object configurations | At least three distinct cube/button arrangements and two starts per arrangement; score pickup, placement, activation and completion per condition. Repeated trials on one layout alone do not establish reuse. |
| Preferred learned hybrid | Awareness, memory, objective choice, manipulation, exit behavior and recovery | Add unseen arrangements and occlusion/target-loss cases; report discovery time, reacquisition, manipulation success and full completion separately. |
| Stretch | Unseen geometry, persistent learned memory, learned recovery, RL improvement, or more complex mechanics | Add only after a competent baseline; report separately from the minimum demonstration. |

The suggested counts are proposals to review and may be adjusted before
assessment. Do not silently promote them to an external school requirement.
The old 4/5 target remains useful for calibrating the existing teacher on its
known chamber, not as the March learned-submission criterion.

## Development checkpoints

### Active development allocation (approved 2026-11-30)

Direct effort toward measurable learning and gameplay outcomes across three
coordinated streams: learned agent, perception/environmental awareness, and
the independent reference hybrid teacher. Approximate guidance is 30% data
collection/annotation/preparation, 30% learned training and behavior, 20%
perception/awareness, 10% gameplay evaluation, 5% teacher work, and 5%
maintenance/infrastructure. Repository stabilization is a separate, short,
bounded activity. These are priorities rather than quotas. Teacher reliability
is not a prerequisite for learned experiments.

- **Now (Dec. 11):** v9 coarse training and the matched fine auxiliary arm are
  complete/paused respectively; the fine arm remains under the explicit
  training hold. Two bounded fine-v9 diagnostics demonstrated pickup or
  reacquisition, but neither verified detached release, stable placement, or
  button activation. Session06 contains two reviewed recovery clips and one
  ordinary manipulation clip; its exact-hash train-only proposal is pending
  owner approval, and recovery dwell was under five seconds. The immediate
  learning gap is release and sustained placement. Resolve the approval,
  collect clear stable-release examples, then prepare a matched training cycle
  and fresh multi-arrangement evaluation. Preserve v8, coarse v9, fine v9, and
  the frozen teacher as research baselines; do not infer generalization from
  reused validation or the two same-map diagnostics.
- **December:** measure reusable object discovery, approach, pickup, carry and
  placement across varied starts and object positions. Collect complete and
  targeted skill demonstrations with full provenance.
- **January:** train and evaluate a meaningful learned manipulation policy on
  held-out configurations. Choose the submission level from measured results.
- **February:** freeze the selected protocol, configuration groups, policy,
  teacher fallback and scoring tools; rehearse the complete evaluation.
- **March:** run the agreed, untouched assessment and publish the component
  breakdown and all valid outcomes.

Dates are planning checkpoints. Changing them does not rewrite historical
results. Use [current state](CURRENT_STATE.md), [next actions](NEXT_ACTIONS.md),
and the [data plan](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md) for the active
queue and evidence.

The current provisional campaign targets 30 training episodes per development
chamber initially: 10 complete solutions and five each for approach/pickup,
carry/placement, recovery, and exploration/reacquisition. Train progressively
at approximately 5, 10, 20, and 30 episodes per chamber; consider expanding to
60 only when learning curves identify a data need. These counts do not gate
training. Keep independent validation and sealed evaluation data separate.
The [data plan](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md) provides the active
assignments, command forms, effort estimates, and acceptance criteria.

## Preserved teacher

The frozen full-route hybrid remains an independently executable teacher and
fallback candidate. Keep its code, configuration fingerprint, logs, and
rollback path intact while developing replacements. Current evidence and
limitations are summarized in [current state](CURRENT_STATE.md) and the
[cube-button operating guide](guides/CUBE_BUTTON_PUZZLE.md).
