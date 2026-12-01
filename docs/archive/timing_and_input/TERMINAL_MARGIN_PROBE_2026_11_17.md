# Terminal movement-margin diagnostic — 2026-11-17

## Why this test

The source stops at the human goal event while W is still held in row319.
Replay completes that row then releases all controls. A binned trajectory may
arrive slightly short of the human trigger contact at that time. This is a
supported hypothesis about completion margin, not proof that the source's
last label is wrong. The recorder does not physically release the human key;
it stops recording subsequent behavior. Exact human release and trigger-touch
timestamps are unavailable.

The completed reversed release block is clear goal / baseline exhausted /
baseline goal / clear exhausted: 1/2 per condition, with valid logged checks.
[Detailed artifacts](../../experiments/reversed_release_review_20261117) preserve all
four videos' hashes, startup measurements and six pose comparisons. This further
weakens a dependable input-release cure. More release-order repetitions are not
the next priority.

## Prepared intervention

Use four guarded binned replays in fixed order:

| Attempt | Extra terminal movement |
|---|---|
| 1 | none, normal replay |
| 2 | up to3ticks =125ms |
| 3 | up to3ticks =125ms |
| 4 | none, normal replay |

All arms use the same source, decoder, explicit input release,24Hz schedule,
preflight, verified start, capture,3s settle and shared virtual mouse. Original
320 actions are unchanged. The extension copies only final W/A/S/D state,
with **zero mouse movement, jump, use or firing**. This source is eligible only
because its last keyboard state is forward alone. After the extension, the
same12 zero-action release-tail ticks remain. The source, raw recordings,
normal replay default and historical scores are unchanged. Goal detection can
stop any run before all planned extra ticks are delivered; logs record actual
phase/tick delivery.

Extra actions have phase `terminal_hold`, no source-frame/raw-action identity,
and explicit synthetic metadata. They are not human expert actions or training
data. Ordinary replay analysis rejects synthetic extensions unless explicitly
using this diagnostic's validator. Source-frame provenance remains0..319.
A positive result cannot be reported as unchanged expert replay success.

## Decision criteria declared before execution

- Added-hold2/2 and normal0/2 supports a terminal-margin sensitivity effect.
  It does not distinguish an intended recording boundary from quantization,
  physics/timing or trigger geometry; it does not prove recording corruption.
- Added-hold2/2 and normal1/2 is suggestive but inconclusive at this sample size.
- All4 succeed: no failure reproduced. All4 fail:125ms movement is insufficient.
  Other mixed results are inconclusive. Do not automatically sweep durations.
- Compare goal timing with extension phase and release tail, first320-action
  trajectory consistency, final pose and capture/control validity. A completion
  before any synthetic tick is not evidence that added movement helped.
- Any failed source/reset/focus/input/capture/scheduling gate invalidates the
  block. Do not pool partial blocks or silently rerun failed conditions.

This checks whether a small additional movement changes completion reliability.
It is not a decoder fix, neural-policy evaluation, training approval or reason
to regrade old failures. If supported, next develop a properly reviewed
terminal-aware evaluation/recording contract and assess closed-loop control.
Avoid making the deployed agent walk a fixed extra distance at every goal.

## User execution

Have Portal2 already running with the known console8020 and DP-1 environment.
Run from the repository root, then keep physical controls untouched:

```bash
.venv/bin/python -m scripts.experiments.run_terminal_hold_probe \
  --plan docs/experiments/reversed_release_review_20261117/terminal_margin_plan.json \
  --execute
```

Allow5–10minutes including map reload/preflight/settle; maximum scheduled action
budget is59.34s across four attempts. Each attempt now prints a clear outcome,
including `goal_reached`, `expert_replay_exhausted`, or an invalid/interrupted
reason. Send the printed directory when complete. This command has not been
executed by the assistant. Omit `--execute` to revalidate offline.

## Implementation and verification

`ExpertReplay` defaults to zero added ticks. The opt-in
`--replay-terminal-hold-ticks 3` requires guarded expert replay; only0or3 is
accepted. No changes apply to normal policy inference. Source rows, bin tables,
label offset, checkpoints and dataset membership remain unchanged.

`scripts/experiments/run_terminal_hold_probe.py` is plan-only by default. Execution requires an
explicit saved plan with source, reference, code, environment and event-script
fingerprints; output sessions are exclusive and do not overwrite sources or
checkpoints. It retains valid noncompletion and aborts invalid attempts.

Tests cover unchanged source actions/default release, bounded movement-only
extension, zero release tail, source immutability, exhaustion, invalid hold
values, normal-scorer rejection, fixed conditions and safeguards, saved-plan
requirement, and rejection of false synthetic source identity or invalid timing.

Final verification:588 regression tests passed in27.905s; seven focused margin
checks and an independent19-test replay check passed. Extra phases are validated
for monotonic submission timing, derived and logged drift, focus/capture, source
identity and exact movement-only action values. Targeted F/I lint and whitespace
checks passed. The final frozen plan was regenerated after code fixes and
revalidated offline: four attempts,0/3/3/0 extra ticks,59.333s maximum scheduled
action budget. Live behavior and the recording-boundary hypothesis remain untested.

## Completed user block

Session `terminal_margin_20261117_183433_098587` completed with valid source,
plan/log fingerprints and extra-action/control/capture checks in all four runs.
Normal outcomes were goal then exhausted (1/2); added125ms outcomes were goal
and goal (2/2). Both extended attempts delivered all3 synthetic ticks before
the goal event, then2 zero-tail ticks; normal success emitted goal after7tail
ticks, and normal failure exhausted12. The interrupted physical-interference
session `terminal_margin_20261117_182921_959121` is excluded.

Under the predeclared criteria this is suggestive but inconclusive. It is
consistent with terminal movement-margin sensitivity; it does not prove a
recorder defect, improvement to unchanged replay, or neural-policy capability.
No source or historical score is changed. No duration sweep or training follows
automatically. [Validated result](../../reviews/terminal_margin_probe_20261117.json).
