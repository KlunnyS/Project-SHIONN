# Research-context migration report — 2026-12-11

**Objective:** transfer the verified SHIONN research state into compact
orchestrator records and minimally integrate the installed global Codex
harness. **Status:** complete; no research execution, data membership change,
checkpoint promotion, Git staging, commit, push, or GitHub mutation occurred.
The new records remain local and uncommitted for review.

## Baseline and evidence

Expected branch and HEAD match. The local worktree contains 30 existing status
entries (8 modified tracked files and 22 untracked paths), not the reported 27.
They include v9 state/queue/data-plan updates, the v9 split and phase approval,
annotation drafts/proposals, session06 proposal, live/training reviews,
chamber sources, technical architecture material, and `.codex` routing edits.
All remain untouched. See `git status --short` at handoff; origin has two push
URLs, so any future push must name its destination explicitly.

Membership and approved hashes, checkpoint identities, coarse/fine results,
live outcomes, session06 gate, and March readiness are summarized in
[STATE.md](STATE.md) and linked to authoritative docs. The external portable
v9 bundle agrees on 54 train / 5 validation, split hash, and approved v2
annotation/approval hashes. It contains weights and frame caches and remains
outside Git. It does not establish a deployed checkpoint.

The decisive current failure is lack of a visually verified detached release
followed by stable button activation. Two fine-v9 live attempts showed learned
pickup/reacquisition but no confirmed stable placement. Reused validation is
mixed, and fine phase release classification was 0/12. March readiness is
**not ready** until meaningful learned manipulation, stable placement, and
more than one arrangement/start are demonstrated with isolated evidence.

## Migration changes

- Added `.project/STATE.md`, `ACTIVE_TASK.md`, `HANDOFF.md`, and
  `LATEST_REPORT.md`; the immediate action queue remains `docs/NEXT_ACTIONS.md`.
- Added a short global harness integration section to `AGENTS.md` covering
  applicable global skills, targeted Graphify, specialist routing, lifecycle
  hooks as context only, and subscription-conscious bounded work.
- Updated the March checkpoint summary, research queue date, and frozen-split
  guide's current roster marker where they lagged current v9/session06 evidence.

## Verification

Read-only checks: branch/HEAD/remotes/status inventory; current docs and
experiment review/proposal inspection; v9 split and approved annotation/phase
approval SHA-256 checks; portable archive manifest and checkpoint metadata
inspection. Targeted Graphify lookup returned code context indexed at
`0f411d46`, behind local HEAD, so graph findings were not used as current-state
proof. No tests were run; only documentation/provenance checks were in scope.

## Safe publication proposal

Review before any staging. Candidate coherent groups: (1) maintained research
docs and linked sanitized JSON/Markdown evidence; (2) approved immutable v9
split plus exact approved annotation/phase-approval pair; (3) chamber generator
source and authored chamber definitions, after explicit source review; (4)
`.project` records and `AGENTS.md`. Keep the session06 pending proposal separate
from approved manifests. Inspect `.codex` routing diffs before deciding whether
they belong in a harness/config group. Do not commit generated captures, videos,
frame caches, model weights, portable bundle, private paths/artifacts, or
unreviewed generated VMF/SVG outputs. Never bulk-stage this worktree.

## Next action and ownership

Follow priority 1 in `docs/NEXT_ACTIONS.md`: owner decides session06
train-membership proposal. Project owner owns recording, approvals, and
training/gameplay authorization; agent can independently review provenance,
prepare scoring and reproducible commands, and analyze approved results.
See [ACTIVE_TASK.md](ACTIVE_TASK.md) for estimates, dependencies, and planning
targets. Training hold remains active; no training or gameplay was started.
