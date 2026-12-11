# SHIONN repository instructions

Start with [the documentation index](docs/README.md), [current state](docs/CURRENT_STATE.md),
[March delivery](docs/MARCH_2027_DELIVERY.md), and [next actions](docs/NEXT_ACTIONS.md),
in that order. Then inspect the relevant code and operational guides.

Use the archive for specific evidence, reproduction, decisions, or constraints.
Use the current next-actions queue and delivery plan for prospective work.
Follow [the documentation policy](docs/DOCUMENTATION_POLICY.md) when updating
project knowledge. Update maintained pages before creating new ones and keep one
immediate work queue.

The objective is reusable visual puzzle solving across varied simple
cube-button environments. The March minimum is meaningful learned cube pickup
and placement on a visible pressure button; fixed-chamber teacher success is
not that criterion. Preserve the reference hybrid teacher as a separate expert,
demonstration source, corrective supervisor, comparison, and fallback. Teacher
reliability is not a prerequisite for learned work. Deployed policy decisions
may use screenshots, screenshot-derived features, prior actions, and internal
memory only. Engine state is allowed for setup, supervision, diagnostics,
rewards, and independent evaluation, never as a policy input.

## Development priorities

Advance three coordinated workstreams: learned autonomous agent (primary),
perception and environmental awareness, and reference hybrid teacher. Direct
most effort toward data, learning, and evaluation. Use these approximate shares
as guidance, not quotas:

- 30% data collection, annotation, and preparation
- 30% model training and learned behavior
- 20% perception and environmental awareness
- 10% gameplay evaluation
- 5% reference teacher development
- 5% repository maintenance and infrastructure

Initial stabilization is separately time-boxed. A failed experiment should
change the next decision; do not repeat near-identical probes or optimize one
fixed chamber indefinitely. Prefer 30–90 minute investigation budgets. Extend
up to four hours only for a substantial experiment with a justified next step.
Continue independent work when one stream waits on data, approval, or a live
session.

Use the repeatable cycle: define a capability and hypothesis; inspect evidence
and data; collect or prepare missing examples; validate and version the data;
make the smallest justified implementation or training change; score offline;
run a bounded live evaluation when useful and authorized; analyze; accept,
reject, or revise. Report data coverage and demonstrated behavior, not test
counts alone. Establish fresh evaluation data before claiming gains. Do not
repeat phase-head, class-weight, or interaction-readout variations on the same
single validation episode without a new question.

## Script-first operation and authorization

Use existing Python entry points for repetitive gameplay, calibration, scoring,
data collection, and comparisons. Follow the latest explicit user gameplay
authorization within its scope. A later explicit authorization may supersede an
earlier per-session hold; do not request approval again for routine attempts
already covered. This policy does not grant unrestricted desktop or gameplay
access. Stop before entering a chamber or running a procedure outside the
current scope.

After every automated gameplay attempt or batch, stop policy actions, release
inputs, detach attempt-owned virtual devices, stop and join attempt-owned
threads, and terminate remaining attempt-specific child processes. Finalize
recordings and logs before returning Portal 2 to the main menu. Do not terminate
the Portal 2 process. Verify and record menu return separately on success,
failure, timeout, exception, and interruption. Keep cleanup independent of
netconsole availability where possible. Analyze batches with structured
summaries and targeted excerpts; inspect raw frames/logs only when a result
requires it.

## Data and evaluation

Separate complete puzzle demonstrations from targeted skill demonstrations.
Preserve enough temporal context for recurrent learning. Track train, validation,
independent evaluation, and excluded data separately; split by whole session
and configuration where possible. Do not treat sampled frames as continuous
labels or user approval for one data purpose as approval for another. Request
specific membership approval before fitting when required. Never use reserved
`eval01` or sealed data for fitting or annotation-driven tuning.

Distinguish exploratory live diagnostics, controlled capability evaluations,
and formal acceptance evaluations. An imperfect learned policy may be run in a
bounded diagnostic once authorized; offline perfection is not a prerequisite.
The neural policy must make meaningful action decisions. Safety supervision may
limit time and release inputs but must not silently substitute teacher actions.
The provisional 4/5 gate applies to formal capability milestones, not to an
initial exploratory diagnostic.

The recorder's `--episodes N` means N goal-reached episodes per map; failed
attempts are retained and retried on that map. `--max-attempts` is a total
finalized-attempt cap. `--skill-focus` records intended focus only; it is not a
frame-level annotation or automatic training label. Time-limit captures require
review and explicit membership approval before fitting.
When one physical recording sitting spans multiple per-map recorder processes,
pass the same `--collection-session-id` to every process so split logic keeps
the clips in one session group; use a new ID for a later sitting.

## Repository stabilization and GitHub

Preserve existing checkouts and user changes. Time-box stabilization; inventory
tracked modifications, deletions, untracked files, generated artifacts, and
ownership before staging. Do not reset, delete, indiscriminately commit, merge,
or push ambiguous work. Keep generated recordings, caches, and checkpoints
outside Git unless explicitly required. Prefer a clean topic branch/worktree and
small coherent commits with focused checks. The personal and school
organization `Project-SHIONN` repositories configured as this checkout's
`origin` push destinations must remain synchronized when publication is
authorized. Publish the same reviewed commits to both destinations, preserving
identical branch names and commit histories; then verify both remote branch
heads equal the intended local commit. If either push fails, report the
divergence and resolve it safely before declaring synchronization complete.
Never force-push or overwrite divergent remote changes without explicit
authorization. Apply the same privacy, artifact-exclusion, and publication
rules to both repositories. Do not publish private recordings, cached frames,
model weights, credentials, or other excluded artifacts to either destination.
The separate `SHIONN-Training` repository is not one of these synchronized
development repositories. Update the existing GitHub project board rather than
creating a competing board; avoid duplicate cards.

## Model routing

Follow `.codex/config.toml` and agent profiles. For runtime tasks, select the
lowest-cost suitable model once per task:

| Work | CLI model and reasoning |
|---|---|
| Routine calibration, testing, data preparation, documentation, straightforward implementation | `codex -m gpt-6-luna -c model_reasoning_effort=high` |
| Gameplay analysis requiring screenshots or video frames | `codex -m gpt-6.1-terra -c model_reasoning_effort=medium` |
| Complex implementation and technical debugging | `codex -m gpt-6.2-sol -c model_reasoning_effort=low` |
| Difficult architecture or ML after cheaper options are exhausted | `codex -m gpt-6.2-astra -c model_reasoning_effort=high` |

Use specialists only for independent bounded work where they add concrete
value: `shionn_routine` for evidence/data tasks, `shionn_vision` for frame
judgment, `shionn_architecture` for difficult architecture/ML questions. Keep
desktop control and code changes with one owner; provide relevant paths,
verified evidence, and a specific deliverable.

## Global Codex harness integration

- Use installed global skills when their triggers apply: `implement-feature`,
  `diagnose-failure`, `recover-stagnation`, `verify-delivery`,
  `session-handoff`, `project-report`, `repository-audit`, and
  `usage-efficiency`. Project-specific authorization and research rules above
  remain controlling.
- For complex code navigation, query the current Graphify graph narrowly
  (depth 1, about 1,000 tokens), check its indexed commit against local HEAD,
  and verify stale or partial results against source. Do not build or load a
  whole graph for a bounded lookup.
- Route routine inspection and documentation to Luna. Use named researcher,
  code-mapper, implementer, or verifier roles only for bounded independent
  work with a concrete deliverable; use architecture/reviewer specialists for
  consequential questions. Avoid delegation when coordination costs exceed
  the expected value. Astra requires explicit authorization unless an
  applicable user-approved project policy says otherwise.
- Global SessionStart, PostCompact, Stop, SessionEnd, and SubagentStart hooks
  provide harness lifecycle context. They do not authorize gameplay, data
  membership changes, training, promotion, publishing, or external actions.
  Keep Portal 2 attempt cleanup governed by the explicit lifecycle procedure
  above, including after exceptions and interruption.
- Keep routine work subscription-conscious: use local evidence and short
  targeted queries first, avoid repeated broad reads and duplicate analysis,
  and reserve long context or specialist calls for decisions that need them.
