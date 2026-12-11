# Continuation handoff

State is current through 2026-12-11; expected checkout confirmed at branch
`codex/shionn-followup-cleanup-20261201`, HEAD `5fa86761ca1114f4d65a857d9267366cafc9f455`.
The migration is documentation-only plus this harness note. Pre-existing work
was not staged, committed, pushed, reset, or stashed.

## Resume here

1. Read [STATE](STATE.md), then the authoritative [NEXT_ACTIONS](../docs/NEXT_ACTIONS.md).
2. Resolve owner approval for the session06 v10 proposal. Do not infer approval
   from the structurally reviewed clips.
3. Obtain clear stable-release examples with longer dwell; review exact hashes
   and propose train-only membership. Do not use session06 dwell as if it met
   the five-second target.
4. Prepare a matched data-extended behavior-cloning cycle, but wait for an
   explicit lift of the fine-arm training hold before fitting. Keep the 0.5
   decoder fixed and use reused five-episode validation only as development
   evidence.
5. Run bounded learned-only evaluations only with current authorization; verify
   visible detachment, sustained activation, cleanup, and menu return per run.

## Unresolved dependencies and limits

- v9 fine training remains explicitly paused; no restart authorized here.
- Session06 membership awaits owner approval. Its recovery clips have uncertain
  release frames and under-five-second dwell.
- No checkpoint is verified as deployed/promoted.
- No stable learned placement or independent generalization result exists.
- Current GitHub origin has two push destinations. Any future push must name an
  explicit URL. This migration made no GitHub write.
- The v9 portable bundle includes weights and frame caches; keep it and other
  recordings, model weights, caches, and private artifacts outside Git.

## Relevant environment records

- V9 bundle: `../SHIONN-Training/SHIONN_Training_puzzle-bc-dev-2026-12-v9-alpha1.zip`
- Run checkpoints/logs/media: `/mnt/extra/Project-SHIONN/puzzle_bc_dev_20261207_cycle/`
- Detailed local experiment references are linked in [STATE](STATE.md).
