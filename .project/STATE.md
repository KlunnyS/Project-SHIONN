# SHIONN orchestration state

As of 2026-12-11. Checkout: `codex/shionn-followup-cleanup-20261201` at
`5fa86761ca1114f4d65a857d9267366cafc9f455`; worktree has 30 pre-existing
modified/untracked entries plus this migration. No reset, stash, staging, or
discard was performed.

## Verified baseline

- Active behavior-cloning membership is immutable v9: 54 train, five reused
  development-validation episodes; no independent/sealed membership changes.
  Split SHA-256:
  `41177d653f24973be3c404d1cad9f3c6891b82fd22af6f6259b1bb68373beede`.
  Session04/05 phase annotation v2 is exact-hash approved for auxiliary
  training on six train-only episodes (annotation SHA-256
  `6adea467a5843a41b98a30393e87dd7868556a662ec098ebcc72e09a2d0bd112`; approval
  SHA-256 `5f8950096d9c80ee719103f45799fa7966eb1b14775507d721775dba51b4ec96`).
  Original overlapping v1 annotations are not production-loader-valid.
- Session06 (two recovery, one ordinary manipulation clip) is structurally
  reviewed. Its exact-hash train-only v10 proposal is pending owner approval;
  none is in active membership. The two recovery clips show only 1.9/2.5 s
  activation; exact release frames remain uncertain.
- Candidate identities: v8 best SHA-256
  `ac07b9f0677b8e9f4ef7241e23d4e04db493376d480a2b7dddfe24634468b02f`; v9
  coarse best `99d823a4777663b73260fdea330c43a785d9941b3c7826885ed43ec04ffbb737`;
  v9 fine epoch-8 best `49faff3abdd96cfe8407a147988b9e53c6120c677fe3913b48a5932ed9897128`
  and epoch-19 last `7c5d31570e1ed25fedc5a630401ca42287cf81a91ec070add46f2a889edf8f1b`.
  All are research candidates. No deployed/promoted checkpoint identity is
  established by current records.
- V9 coarse completed 20 epochs; best epoch 2, action validation loss 2.7476.
  Fine arm was owner-paused after 19/20 epochs; best epoch 8, action-only
  validation loss 2.7367. On reused validation, action exact accuracy was
  83.41% fine vs 82.33% coarse; `use` recall stayed 10/21, precision declined
  0.556 to 0.435, AP rose 0.471 to 0.555, and Brier worsened 0.01153 to
  0.01233. Fine phase head got 0/12 deliberate-release frames right. In-sample
  train event gains are not generalization.
- Two bounded fine-v9 live runs showed pickup/reacquisition and some learned
  interaction selection; neither showed verified release, stable placement,
  or button activation. Same-frame replay does not validate semantics or
  generalization. Main-menu/input/device cleanup was verified. Core bottleneck:
  visually grounded release timing and detached, sustained placement.
- March minimum remains unmet: learned pickup/carry/release/stable placement
  with independent visual verification across more than one fixed
  spawn/trajectory. Do not frame chamber-teacher results as learned success.

## Portable provenance

`SHIONN_Training/SHIONN_Training_puzzle-bc-dev-2026-12-v9-alpha1.zip` is a
local 158 MB bundle (archive SHA-256
`234f09bbefa8b6cc4f3f6c56c662c7f5db3d3cd90f85d35a101ca9ab90458c0b`). Its
manifest identifies v9 alpha1, 54/5 membership, exact split hash above, and
source revision; the bundled annotation and approval hashes match the local
approved v2 files. It contains model weights and cached frames and is not a
Git publication candidate. Portable checkpoint file hashes differ from the
original run artifacts, so identify those weights through bundle manifests and
metadata, not by substituting them for the original checkpoint hashes.

## Evidence links

- [Authoritative research queue](../docs/NEXT_ACTIONS.md)
- [Current state and experiment outcomes](../docs/CURRENT_STATE.md)
- [March acceptance objective](../docs/MARCH_2027_DELIVERY.md)
- [V9 training record](../docs/reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md)
- [V9 live diagnostic record](../docs/reviews/puzzle_bc_v9_live_diagnostic_20261208.json)
- [Session06 membership proposal](../docs/proposals/puzzle_bc_human_release_recovery_session06_train_proposal_20261210.json)
- [Current v9 split](../data/splits/puzzle-bc-dev-2026-12-v9.json)
