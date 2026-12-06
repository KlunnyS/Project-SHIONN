# Frozen data split (v1)

The episode-level source of truth is [`data/splits/frozen_v1.json`](../../data/splits/frozen_v1.json), frozen on 2026-10-06. It lists every currently cached episode's ID, chamber, role, recording date, and cache group. Large frames and recordings remain outside Git; the manifest is committed.

| Role | Chambers | Current recordings | Use |
| --- | --- | ---: | --- |
| Training | `dataset_test1`–`dataset_test10` | 1,100 base + 1 recovery | Fit weights; recovery cache is optional |
| Validation | `dataset_test11`, `dataset_test12` | 200 base | Select checkpoints and compare candidates |
| Held-out live evaluation | `evaluation1`, `evaluation2` | 0 cached | Test generalization; never add to training |

This is a whole-chamber split, not a random frame split. The two evaluation chambers have been used in prior live tests, but their recordings were not part of training. Report that history when presenting results; they remain useful held-out evaluations. A completely new chamber is optional for a stricter never-consulted benchmark.

Training reads this manifest by default. It stops if the base cache gains or loses an episode, if a map label changes, or if a requested extra cache contains unregistered or non-training data. Explicit `--holdout-map` values must match the frozen validation chambers. The checkpoint stores the split ID and SHA-256 of the manifest. `--unfrozen-split` is an explicit escape hatch for experiments, not for reported frozen-split results.

To train using the frozen split, omit the old holdout arguments (they are applied automatically):

```bash
.venv/bin/python -m models.imitation.train_bc \
  --checkpoint-dir models/imitation/checkpoints/runs/NEW_RUN
```

The v1 manifest registers one recovery episode. As of 2026-10-18, the separate
recovery cache contains that episode plus 30 additional corrections from the
2026-10-18 session. These 30 are not registered in v1; passing the expanded
cache with `--train-extra-cache-dir` and the default frozen manifest will fail
validation. Before training with the new corrections, generate and review a
new split revision. The 2026-10-13 pilot remains outside the cache and should
be considered separately. Do not edit the frozen v1 manifest in place.
Evaluation recordings, if ever captured, belong in a separate evaluation
location and must never be added as a training cache.

## Recovery-inclusive revision (v2)

After the 30 corrections from 2026-10-18 were reviewed and cached, a new
manifest was generated at [`data/splits/frozen_v2.json`](../../data/splits/frozen_v2.json)
with split ID `frozen-2026-10-18-v2`. It contains 1,131 training episodes
(1,100 unchanged base episodes plus 31 recovery episodes), the same 200
validation episodes, and no cached evaluation episodes. The original
`frozen_v1.json` remains unchanged. The 2026-10-13 pilot is not in the recovery
cache or v2. Use `--split-manifest data/splits/frozen_v2.json` when a planned
candidate is ready to train; the manifest alone does not mean training has
started.

When new training corrections are recorded, keep them on training chambers only. To create a new split revision, generate a **new** manifest filename and split ID, review the diff and per-role counts, then point `--split-manifest` at it. Do not silently rewrite v1:

```bash
.venv/bin/python -m scripts.preparation.generate_frozen_split \
  --split-id frozen-YYYY-MM-DD-v2 \
  --output data/splits/frozen_v2.json
```

The generator includes the base, recovery, and proactive-turn caches. Keep
`evaluation1`, `evaluation2`, `dataset_test11`, and `dataset_test12` out of all
training correction caches while their roles stay frozen.

## Pending-review recordings

`preprocess` preserves source, session, configuration, and approval fields in
the cache metadata and records SHA-256 hashes for the source metadata, video,
and actions CSV. Split generation and `train_bc` reject cache entries marked
`training_approved=false`, including when `--unfrozen-split` is supplied. To
approve a pending episode after review, add a `review_approval` object to its
cached JSON with `training_approved: true`, a non-empty `reviewer`,
`reviewed_at`, and `evidence`, plus matching `source_metadata_sha256`,
`source_video_sha256`, and `source_actions_sha256` values copied from that same
cache metadata. The cache must say `cache_source_hash_status: "verified"`.
Explicit `training_approved: true` in source metadata is accepted only after
preprocessing has verified the cache hashes as well.
The shared frozen-split cache verifier also rejects explicitly pending entries,
including when a custom experiment trainer uses the frozen manifest directly.
This leaves the original recording metadata untouched. A metadata change
invalidates approval. Once video/actions hashes have been verified, a media
change causes a rebuild and requires review again; the existing cache is marked
pending before arrays are replaced, so an interrupted refresh remains blocked.
Recordings cached from any `model_attempts/` directory are marked
`training_approved: false` and `dataset_role: development_only` by default,
even if an older source metadata file lacks those fields. The review decision
is written only to the cache metadata. An explicitly approved source remains
eligible after verified preprocessing.
The current cache inventory contains 1,300 base, 31 recovery, and 20
proactive-turn episodes; all currently lack creation-time source-media hashes
and explicit approval fields. Legacy caches without creation-time media hashes
are marked `legacy_unverified` when first encountered; their old arrays are not
rebuilt or claimed to match the new hashes. This preserves their current frozen
membership behavior. Use `--overwrite` to decode and verify them before
requesting a hash-bound review. Rebuilding a pending cache removes its
cache-level approval, so it must be reviewed again. The default frozen manifest
continues to control normal episode membership for legacy entries.
The default frozen manifest also rejects any cache whose episode IDs differ
from the reviewed manifest. Keep the four `human_layout_validation_v1`
episodes in `model_attempts/`; they are not in the training cache or a split
manifest.

The current manifest has now been generated as `frozen_v3.json`; the paragraph
below describes the verified result, not a future procedure.

## Proactive-turn revision (v3)

The approved 2026-10-18 pilot contains 20 goal-reached clips: 10 left and 10
right turns across `dataset_test1`–`dataset_test5`. They are pre-wall
demonstrations and remain separate from the recovery recordings. Cache them
separately, then generate a new revision so their role is explicit:

```bash
.venv/bin/python -m models.imitation.preprocess \
  --recordings-dir episodes/corrections/proactive_turns/goal_reached \
  --cache-dir data/datasets/proactive_turn_cached_frames
.venv/bin/python -m scripts.preparation.generate_frozen_split \
  --split-id frozen-2026-10-18-v3 \
  --output data/splits/frozen_v3.json
```

The generator registers them as `proactive_turn`, with the same training-only
role as the recovery cache. Expected totals are 1,151 train (1,100 base, 31
recovery, 20 proactive-turn), 200 validation, and 0 evaluation episodes. The
v3 manifest is the candidate for subsequent training; v1 and v2 remain
unchanged. Training can pass both correction caches with repeated
`--train-extra-cache-dir` options.

## Same-chamber puzzle split

Cube-button behavior cloning uses separate versioned split manifests; the unrelated frozen v1–v3 manifests above cover `dataset_test1`–`dataset_test12`. Puzzle split revisions are `data/splits/puzzle-bc-dev-2026-11-v1.json`, `...-v2.json`, and `data/splits/puzzle-bc-dev-2026-12-v3.json` through `...-v8.json`. Current v8 has 47 train episodes, five validation episodes, and zero evaluation episodes. It preserves all v7 entries and adds the four exact-hash approved Assignment B clips as ordinary behavior-cloning data in `human_skill_batch_session01_ordinary_manipulation_addendum`. They remain excluded from recovery labels and annotation-tuning use. The external cache is `/mnt/extra/Project-SHIONN/puzzle_bc_dev_20261206_cycle/v8/human_skill_batch_session01_ordinary_manipulation_addendum`. Split versions v1–v7 remain immutable.

`training_approved=false` means an episode must not enter the training partition.
It does not by itself prohibit a separately authorized held-out validation
role. `FrozenSplit.verify_cache()` checks that flag against each episode's
frozen role, and `train_bc.py` rejects false-approved members after it builds
the training partition. Keep validation role explicit in the frozen split and
never remove or flip the source training-approval flag to make the loader accept
the data. Extra cache groups remain training-only and cannot contain validation
episodes.

For puzzle caches, use a separate version 2 manifest with its own
`split_id`. The `episodes` entries contain `id`, `map`, `role`,
`cache_group`, `recorded_at` and `session_id`. Use `base` for the main
cache group. Leave the puzzle map out of `map_roles` to assign roles by
episode. Entries for each session must have the same role. Keep the final
assessment recordings in a separate cache and retain the older manifests as
version 1. Pass the puzzle manifest with `--split-manifest`.

The split loader trusts the reviewed session IDs in this manifest. Assign
them from the collection ledger and keep correlated recordings together.

The current dataset statistics and v5 assignment are recorded in [`../reviews/puzzle_bc_dataset_statistics_20261201.json`](../reviews/puzzle_bc_dataset_statistics_20261201.json), [`../reviews/puzzle_bc_assignment_b_membership_20261202.json`](../reviews/puzzle_bc_assignment_b_membership_20261202.json), and the human collection plan. Do not interpret contiguous `use` action spans as verified pickup/place events. The next controlled fit is gated on review and train-only approval of both the fresh stable-placement and recovery batches. Fine-grained phase-supervision use also needs an explicit annotation-supervision scope; ordinary behavior-cloning approval alone does not grant that use. Preserve all validation and sealed roles.
