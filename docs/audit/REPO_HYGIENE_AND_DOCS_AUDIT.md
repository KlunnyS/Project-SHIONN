# Repository Hygiene and Documentation Audit

## 1. Git working-tree state

At the time of this audit (`HEAD` = `df9bcef` on `main`):

- **Modified tracked files:** `65`
- **Deleted tracked files:** `81` (primarily root scripts and docs relocated
  into `scripts/` and `docs/{guides,architecture,archive}/`)
- **Untracked files:** `166` (new `scripts/`, `docs/`, `tests/`, `configs/`,
  and `data/splits/` files)

**Risk:** Carrying 300+ uncommitted changes across a major repository
reorganization makes it difficult to bisect regressions (such as the 14 broken
unit tests and the `gameplay_cleanup.py` execution-manifest mismatch) and
increases the chance of accidental loss.

**Recommendation:** Commit the reorganization and recent feature work in
logical, verified commits (after fixing the 14 unit test errors and refreshing
stale source pins).

## 2. Tracked binary artifacts and leftover directories

- **Tracked video file violating `.gitignore` intent:**
  `sequences/TEST_0_mimic_sequence/video.mp4` (**2.16 MB**) is tracked in Git
  despite `README.md:115` stating that gameplay videos and recordings are
  intentionally ignored.
- **Large tracked JSON files (> 500 KB):**
  - `docs/reviews/recovery_turn_fit_20261112.json` (1.44 MB)
  - `data/annotations/route_expansion_train_opening_predictions_20261109.json` (1.27 MB)
  - `data/annotations/opening_rehearsal_validated_plan_v1.json` (0.75 MB)
- **Leftover workspace artifacts:**
  - `episodes_legacy.codex_move_backup/` (48 files, gitignored via `episodes*`,
    sitting in repository root).
  - `scripts/legacy/` (empty directory).
  - `docs/local/` (gitignored, 1,000+ files including 4 full-source rollback
    trees; keep gitignored and ensure production scripts do not silently depend
    on it without clear error messages).

## 3. Configuration proliferation (`configs/`)

`configs/` currently holds four consecutive versions of registered approach
starts (`cube_approach_starts_v1.json` through `v4.json`), with all entries
marked `"eligibility": "development_pending"`:

- In `configs/cube_approach_starts_v4.json`, entries 1–3 (`cube_closed_door_v1`,
  `cube_closed_door_v2`, `cube_closed_door_v2_yaw0`) omit `map_bsp_sha256`,
  while entries 4–5 include it.
- `scripts/diagnostics/run_registered_start_teacher.py:18` still defaults to
  `configs/cube_approach_starts_v1.json` and `cube_closed_door_v2`.

**Recommendation:** Archive superseded unvalidated `v1`–`v3` candidate files
once a BSP-bound, repeatability-verified start manifest is established.

## 4. Documentation link and accuracy audit

Checked 97 markdown files (excluding `docs/local/` and `plugins/`):

### 4.1 Broken relative links (4 found)

| File | Line | Broken target | Cause |
|---|---:|---|---|
| `docs/architecture/PROGRAM_GUIDE.md` | 115 | `../../dataset_stats.py` | Script moved to `scripts/analysis/dataset_stats.py` |
| `docs/architecture/PROGRAM_GUIDE.md` | 197 | `../../benchmark_expert.py` | Script moved to `scripts/benchmarking/benchmark_expert.py` |
| `docs/archive/timing_and_input/ACTION_LABEL_ALIGNMENT_2026_11_16.md` | 123 | `/tmp/shionn-action-alignment-final-20261116/timeline.html` | Ephemeral `/tmp` artifact path |
| `docs/archive/timing_and_input/ACTION_LABEL_ALIGNMENT_2026_11_16.md` | 128 | `/tmp/shionn-alignment-W-transitions.jpg` | Ephemeral `/tmp` artifact path |

### 4.2 Documentation-vs-reality drift

1. **`docs/CURRENT_STATE.md:12`:** Claims teacher bundle readiness passes after
   refreshing the `wrapper.py` execution hash; in reality,
   `scripts.diagnostics.verify_teacher_bundle` currently fails (`ready: false`)
   because `gameplay_cleanup.py` does not match `EXECUTION_SHA256SUMS`.
2. **`docs/DOCUMENTATION_POLICY.md` compliance:** `docs/CURRENT_STATE.md` has
   grown to 304 lines with several multi-paragraph chronological logs appended
   at the bottom (Nov. 28–29 sections). Policy rule 3/10 advises keeping active
   status concise and linking to dated review JSONs/reports for granular run
   details.
3. **`dashboard/README.md` and `dashboard/backend/project.py`:** Accurately
   describe each other, but both lag behind the project's pivot from navigation
   (`dataset_test1`–`12`, `frozen_v3.json`) to the March 2027 cube-button
   manipulation objective.
