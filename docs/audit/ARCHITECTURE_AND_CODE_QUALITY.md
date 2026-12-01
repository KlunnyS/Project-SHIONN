# Architecture and Code Quality Audit

## 1. Codebase inventory

Excluding `.git`, `.venv`, `docs/local/` rollback snapshots, and `plugins/`:

| Directory | Active `.py` files | Python LOC | Role |
|---|---:|---:|---|
| `tests/` | 85 | 15,030 | Unit and integration tests (mocked hardware/game) |
| `scripts/` | 89 | 14,473 | Analysis (34), diagnostics (19), experiments (18), preparation (7), benchmarking (6), review (4) |
| `.` (root) | 23 | 9,866 | Runtime entry points, capture, netconsole wrapper, focus guard, cleanup |
| `models/imitation/` | 30 | 6,515 | Datasets, splits, neural architectures, BC training, inference, puzzle heuristics & visual memory |
| `tools/` | 20 | 3,500 | `shionn-recorder-standalone` installable package + tests |
| `dashboard/` | 9 | 909 | Local Plotly Dash control room |
| **Total active Python** | **256** | **50,293** | |

Note: Including gitignored `docs/local/*/rollback/` full-source copies and
`plugins/`, the workspace on disk holds 1,101 `.py` files (227,266 LOC).

## 2. Static analysis summary

AST and regex scan across all 256 active `.py` files:

- **Syntax errors:** `0`
- **Bare `except:` clauses:** `0`
- **`subprocess(..., shell=True)` calls:** `0`
- **Hardcoded `/home/...` or `/mnt/extra` paths in `.py`:** `0` (note: `/mnt/game-main/...` appears in `verify_teacher_bundle.py`; see [Runtime Audit](RUNTIME_SAFETY_AND_SECURITY.md))
- **`TODO`/`FIXME`/`HACK`/`XXX` markers:** `0`
- **Broad `except Exception: pass`:** `3` occurrences — `recorder.py:411` (`get_default_output()`), its copy at `tools/shionn-recorder-standalone/src/shionn_recorder/recorder.py:420`, and `scripts/diagnostics/capture_motion.py:20`. All three are low-risk fallbacks, though narrowing to `(subprocess.SubprocessError, OSError)` in `get_default_output()` would avoid masking unexpected bugs.

Overall, baseline Python hygiene (no `shell=True`, no bare `except:`, explicit
contracts and SHA-256 provenance checks) is noticeably above average for an
experimental ML repository.

## 3. Complexity and monolith hotspots

15 functions exceed 150 lines; the top bottlenecks concentrate orchestration,
CLI parsing, and stateful control logic into single procedures:

| Length | Location | Function | Architectural concern |
|---:|---|---|---|
| **1,239 lines** | `run_imitation.py:1247` | `main()` | Combines CLI validation, policy factory (11 neural + 5 heuristic/replay modes), focus guard, camera/input setup, preflight, tick loop, diagnostics, and 185 lines of cleanup. File totals 2,494 LOC. |
| **584 lines** | `models/imitation/train_bc.py:579` | `main()` | Mixes split validation, dataset construction, weighting, model/optimizer/scheduler setup, checkpoint resume validation, and epoch loop. File totals 1,166 LOC. |
| **376 lines** | `record_recovery.py:500` | `main()` | Dense live recovery orchestration + `parse_args()` (157 lines). |
| **209 lines** | `models/imitation/cube_carry.py:220` | `carry_step()` | Deeply nested procedural state machine with ~40 instance state fields in `reset()`, 10 class-level mode flags, and 35+ magic pixel/frame thresholds. |
| **185 lines** | `models/imitation/goals.py:79` | `validate_goal_annotation_manifest()` | Long monolithic schema validator. |
| **183 lines** | `record_dataset.py:506` | `record_episodes()` | Multi-map quota loop, pause/resume, registered starts, and capture lifecycle. |
| **177 lines** | `models/imitation/memory_aware_carry.py:54` | `predict_with_diagnostics()` | Intercepts and overrides `CubeCarry` stop states via attribute mutation (`self.stop = None`). |
| **165 lines** | `models/imitation/inference.py:105` | `PolicyInference.__init__()` | Large branching factory across 11 checkpoint architectures. |

### Concrete refactoring priorities (low-risk, incremental)

1. **Split `run_imitation.py` into composable phases** (policy builder,
   session/environment setup, tick loop, and shutdown orchestrator) without
   altering CLI flags or frozen teacher behavior.
2. **Extract `CubeCarry` into explicit phase handlers** (`_step_release_verify`,
   `_step_placement_probe`, `_step_missing_button`, `_step_approach_pad`) and
   replace class-attribute mutation flags with a typed dataclass config.
3. **Break circular/redundant imports in `models/imitation/`:**
   - `models/imitation/recurrent.py:210` imports `behavior_cloning_loss` and
     `augment_batch` from `.train_bc` inside `run_recurrent_epoch()`, while
     `train_bc.py:29` imports `run_recurrent_epoch` from `.recurrent`. Moving
     loss and augmentation helpers to a shared `losses.py` removes the cycle.
   - `models/imitation/recurrent.py:88` duplicates `from .dataset import BINARY_ACTION_COLUMNS`
     inside `GoalConditionedRecurrentPolicy.__init__()` (already imported at line 7).
   - `models/imitation/memory_aware_carry.py:24-52` duplicates the exact 13-line
     state reset body between `reset()` and `reset_memory()`.

## 4. Code duplication and drift

### `recorder.py` vs. `tools/shionn-recorder-standalone/src/shionn_recorder/recorder.py`

- Root `recorder.py` is 1,026 lines; the standalone package copy is 1,014 lines.
- `diff -u` reports **252 lines of divergence** between the two files.
- Bug fixes (e.g., frame-timing diagnostics, fail-closed writer checks, control-key
  handling) applied to root `recorder.py` do not automatically propagate to the
  standalone recorder, risking silent behavioral divergence.

**Recommendation:** Either document the standalone package as an intentional
frozen fork with a sync checklist, or share a common core module/package.

## 5. ML architecture sprawl and March 2027 alignment

`models/imitation/inference.py:142-154` currently maintains **11 distinct policy
architectures**:

1. `shionn_imitation_v1` / `v2` (`LegacyImitationPolicy`)
2. `shionn_imitation_v3` (`V3ImitationPolicy`)
3. `shionn_imitation_v4_binned` (`V4BinnedImitationPolicy`)
4. `shionn_imitation_v5_residual` (`ImitationPolicy`)
5. `shionn_imitation_v5_binned` (`BinnedImitationPolicy`)
6. `shionn_imitation_v5_gated_binned` (`GatedBinnedImitationPolicy`)
7. `shionn_imitation_v5_gru_binned` (`RecurrentBinnedPolicy`)
8. `shionn_imitation_v5_gru_goal_binned` (`GoalConditionedRecurrentPolicy`)
9. `shionn_imitation_v5_gru_visual_goal_binned` (`VisualGoalRecurrentPolicy`)
10. `shionn_imitation_v5_gru_puzzle_progress_binned` (`PuzzleProgressPolicy`)

In addition, puzzle perception and control are split across three parallel
tracks:
- **Learned BC + phase conditioning** (`PuzzleProgressPolicy` — active v2 fit,
  no demonstrated live manipulation yet).
- **Hybrid teacher** (`CubeHeatmap` + `CubeApproach` -> `CubePickup` ->
  `CubeCarry` -> `ExitAperture` — only configuration with repeated end-to-end
  completions on `shionn_cube_button_v1`).
- **Experimental visual memory** (`VisualObjectMemory` +
  `BoundedVisualReacquirer` + `MemoryAwareCubeCarry`) and standalone offline
  abstractions (`PuzzleSkills`, `CubeLocalizer`).

**Key March 2027 observation:**
- The visual-only deployment contract is rigorously preserved in code:
  `VisualObjectMemory`, `PuzzleProgressPolicy`, `CubeCarry`, and `inference.py`
  consume only screenshots, prior actions, and internal state; engine events
  (`shionn_events.nut`, `registered_starts.py`) remain strictly external.
- However, `models/imitation/puzzle_landmarks.py` still relies on fixed HSV/RGB
  thresholds (`r >= 20`, `r - g >= 16`, `area >= 35`, `w >= h`) and largest-area
  selection with no temporal identity association—matching the occlusion and
  multi-candidate failure modes documented in `docs/CURRENT_STATE.md`.
- No Gym-compatible RL environment, reset harness, or reward wrapper exists yet
  (consistent with `docs/NEXT_ACTIONS.md` priority 7).
