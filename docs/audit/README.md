# Project-SHIONN Codebase Audit (2026-11-29)

Read-only codebase audit conducted on 2026-11-29 against commit `df9bcef` plus
the current local working tree. No source, test, configuration, or runtime
files were modified.

## Scope and methodology

- **Documentation & policy review:** `docs/README.md`, `docs/CURRENT_STATE.md`,
  `docs/MARCH_2027_DELIVERY.md`, `docs/NEXT_ACTIONS.md`,
  `docs/DOCUMENTATION_POLICY.md`, `docs/architecture/PROGRAM_GUIDE.md`,
  `scripts/README.md`, and `dashboard/README.md`.
- **Static analysis:** AST and pattern scan over all 256 active Python files
  (50,293 LOC, excluding `docs/local/` rollback snapshots and `plugins/`), plus
  markdown link verification across 97 active/archived docs.
- **Automated test execution:**
  - Main suite: `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`
    (both default GPU and `CUDA_VISIBLE_DEVICES=""` CPU-only).
  - Standalone recorder suite: `tools/shionn-recorder-standalone/tests`.
  - Teacher bundle readiness check: `scripts.diagnostics.verify_teacher_bundle`.
- **Targeted code inspection:** Live control/cleanup (`wrapper.py`,
  `gameplay_cleanup.py`, `focus_guard.py`, `registered_starts.py`,
  `run_imitation.py`, `calibrate_puzzle.py`, `recorder.py`), ML & puzzle stack
  (`models/imitation/{dataset,frozen_split,network,recurrent,train_bc,inference,checkpoint,cube_carry,memory_aware_carry,visual_memory,puzzle_landmarks,puzzle_progress,puzzle_skills,cube_localizer}.py`),
  dashboard (`dashboard/backend/project.py`), VScript (`shionn_events.nut`),
  and active configs/splits.

## Executive scorecard

| Area | Rating | Summary |
|---|---|---|
| Safety & visual-only contract | **Strong** | Strict separation of visual policy inputs vs. external netconsole harness; defensive `HyprlandFocusGuard` and ordered `gameplay_cleanup.py` with `cleanup.json` sidecar; zero `shell=True` or bare `except:` across active Python. |
| Test coverage breadth | **Strong** | 782 unit tests + 17 standalone tests; 23/23 root modules and 27/28 `models/imitation/` modules referenced in tests. |
| Test & verification health | **Needs immediate fix** | **14 unit test errors** on CPU (incomplete script-relocation mock patches, stale source hashes, refactor drift) plus **1 CUDA OOM failure** under GPU contention; `verify_teacher_bundle` currently fails (`ready: false`) on `gameplay_cleanup.py`. |
| Architecture & maintainability | **Moderate risk** | Severe monoliths (`run_imitation.py` 2,494 LOC / `main()` 1,239 LOC; `train_bc.py` 1,166 LOC / `main()` 584 LOC), 40+-state heuristic `CubeCarry` (`carry_step()` 209 LOC), 11 neural architectures, and 252-line drift between `recorder.py` and standalone recorder. |
| Runtime reliability | **Moderate risk** | Concrete bugs in `wrapper.py` (`pgrep -f` false-positive risk, silent EOF in `read_console()`), `registered_starts.py` (exact-line marker parsing & dead-socket spin), and `MemoryAwareCubeCarry` (double `observe_floor_button` call per tick, hardcoded `0.5` threshold). |
| Repository hygiene & docs | **Moderate risk** | Large uncommitted working tree (65M / 81D / 166??), 4 broken doc links, tracked 2.16 MB `video.mp4`, stale `CURRENT_STATE.md` readiness claim, and dashboard still pinned to legacy navigation workflow. |

## Top prioritized findings

| Priority | Severity | Finding | Location |
|---:|---|---|---|
| 1 | **High** | 14/782 unit tests error out on CPU due to 4 concrete drift causes (6 stale root-module mock patches after script relocation, 3 stale SHA-256 source pins, 3 `run_recovery_session.subprocess` refactors, 2 mock/cleanup mismatches). | [Test & Verification Audit](TEST_AND_VERIFICATION_AUDIT.md) |
| 2 | **High** | Teacher bundle readiness (`verify_teacher_bundle`) fails with `Execution source hash mismatch: gameplay_cleanup.py`, contradicting `CURRENT_STATE.md`. | [Test & Verification Audit](TEST_AND_VERIFICATION_AUDIT.md) |
| 3 | **High** | `wrapper.py:read_console()` silently treats socket EOF (`recv() == b""`) as empty read, causing `registered_starts.py:console_query()` to spin until timeout without surfacing disconnect—directly relevant to the unresolved v8 `getpos` timeout. | [Runtime, Safety & Security Audit](RUNTIME_SAFETY_AND_SECURITY.md) |
| 4 | **Medium** | `wrapper.py:is_game_running()` uses `pgrep -f "portal2_linux|hl2_linux|portal2|portal2.exe"`, which can false-positive on any process whose command line contains `portal2`. | [Runtime, Safety & Security Audit](RUNTIME_SAFETY_AND_SECURITY.md) |
| 5 | **Medium** | `MemoryAwareCubeCarry` calls `observe_floor_button()` twice per carry tick on the same frame and uses a hardcoded `0.5` cube-visibility threshold despite the 2026-11-29 false-positive audit raising the probe gate to `0.55`. | [Runtime, Safety & Security Audit](RUNTIME_SAFETY_AND_SECURITY.md) |
| 6 | **Medium** | Severe orchestration monoliths (`run_imitation.py:main()` 1,239 LOC; `train_bc.py:main()` 584 LOC; `cube_carry.py:carry_step()` 209 LOC) and 252-line drift between `recorder.py` and `tools/shionn-recorder-standalone`. | [Architecture & Code Quality Audit](ARCHITECTURE_AND_CODE_QUALITY.md) |
| 7 | **Medium** | Unit tests default to `device="auto"` and fail with CUDA OOM when a GPU training job is running concurrently. | [Test & Verification Audit](TEST_AND_VERIFICATION_AUDIT.md) |
| 8 | **Low** | `checkpoint.py` uses `torch.load(..., weights_only=False)` (pickle deserialization risk on untrusted checkpoints); machine-specific paths hardcoded in `calibrate_puzzle.py` and `verify_teacher_bundle.py`. | [Runtime, Safety & Security Audit](RUNTIME_SAFETY_AND_SECURITY.md) |
| 9 | **Low** | 4 broken markdown links (2 in `PROGRAM_GUIDE.md`, 2 `/tmp/` paths in archive), tracked 2.16 MB `sequences/TEST_0_mimic_sequence/video.mp4`, empty `scripts/legacy/`, and legacy navigation-only dashboard (`dashboard/backend/project.py`). | [Repo Hygiene & Docs Audit](REPO_HYGIENE_AND_DOCS_AUDIT.md) |

## Audit reports

1. [Test & Verification Audit](TEST_AND_VERIFICATION_AUDIT.md) — Test run outcomes, root-cause breakdown of all 14 errors, GPU contention, teacher bundle verification, and coverage gaps.
2. [Architecture & Code Quality Audit](ARCHITECTURE_AND_CODE_QUALITY.md) — Codebase metrics, static analysis, complexity hotspots, module duplication, ML architecture sprawl, and March 2027 alignment.
3. [Runtime, Safety & Security Audit](RUNTIME_SAFETY_AND_SECURITY.md) — Portal 2 control/cleanup, `getpos` timeout analysis, memory-aware carry bugs, checkpoint/dashboard security, and portability limits.
4. [Repo Hygiene & Docs Audit](REPO_HYGIENE_AND_DOCS_AUDIT.md) — Git working-tree health, broken doc links, tracked binary media, config proliferation, and documentation drift.
