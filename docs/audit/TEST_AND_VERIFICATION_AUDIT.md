# Test and Verification Audit

Observed on 2026-11-29 in `/home/user/Documents/GitHub/Project-SHIONN` using
`.venv/bin/python` (Python 3.14).

## 1. Execution summary

| Check | Command | Result |
|---|---|---|
| Main unit tests (default device) | `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | **782 ran: 767 passed, 1 failure (CUDA OOM), 14 errors** (33.3 s) |
| Main unit tests (CPU-only) | `CUDA_VISIBLE_DEVICES="" .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | **782 ran: 768 passed, 0 failures, 14 errors** (36.1 s) |
| Standalone recorder tests | `PYTHONPATH=tools/shionn-recorder-standalone/src .venv/bin/python -m unittest discover -s tools/shionn-recorder-standalone/tests -p 'test_*.py'` | **17 ran: 17 passed** (0.77 s) |
| Teacher bundle readiness | `.venv/bin/python -m scripts.diagnostics.verify_teacher_bundle --bundle docs/local/full-puzzle-early-floor-nov23` | **FAILED (`ready: false`)** — `gameplay_cleanup.py` hash mismatch |

## 2. Root-cause breakdown of the 14 CPU unit test errors

All 14 deterministic errors fall into four clean categories caused by recent
refactors that were not synchronized across the full test suite.

### Category A: Stale root-module `unittest.mock.patch` targets after script relocation (6 errors)

When standalone scripts were moved from the repository root into
`scripts/{analysis,benchmarking,preparation,review}/`, string patch paths in
tests were left pointing to the deleted root module names:

| Test | Broken patch target | New module path |
|---|---|---|
| `tests/test_action_alignment_audit.py:135` (`test_source_video_length_mismatch_rejected`) | `action_alignment_audit.csv.DictReader` | `scripts.analysis.action_alignment_audit` |
| `tests/test_benchmarking.py` (3 tests in `ExpertBenchmarkTest`) | `benchmark_expert.*` | `scripts.benchmarking.benchmark_expert` |
| `tests/test_paired_collection.py:325` (`test_annotation_source_substitution_rejected`) | `review_paired_goal_capture.VisualGoalSequenceDataset` | `scripts.review.review_paired_goal_capture` |
| `tests/test_visual_goal.py:429` (`test_preparation_rejects_development_before_loading_source`) | `prepare_visual_goal_pilot.warm_start_visual_policy` | `scripts.preparation.prepare_visual_goal_pilot` |

**Recommendation:** Update all six `patch(...)` strings to the new `scripts.*`
package paths (or use `patch.object(imported_module, ...)` so future moves fail
at import time instead of deep inside mock setup).

### Category B: Stale frozen source SHA-256 pins in `run_registered_start_teacher.py` (3 errors)

All three tests in `tests/test_run_registered_start_teacher.py` fail inside
`scripts/diagnostics/run_registered_start_teacher.py:56` (`verify_frozen_sources`):

- `FROZEN_RUNNER_SHA256` expects `7bdadfda24cc0330430c87491e0277a1b560f4323bad7206f2ec60c763a79861`,
  but `run_imitation.py` is currently `4e42beb5f38bb9b3381ef5fe8c26add0f292f83cd73f2cc44f642a6db72046a2`.
- `FROZEN_START_HELPER_SHA256` expects `73eaf37956ccf3cf49ef7c0ae7636307290709675efd68c1605a99fae7219428`,
  but `registered_starts.py` is currently `0622b82f5c03a73e116e6d0c99bf7c60231353babe68c1c122df2dad6dca2920`.

**Recommendation:** Refresh the pins once `run_imitation.py` and
`registered_starts.py` changes are reviewed and accepted, and run
`test_run_registered_start_teacher.py` as part of any change to those two files.

### Category C: `run_recovery_session.py` subprocess refactor drift (3 errors)

All three tests in `tests/test_observation_context.py` fail at line 187 (and
sibling test methods) with:

```text
AttributeError: module 'run_recovery_session' has no attribute 'subprocess'
```

`run_recovery_session.py` was migrated to shared child-process orchestration
(`gameplay_cleanup.run_gameplay_child`), removing its direct `subprocess`
attribute, while the mocks in `test_observation_context.py` still patch
`session.subprocess.run`.

**Recommendation:** Update `tests/test_observation_context.py` to patch the
current child-execution entry point used by `run_recovery_session.py`.

### Category D: Mock/contract drift in recording tests (2 errors)

1. `tests/test_dataset_named_starts.py` (`test_setup_restores_verifies_and_discards_input_before_capture`):
   Fails with `AttributeError: 'types.SimpleNamespace' object has no attribute 'pop_control_events'`.
   The fake tracker in the test predates the `pop_control_events()` control-key
   handling added to `record_dataset.py`.
2. `tests/test_input_timing_trace.py:239` (`test_trace_finalizes_even_when_setup_and_cleanup_raise`):
   Raises `RuntimeError: setup failed` (from `connect_controller`) and during
   `finally` cleanup logs a secondary mock error:
   `console read failed: TypeError: can only concatenate str (not "Mock") to str`
   because `gameplay_cleanup.request_main_menu()` calls `controller.read_console()`
   which returns an unconfigured `Mock` instead of a `str`.

**Recommendation:** Add `pop_control_events` to the fake tracker in
`test_dataset_named_starts.py`, configure `controller.read_console.return_value = ""`
in `test_input_timing_trace.py`, and verify the expected exception assertion.

## 3. GPU-contention fragility in unit tests

Running the test suite without `CUDA_VISIBLE_DEVICES=""` produced an additional
failure in `models/imitation/train_bc.py:1070` -> `models/imitation/recurrent.py:280`:

```text
torch.AcceleratorError: CUDA error: out of memory
Returning 2 (CUDA_ERROR_OUT_OF_MEMORY) from cuDevicePrimaryCtxRetain
```

Because background training jobs legitimately occupy the workstation GPU (e.g.,
the active v2 phase-model fit noted in `docs/CURRENT_STATE.md`), unit tests that
default to `device="auto"` collide with training and fail non-deterministically.

**Recommendation:** Default unit tests to `--device cpu` (or set
`CUDA_VISIBLE_DEVICES=""` in a standard test runner command/target) so offline
unit tests never contend with active GPU training.

## 4. Teacher bundle verification mismatch

Running `scripts.diagnostics.verify_teacher_bundle` returned:

```json
{
  "bundle": "/home/user/Documents/GitHub/Project-SHIONN/docs/local/full-puzzle-early-floor-nov23",
  "reference_manifest_sha256": "5dd3ebf58d880b1c2d27e2038be164f9eea9bdb7aba2f525e4fd30a5f6d6ae9f",
  "execution_manifest_sha256": null,
  "execution_files_verified": 0,
  "ready": false,
  "blockers": [
    "Execution source hash mismatch: gameplay_cleanup.py"
  ]
}
```

`docs/CURRENT_STATE.md:12` currently states that readiness passes after
refreshing `wrapper.py`, which is now stale because `gameplay_cleanup.py`
changed afterward. Because `calibrate_puzzle.py:79` gates calibration sessions
on `verify_bundle()`, teacher calibration runs will fail preflight until
`EXECUTION_SHA256SUMS` is audited and refreshed.

## 5. Coverage breadth and gaps

- **Strength:** Every root runtime module (`23/23`) and `27/28` modules under
  `models/imitation/` are referenced by `tests/test_*.py`.
- **Gap:** `models/imitation/cube_localizer.py` (template-matching baseline) has
  no unit test coverage.
- **Tooling gap:** No linter (`ruff`/`flake8`), type checker (`mypy`), or
  coverage runner (`pytest`/`coverage`) is installed in `.venv` or configured
  via `pyproject.toml`. Adding a lightweight `pyproject.toml` with `ruff` and a
  single CPU-only test command would catch broken patch strings and drift early.
