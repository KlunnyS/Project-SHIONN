# Runtime, Safety, and Security Audit

## 1. Live Portal 2 control and cleanup architecture

### Strengths
- **Ordered, fault-tolerant shutdown (`gameplay_cleanup.py`, `run_imitation.py:2300-2486`):**
  `GameplaySignalHandlers` converts `SIGINT`/`SIGTERM` into `GameplaySignalInterrupt`
  and masks repeat signals during teardown. `run_cleanup_steps()` executes every
  shutdown step even if an earlier step raises, finalizes video and `attempt.jsonl`
  before requesting `disconnect`, verifies Source's `Dropped <player> from server`
  acknowledgement, and writes an atomic `cleanup.json` sidecar via `os.replace()`.
- **Defensive compositor focus guard (`focus_guard.py`):**
  Uses `fcntl.flock()` on a per-user, per-Hyprland-instance lockfile, refuses to
  proceed if a prior crash left unrestored state, verifies pointer-confinement
  rule matching via an independent readable property (`no_follow_mouse`), and
  preserves external user preference changes during restoration.
- **VScript event guards (`portal_assets/scripts/vscripts/shionn_events.nut`):**
  Clean state guards (`SHIONNEpisodeActive`, `SHIONNEpisodeFinished`,
  `SHIONNTimeoutDisabled`) prevent duplicate ready/terminal emissions within an
  attempt.

### Concrete runtime bugs and reliability risks

#### 1.1 Silent socket EOF in `wrapper.py:read_console()` and `registered_starts.py:console_query()` timeout
- **Locations:** `wrapper.py:62-84`, `registered_starts.py:110-147`
- **Issue:** In `Portal2Controller.read_console()`:
  ```python
  data = self.sock.recv(4096)
  if not data:
      break
  ```
  On a non-blocking TCP socket, `recv()` returning `b""` signals **remote EOF
  (connection closed)**, not "no data yet" (which raises `BlockingIOError`).
  `read_console()` silently returns `""` without closing or flagging the dead
  socket. In `registered_starts.py:console_query()`, the polling loop then spins
  at 50 Hz until `deadline` expires and raises a generic timeout error.
- **Additional marker fragility (`registered_starts.py:138-139`):**
  `console_query()` requires `marker + "_BEGIN"` and `marker + "_END"` to appear
  as **exact stripped lines** (`if marker + "_BEGIN" in complete`). If Portal 2
  emits any non-newline-terminated engine text immediately before `echo`, the
  begin marker is concatenated onto the preceding line and never matches.
- **Relevance to v8 `getpos` timeout:** `docs/NEXT_ACTIONS.md` Priority 1 notes
  that v8 timed out before fresh `getpos` markers and left no persisted error
  transcript. Both silent EOF and exact-line marker mismatch are prime candidates;
  furthermore, callers should persist `RuntimeError` text (which already includes
  `begin_marker_seen`, `end_marker_seen`, and `console_tail`) to a setup
  diagnostic file on failure.

#### 1.2 False-positive process detection in `wrapper.py:is_game_running()`
- **Location:** `wrapper.py:611-618`
- **Issue:**
  ```python
  subprocess.check_output(["pgrep", "-f", "portal2_linux|hl2_linux|portal2|portal2.exe"])
  ```
  `pgrep -f` matches the **entire command line** of every process on the system.
  Any unrelated shell, editor, log tailer, or Python command containing the
  substring `portal2` (such as `tail -f portal2_console.log` or a script path
  mentioning `portal2`) will make `is_game_running()` return `True`, causing
  launch logic to skip starting the game or cleanup fallback checks
  (`gameplay_cleanup.py:214`) to misreport game liveness.
- **Recommendation:** Match executable/comm names (`pgrep -x` or inspect
  `/proc/<pid>/comm` and Wine/Proton command patterns specifically) rather than
  an unanchored substring `portal2`.

#### 1.3 Repeated file open/close in `wrapper.py:read_console()`
- **Location:** `wrapper.py:95-106`
- **Issue:** Every non-empty `read_console()` call opens `self.log_file` in
  append mode, writes, and closes it. During 24–50 Hz polling loops this causes
  unnecessary filesystem churn. Keeping a line-buffered handle closed in
  `disconnect()` is cleaner and faster.

#### 1.4 `MemoryAwareCubeCarry` double floor-button detection and stale cube threshold
- **Locations:** `models/imitation/memory_aware_carry.py:59-88`, `models/imitation/cube_carry.py:90-92`
- **Issue 1 (redundant compute):** On every carry tick,
  `MemoryAwareCubeCarry.predict_with_diagnostics()` calls
  `observe_floor_button(frame, include_high=not self.near_button)` (full 1080p ->
  320x180 OpenCV resize + `connectedComponentsWithStats`), and then immediately
  calls `super().predict_with_diagnostics(frame)`, which calls
  `observe_floor_button_candidates(frame, ...)` a **second time** on the exact
  same frame.
- **Issue 2 (hardcoded threshold):** `memory_aware_carry.py:87` gates cube
  visibility on hardcoded `cube_confidence >= 0.5`. Following the 2026-11-29
  cube-loss false-positive audit (where a non-cube bottom-edge candidate scored
  `0.5004` with zero blue ring area), the probe gate was raised to `>= 0.55`
  plus ring area `>= 12 px²`, but `MemoryAwareCubeCarry`'s own observation gate
  still trusts `>= 0.5` without ring-area support.

## 2. Security review

### 2.1 Checkpoint deserialization (`models/imitation/checkpoint.py:77`)
- `torch.load(checkpoint_path, map_location=device, weights_only=False)` invokes
  Python's `pickle` deserializer, which allows arbitrary code execution if an
  attacker-supplied `.pt` file is loaded.
- **Risk context:** Low-to-moderate for strictly local, self-trained checkpoints;
  high if checkpoints are ever exchanged externally or loaded from shared media.
- **Recommendation:** Since checkpoint metadata is already stored in the
  sibling `.json` contract, consider migrating to `weights_only=True` (storing
  only tensors and primitive dicts/lists, or using `torch.serialization.safe_globals`).

### 2.2 Local Dash dashboard (`dashboard/backend/project.py`)
- **Findings:** Well-hardened for a local control UI:
  - Binds to `127.0.0.1:8050` only.
  - Uses strict allow-lists for `task`, `maps`, `device`, `mode`, and existing
    verified checkpoints (`_validated_checkpoint`).
  - Validates `run_name` with `^[A-Za-z0-9_-]{1,64}$` and checks
    `Path.is_relative_to(parent)` against path traversal.
  - Launches subprocesses with argument arrays (`shell=False`), single-job lock
    (`_require_idle()`), and graceful `SIGINT` termination.
- **Limitation:** Still hardcoded to legacy navigation maps (`dataset_test1`–`12`,
  `evaluation1/2`) and `data/splits/frozen_v3.json`; cannot manage the active
  March 2027 cube-button puzzle workflow.

### 2.3 Input/command sanitization
- `registered_starts.py:53` validates `map_name` with `^[A-Za-z0-9_-]+$` and
  ensures finite numeric `position`/`angles` before building `setpos`/`setang`
  console commands.
- `focus_guard.py:81,175` validates Hyprland window addresses with
  `^0x[0-9a-fA-F]+$` before passing them to `hyprctl`.

## 3. Workstation portability and hardcoded dependencies

| File | Hardcoded assumption | Impact |
|---|---|---|
| `calibrate_puzzle.py:24,51,84,235` | `docs/local/full-puzzle-early-floor-nov23` (gitignored), `hyprctl`, monitor `DP-1`, `fish` shell | Fails on any other monitor/compositor/shell or clean clone without `docs/local/`. |
| `scripts/diagnostics/verify_teacher_bundle.py:55-57` | `/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/...` | Machine-specific Steam library path hardcoded into `REQUIRED_EXECUTION_FILES`. |
| `wrapper.py:15-18` | `glob.glob(... ".venv/lib/python*/site-packages")[0]` | Nondeterministic selection if `.venv/lib/` contains multiple `python3.*` directories. |
| `run_model.sh:42` | `WAYLAND_DISPLAY="${WAYLAND_DISPLAY:-wayland-1}"` | Sensible fallback, overrides only when unset. |
