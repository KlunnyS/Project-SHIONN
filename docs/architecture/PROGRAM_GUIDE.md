# Program guide

This guide describes the implemented SHIONN pipeline. For the current training
state, resource limits, monitoring, and safe resume command, see the
[training runbook](../TRAINING_RUNBOOK.md). For workflows, command-line options,
and defaults, see the [CLI reference](../guides/CLI_REFERENCE.md). Run commands from the
repository root unless stated otherwise.

## Policy variants

See the [current state](../CURRENT_STATE.md) for puzzle evidence and priorities.
Optional recurrent/coordinate/crop-conditioned policies have separate checkpoint
identities. Visual-goal data is still development-only; implementation tests are
not evidence of improved gameplay. [Registered starts](../guides/REGISTERED_STARTS.md) use
engine telemetry only for setup/verification, never as policy features.

## Screenshot-derived object memory

`models/imitation/visual_memory.py` stores screenshot-derived category,
relative bearing, reliability, inferred state and age. Reliability decays over
control ticks; translation increases bearing uncertainty. A mouse turn is
integrated only when the caller supplies a measured `mouse_dx_to_bearing`
calibration. Without calibration, the old bearing is invalidated and a coarse
look-back direction is retained. `BoundedVisualReacquirer` performs stationary
mouse search only; stale memory does not authorize forward movement or use.

`MemoryAwareCubeCarry` is an experimental runner variant selected with
`--cube-carry --cube-visual-memory`. It stores high-confidence button cues
during approach and uses bounded reacquisition after button loss while carrying.
It also logs cube evidence: extent-detector bearing while approaching and the
held-ring bearing only when the carry controller's continuity check passes.
The held-ring memory uses an internal 0.8 trust weight, not a calibrated
probability. A new experimental path uses remembered cube evidence to replace
the base approach recovery with up to 48 stationary search turns after stable
cube acquisition and subsequent detector loss. Initial target discovery and
unacquired detections retain the base behavior. The cube reacquisition change
has not been tested live; nor has the current 48-update button search. Two
earlier 24-update button searches failed to reacquire the button. Memory decay,
confidence and uncertainty limits remain engineering thresholds. Compare the
variant with the frozen teacher on matched resets and varied layouts before
claiming an awareness benefit.

The current red-component floor-button cue returned no candidate at frame 48
in any of the four human-validated development layouts even though the button
was visible; in sampled `dev04` frames its first candidate appeared at frame
192 after pickup. This is an offline same-cohort spawn-view false negative,
not evidence of autonomous reacquisition. Any threshold or resolution change
needs a separate false-positive screen.

## What runs today

SHIONN records human Portal 2 demonstrations, caches aligned video and actions, trains a behavior-cloning policy, and runs that policy against the live game. The policy receives screenshots/history and, for the optional visual-goal architecture, a visually selected target crop. Netconsole events are used by the surrounding program to start and stop attempts; they are not model inputs. A Gym-style API, reward calculation, and reinforcement-learning trainer remain future work.

```text
Portal 2 + chamber VScript
    ├─ netconsole EVT messages ────────┐
    ├─ Wayland screen frames ───────────┤ record_dataset.py + recorder.py
    └─ physical keyboard/mouse events ─┘            │
                                               episodes/<outcome>/
                                                       │
                                    models.imitation.preprocess
                                                       │
                                      cached_frames/*.npy + *.json
                                                       │
                                        models.imitation.train_bc
                                                       │
                                           best.pt / last.pt
                                                       │
                   Portal 2 ← wrapper.py ← run_imitation.py ← inference.py
```

## 1. Game, chamber, and control channel

[`wrapper.py`](../../wrapper.py) owns the `Portal2Controller`. It connects to the game's local netconsole, normally started with `-netconport 8020`, sends commands such as `map dataset_test3`, reads console output, and translates predicted actions into game input. If Portal 2 is not running, the recorder and live runner can launch it through Steam; an already-running game must have the matching netconsole port enabled.

Each instrumented chamber contains a `logic_script` that loads [`shionn_events.nut`](../../portal_assets/scripts/vscripts/shionn_events.nut). A start trigger calls `SignalChamberReady()`, a goal trigger calls `SignalGoalReached()`, and optional failure triggers call functions such as `SignalTimeout()` or `SignalOutOfBounds()`. The script emits lines of the form `EVT|chamber_ready|...`, `EVT|goal_reached|1`, and `EVT|episode_failed|reason`. Its guards prevent duplicate start and terminal signals within an attempt. The chamber must send ready on every reload or the recorder will wait until `--ready-timeout` expires.

The [chamber authoring guide](../guides/CHAMBER_AUTHORING.md) is the source of truth for
building, wiring, compiling, and hand-verifying those maps.

`Portal2Controller.apply_action()` holds/release movement, jump, use, and portal-fire commands only when their predicted binary state changes. Mouse look is sent as relative `uinput` movement. `release_policy_actions()` releases held controls at boundaries and shutdown. The controller also has `play_csv()` for replaying a saved action sequence.

## 2. Screen and physical input capture

[`recorder.py`](../../recorder.py) provides the capture primitives used by both recording and live inference:

| Component | Responsibility |
|---|---|
| `find_input_devices()` | Finds readable physical keyboards and pointing devices; `--mouse-device` can select a pointer. |
| `InputTracker` | Reads physical `evdev` events on background threads, keeps key-hold state, catches short presses, and accumulates mouse deltas between ticks. |
| `WaylandCamera` | Runs `wf-recorder` as a long-lived raw BGR video source and retains the latest frame. |
| `FFmpegVideoWriter` | Streams those BGR frames to an audio-free H.264 MP4 using `libx264`. |
| `EpisodeRecorder` | Writes one frame and action row per tick, then publishes a finished episode under its outcome. |

The normal recording contract is 1920×1080 at 24 FPS with CRF 20. These values are flags on the recorder. On this Linux/Wayland setup, the desktop user needs access to `/dev/input` and `/dev/uinput`; run the recorder as that user, not with `sudo`. `./install_dependencies.sh --permissions` sets the persistent input permissions, and `wf-recorder -L` lists display outputs.

## 3. Human demonstration recorder

[`record_dataset.py`](../../record_dataset.py) is the normal data-collection entry point. It connects to netconsole, starts input and camera capture, waits for the focus delay, loads the selected map, then waits for `EVT|chamber_ready`. After ready, each 24 Hz tick writes a frame and its aligned input snapshot. The first goal or failure event, or the local `--duration` limit, ends the attempt. Repeating `--map` selects multiple chambers; after each successful run it advances to the next map, cycling through the list until every map reaches its target. A failure retries the current map.

`--episodes N` counts **successful** `goal_reached` episodes per map. Failed attempts are still saved and retried; they do not advance the success quota. The terminal prints per-map and overall counts plus total attempts after each completed recording. Once every map reaches the target, the recorder sends `disconnect` to return Portal 2 to its menu. With `--episodes 0` (the default), recording continues until K or Ctrl+C. During an active attempt, Esc toggles pause/resume: the recorder omits frames and actions while paused, drops inputs accumulated in the menu, and does not count paused time toward the local duration. K stops the session from either running or paused state without restarting the chamber; an active partial episode is finalized under `interrupted`. These controls also apply to recovery and low-level recording. Ctrl+C remains an emergency stop. Model inference retains its separate Esc-to-stop behavior.

Episodes start in `episodes/.in_progress/` and move to `episodes/<outcome>/episode_<timestamp>/` only after the video writer finalizes. A finished episode contains:

| File | Contents |
|---|---|
| `video.mp4` | Audio-free H.264 screen frames, one per recorded tick. |
| `actions.csv` | `timestamp`, `frame_idx`, four movement columns, `jump`, `crouch`, `use`, two portal-fire columns, `mouse_dx`, and `mouse_dy`. |
| `metadata.json` | Map, capture validity and timing; optional human-goal, registered-start and collection-plan provenance. Older map-only metadata remains supported. |

The folder name records the outcome, while `metadata.json` records the chamber. The video and CSV remain the source data for training. Recording artifacts are ignored by Git.

## 4. Dataset report and offline cache

[`scripts/analysis/dataset_stats.py`](../../scripts/analysis/dataset_stats.py) scans completed episodes and reports counts and action rows by outcome, recording date, and chamber. It excludes `.in_progress` entries and episodes without `video.mp4`. A legacy episode without a map label appears as `unknown`.

Pass `--cache-dir data/datasets/recovery_cached_frames` to compare the selected
recordings against episode IDs in a preprocessing cache. This reports cached,
uncached, and cache-only episodes, making it useful to verify a selected batch
without silently including older recordings from the same source directory.

Approved pre-wall proactive-turn clips have a separate source directory and
cache (`episodes/corrections/proactive_turns/goal_reached` and
`data/datasets/proactive_turn_cached_frames`). Keep them separate from
`episodes/recovery` so later dataset reports and split manifests retain their
meaning.

[`models/imitation/preprocess.py`](../../models/imitation/preprocess.py) discovers episodes with both `video.mp4` and `actions.csv`. Point `--recordings-dir` at `episodes/goal_reached` when preparing expert demonstrations; the default `episodes` includes valid captures across outcome directories. Before publishing a cache, it checks that `frame_idx` starts at zero and is contiguous and that the declared video frame count equals the CSV row count. It decodes BGR video, converts frames to RGB, and resizes them to 320×180 with area interpolation.

The recorder now retains captures with detected input, camera, synchronization, or writer failures under `invalid/`, sets `capture_valid: false` and records the diagnostic reason in `metadata.json`. Preprocessing excludes these marked captures. Older recordings without these fields remain eligible under the existing discovery rules; this change does not reclassify historical data.

For each episode, the cache contains the map label when present in the source recording. Older caches without that field can resolve it from their source `metadata.json`. The cache also contains:

| File | Contents |
|---|---|
| `<episode>.npy` | Memory-mappable `uint8` RGB frames shaped `(N, 180, 320, 3)`. |
| `<episode>.actions.npy` | `float32` action labels shaped `(N, 10)`. |
| `<episode>.json` | Source paths, frame count, source size/FPS, cached action filename, and preprocessing contract. |

The ten training labels are `move_w`, `move_a`, `move_s`, `move_d`, `jump`, `use`, `fire_left`, `fire_right`, `mouse_dx`, and `mouse_dy`. The recorded `crouch` column is retained in the CSV but excluded from this policy. Existing complete caches are skipped; `--overwrite` rebuilds them. [`models/imitation/dataset.py`](../../models/imitation/dataset.py) memory-maps cached arrays, stacks four frames into `(12, 180, 320)`, and excludes leading idle frames before the first recorded action. Splits are made by whole episode, not by individual frame.

New recordings append diagnostic CSV columns for input-snapshot call brackets,
frame ID, frame receive/sample monotonic times, receive age, reuse and cumulative
input-discard count. Existing action columns are unchanged; preprocessing ignores
the extra fields. The camera atomically publishes image/ID/time and retains its
image-only API. Receive time means completion of the raw pipe read in Python,
not compositor exposure. IDs identify delivered frames even when pixels are
identical; input-discard count changes identify pause/resume discontinuities.
Live policy tick logs include the same selected frame identity, receive ages,
reuse/skipped IDs and inference brackets. These fields do not change control
or impose freshness checks. See the [timing audit](../archive/timing_and_input/HISTORY_TIMING_AUDIT_2026_11_02.md).

On this machine, `episodes/` and `data/datasets/cached_frames/` are symlinks into `/mnt/extra/Project-SHIONN/`. The drive must be mounted before recording, preprocessing, or training. The paths used in commands stay the same.
The checkpoint and backup directories under `models/imitation/` are also symlinks to `/mnt/extra/Project-SHIONN/models/imitation/`. Put future runs under `models/imitation/checkpoints/runs/<name>` so they use the extra drive without another symlink.

## 5. Network, training, and checkpoints

Recovery development can additionally reserve whole recovery recordings using
`data/annotations/recovery_transfer_development_v1.json`, without changing the
historical frozen-v3 roles. `models/imitation/recovery_transfer.py` validates
the 22/9/6 partition and pinned initial checkpoint, and returns only permitted
training manifests. Future trainers must use that loader rather than the older
all 31-recovery probe loader. `scripts/benchmarking/benchmark_recovery_transfer.py` scores initial
48-frame, full-reference and remainder windows offline, with exposure warnings
for already-trained recordings. These imitation scores do not measure actual
wall escape. See the [protocol](../archive/navigation/RECOVERY_TRANSFER_PROTOCOL_2026_11_03.md).

[`models/imitation/network.py`](../../models/imitation/network.py) defines the current 13.2M-parameter `shionn_imitation_v5_residual` family. It takes four 320×180 RGB frames as 12 channels. Residual visual stages use GroupNorm, SiLU, squeeze/excitation, dropout, and a 3×5 spatial bottleneck before eight independent binary action heads and either Gaussian or discrete mouse heads. Exact v1/v2, v3, and v4-binned implementations remain available for loading older checkpoints. The model does not read the chamber label or netconsole messages.

[`models/imitation/train_bc.py`](../../models/imitation/train_bc.py) trains v5 on cached expert episodes. It chooses CPU or CUDA and enforces the [versioned frozen split](../guides/DATA_SPLIT.md) by default: `dataset_test1`–`dataset_test10` train, while all episodes from `dataset_test11` and `dataset_test12` validate. `evaluation1` and `evaluation2` remain outside training. This is a whole-chamber split, never a frame-level split. `--unfrozen-split` explicitly opts out for experiments; only then do `--holdout-map` and `--validation-fraction` choose a different validation split. By default the trainer draws equal expected numbers of training frames from each chamber per epoch. The regularized defaults use a binned mouse head, unweighted binary loss with a 3× jump-positive weight, mild temporally-consistent lighting augmentation, AdamW weight decay, label smoothing, dropout, and gradient clipping. `--sampling uniform` restores uniform-frame behavior. CUDA training uses mixed precision. Training uses batch 8 while validation uses a faster inference-only batch 32; metrics are weighted by sample count so the final partial batch cannot skew them. Validation loss selects `best.pt`.

Training has a 20-epoch maximum by default and stops after two complete epochs without a new lowest validation loss. After the first unimproved epoch, the default plateau scheduler reduces the learning rate to 25% so the second epoch is a lower-rate recovery attempt. `--early-stop-patience 0` disables stopping and `--lr-scheduler none` keeps a fixed learning rate. Scheduler and early-stopping state are checkpointed and restored; legacy checkpoints reconstruct their unimproved count from `metrics.jsonl`. Each completed epoch appends train/validation loss components, optimizer step, epoch duration, and current/next learning rates to that file. TensorBoard event files are not currently written.

[`models/imitation/checkpoint.py`](../../models/imitation/checkpoint.py) saves a `.pt` file with model weights, optimizer state, scheduler/early-stopping state, epoch/step, best validation loss, and configuration, plus a matching `.json` contract. `last.pt` is written after each epoch; `best.pt` is replaced when validation improves. By default, resumable `step_*.pt` files are also written every 10,000 optimizer steps. `--checkpoint-every 0` disables only those step files. `--resume PATH` restores training state but requires compatible architecture, data, optimization, and scheduler settings. An expanded dataset can change class weights and mouse scale; use a new checkpoint directory for a new dataset run.

The current frozen base cache contains 1,300 episodes; the training runbook also documents earlier 850-episode runs and their historical systemd, file-limit, memory, and checkpoint settings. Do not copy a historical resume command into a new run without checking its dataset and split.

The frozen split uses complete unseen chambers for validation. Use the separate evaluation chambers and repeated autonomous runs for generalization results; prior live runs on those evaluation chambers should be disclosed.

## 6. Live policy runner and diagnostics

Logged runs also use [`live_input_telemetry.py`](../../live_input_telemetry.py) for
independent desktop sampling and asynchronous camera observations. Live sequences
require a mouse preflight by default. The [benchmark workflow](../guides/BENCHMARKING.md)
documents log fields, focus gating, submission failures, and capture-review rules.

[`run_imitation.py`](../../run_imitation.py) loads a checkpoint through [`models/imitation/inference.py`](../../models/imitation/inference.py), connects to Portal 2, optionally loads a map, starts the same Wayland capture path, and predicts actions at `--fps`. Inference applies the same frame conversion and normalization contract used for training. It keeps a four-frame history, repeats the first frame until the history fills, and uses the controller to apply key transitions and relative mouse motion.

`--dry-run` still captures and predicts but does not apply predicted controls. `--record-video` writes a model-attempt MP4 under `model_attempts/` by default and a matching JSONL log. `--log-actions` writes JSONL without video. Logs contain metadata, per-tick applied `action`, unchanged policy `raw_action`, whether mouse output was limited, model diagnostics, focus state, console events, terminal outcomes, errors/stops, and a final summary with its stop reason. Sustained idle output, commanded movement without visual change, and same-direction movement/turning create start/end `diagnostic` records named `policy_freeze`, `wall_stuck`, and `turn_loop`; their start counts are included in the summary. These are **model-generated attempts**, not expert training labels.

The runner normally stops at its `--max-seconds` limit or a goal/failure event. When `--max-seconds` is positive, a chamber `episode_failed|timeout` message is logged but does not end the run; the runner's own time limit controls it. With `--max-seconds 0`, chamber timeout is terminal. Escape from a readable physical keyboard and Ctrl+C are stop paths. Held actions are released in cleanup. `--mouse-max-abs N` is an opt-in live experiment that caps applied dx/dy without changing the checkpoint or raw logged output; no cap is applied by default. `--keep-focused` asks Hyprland to put Portal 2 in compositor fullscreen after map loading and requests `r_drawviewmodel 1` and `use weapon_portalgun`. For a direct XWayland game window, it activates input with a left click while Portal 2's `MOUSE1` binding is temporarily disabled and subsequently restored. For Gamescope, it focuses the outer `gamescope` window and avoids host pointer warps and synthetic clicks. During a supervised recovery handoff, it briefly switches to an empty Hyprland workspace and back to refresh Gamescope's relative mouse grab, then checks physical mouse movement against Portal 2 camera rotation before recording. It also restores game focus if the prior handoff left another window active. The complete process and current live verification are in [`handoff.md`](../archive/session_reports/handoff.md).

`run_model.sh` provides local capture defaults and requires an explicit `--checkpoint` so an older model is never selected silently. `run_model.fish` delegates to the same Bash launcher; `run_model_ssh.sh` also sets `--no-launch` and `--keep-focused` for an existing desktop/game reached over SSH. Both forward extra arguments to `run_imitation.py` through the shared launcher. The Wayland output is auto-detected unless `--output` is supplied.

[`run_model_sequence.py`](../../run_model_sequence.py) runs every requested checkpoint/chamber pair, repeating the matrix if requested. By default each attempt starts a fresh `run_imitation.py` process, loads its map, and stores its video and diagnostic log in its own directory. Opt-in `--persistent-mouse` instead calls the same runner in-process with a sequence-owned virtual mouse; policy, map, capture, and per-attempt diagnostics still reset. See the benchmark workflow for this input-lifecycle diagnostic. A `sequence.jsonl` file records the model, chamber, stop reason, duration, and output paths; completed sequences also write `benchmark_summary.json`. The sequence stops on Escape, Ctrl+C, or a runner error by default; a chamber failure is recorded as a completed attempt so the remaining comparisons can run.

[`scripts/benchmarking/benchmark_expert.py`](../../scripts/benchmarking/benchmark_expert.py) compares a checkpoint's predicted controls with human actions on the same held-out cached frames, including a final-frame segment. The trainer saves validation episode names in each new checkpoint. [`benchmark_sequence.py`](../../benchmark_sequence.py) summarizes repeated live attempts by checkpoint and chamber, with success rates and durations. Evaluation demonstrations can be recorded to `episodes_eval` using `record_dataset.py --episodes-root episodes_eval` and cached separately. See [the benchmark workflow](../guides/BENCHMARKING.md) for commands and interpretation.

## 7. Setup, maintenance, and tests

[`install_dependencies.sh`](../../install_dependencies.sh) creates/updates `.venv`, installs Python packages from `requirements.txt`, optionally installs `wf-recorder`, and optionally configures input-device permissions. [`check_dependencies.sh`](../../check_dependencies.sh) reports the current setup. `hammerpp-home.sh` opens the local Hammer++ installation. The [CLI reference](../guides/CLI_REFERENCE.md) lists the manual hardware probes under `scripts/diagnostics/`.

Run the automated suite with `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`. These tests cover recorder events and quota behavior, dataset reporting and preprocessing, model contracts, inference helpers, and stop/timeout handling. Hardware probes in `scripts/diagnostics/` run against real devices and are not part of that suite.
