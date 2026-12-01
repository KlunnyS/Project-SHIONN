# Command-line reference

Run commands from the repository root. Python commands use `.venv/bin/python`
on this Linux installation. `-h` or `--help` prints the current parser for each
Python entry point; the defaults below reflect the current code. See the
[program guide](../architecture/PROGRAM_GUIDE.md) for component behavior and data contracts.

## Goal-directed navigation tools

The [archived paired-goal protocol](../archive/goal_conditioning/PAIRED_VISUAL_GOAL_COLLECTION_2026_11_15.md) records the original workflow.
For the March target, see [cube-button puzzle operations](CUBE_BUTTON_PUZZLE.md).

| Tool | Purpose |
|---|---|
| `record_recovery.py --load-map` | Optional reload before human recording |
| `record_recovery.py --registered-start ID --start-config PATH` | Reload, restore and verify a named pose |
| `record_recovery.py --requested-waypoint A` | Stop on correct/wrong waypoint or premature exit; store requested goal |
| `record_recovery.py --collection-plan PATH --collection-group ID --collection-session ID --map-file PATH` | Enforce first-pair/session gates and pin map/capture provenance |
| `paired_goal_collection.py register` | Offline append-only getpos registration |
| `paired_goal_collection.py commands` | Print commands; never execute them |
| `scripts/review/review_paired_goal_capture.py` | Offline capture/crop/annotation review gate; no training approval |
| `python -m models.imitation.goals` | Validate goal annotation structure |
| `python -m models.imitation.visual_targets` | Extract reviewed persistent visual targets into a new directory |
| `scripts/preparation/prepare_visual_goal_pilot.py` | Validate approved data and prepare a CPU manifest; no updates |
| `scripts/analysis/evaluate_visual_goal_counterfactual.py` | Bounded CPU goal-sensitivity report for a compatible checkpoint |

Use `.venv/bin/python TOOL --help` for the full parser. Later collection groups
require `--collection-stage full --first-pair-review PATH`. Run commands from the
repo root; referenced example approved ledgers/checkpoints do not exist yet.

## Common workflows

| Task | Command |
|---|---|
| Check the setup | `./check_dependencies.sh` |
| Install Python, capture, and input dependencies | `./install_dependencies.sh --all` |
| Open Hammer++ | `./hammerpp-home.sh` |
| Record 20 successful chamber runs | `.venv/bin/python record_dataset.py --map dataset_test2 --episodes 20` |
| Record pre-wall proactive turns | `.venv/bin/python record_dataset.py --proactive-turn --turn-direction left --map dataset_test1 --episodes 2` |
| Report dataset outcomes and chambers | `.venv/bin/python -m scripts.analysis.dataset_stats` |
| Cache successful demonstrations | `.venv/bin/python -m models.imitation.preprocess --recordings-dir episodes/goal_reached` |
| Train a new candidate | `.venv/bin/python -m models.imitation.train_bc --checkpoint-dir models/imitation/checkpoints/runs/candidate` |
| Plan the capped recovery fine-tune | `.venv/bin/python -m scripts.experiments.run_recovery_probe` (no training; see the runbook for the bounded execution command) |
| Run a configured model | `./run_model.sh --checkpoint PATH` |
| Run a configured model from an Arch/Niri session | `./run_model_niri.sh --checkpoint PATH` |
| Collect supervised recovery clips | `.venv/bin/python run_recovery_session.py --checkpoint PATH --target-corrections 30` |
| Run automated tests | `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` |

The recorder and live runner require a working Wayland desktop, Portal 2, and
input permissions. Dataset reports and training do not require the game. On the
current workstation, mount `/mnt/extra` before recording, preprocessing,
training, or inference because the large artifact directories are symlinks to
that drive. Use the [training runbook](../TRAINING_RUNBOOK.md) for the active
dataset's safe systemd command rather than treating the generic training row as
an operational prescription.

For an Arch Linux laptop running Niri, see the [Niri setup guide](NIRI_ARCH_SETUP.md).
That path supports model-run window focus; recovery handoff is not enabled until
cursor containment and Gamescope mouse reacquisition are validated there.

## `record_dataset.py`

Example: `.venv/bin/python record_dataset.py --map dataset_test3 --episodes 20`

For round-robin collection, repeat `--map`; `--episodes` is the successful-run target **for each map**:

```bash
.venv/bin/python record_dataset.py --map dataset_test5 --map dataset_test6 --map dataset_test7 --episodes 50
```

This records one success on each map before starting the next round. A failed attempt is saved and retried on the same map, so failures do not advance the round.

For proactive-turn corrections, add `--proactive-turn` and select a direction.
The recorder loads the map but waits without saving frames until you manually
position the player before a turn and press the physical **P** key. That makes
the clip begin before wall contact, not at spawn and not after getting stuck.
The default output root becomes
`episodes/corrections/proactive_turns/`; each successful clip is stored under
`goal_reached/` with its chamber and turn direction in `metadata.json`. **P**
must be unbound in Portal 2. Proactive-turn mode only accepts training maps
`dataset_test1`–`dataset_test10`, keeping the validation chambers out of the
training correction data.

Example batch for one direction (two successful clips on each of five maps):

```bash
.venv/bin/python record_dataset.py \
  --proactive-turn --turn-direction left \
  --map dataset_test1 --map dataset_test2 --map dataset_test3 \
  --map dataset_test4 --map dataset_test5 \
  --episodes 2 --duration 60
```

Repeat with `--turn-direction right` for a balanced 20-clip set. Vary the
starting distance and approach angle across attempts; use gradual mouse
steering and lateral movement where it helps the turn. After each successful
clip the recorder advances to the next map; unsuccessful or timed-out attempts
are saved by outcome and retried on the same map. Esc pauses/resumes recording,
K stops the session, and Ctrl+C is an emergency stop.

| Flag | Default | Meaning |
|---|---:|---|
| `--map NAME` | `dataset_test1` | Chamber sent as `map NAME`; repeat this flag to cycle distinct maps in order. Saved in each episode's `metadata.json`. |
| `--port N` | `8020` | Portal 2 netconsole TCP port. An existing game must have been launched with this port. |
| `--duration SECONDS` | `30` | Local maximum length of one recording; reaching it saves the attempt as `timeout`. |
| `--focus-delay SECONDS` | `5` | Time to focus Portal 2 before the first map load. |
| `--restart-delay SECONDS` | `1` | Pause after a completed attempt before loading the chamber again. |
| `--ready-timeout SECONDS` | `60` | Maximum wait for `EVT|chamber_ready` after a map load. |
| `--episodes N`, `--episode N` | `0` | Stop after N **successful** `goal_reached` episodes per map. Failures are saved and retried on that map. `0` cycles until K or Ctrl+C. After every map meets a finite target, return Portal 2 to the menu. |
| `--fps N` | `24` | Recording tick and video frame rate. |
| `--width N` | `1920` | Captured/video frame width. |
| `--height N` | `1080` | Captured/video frame height. |
| `--crf N` | `20` | H.264 encoder CRF passed to FFmpeg. |
| `--episodes-root PATH` | `episodes` | Recording root; proactive-turn mode defaults to `episodes/corrections/proactive_turns`. |
| `--proactive-turn` | off | Wait for physical P after manual positioning; save under a separate proactive-turn root. |
| `--oracle-source` | off | One diagnostic test1 demonstration with pose, map and camera-setting fingerprints; requires one episode,24Hz, explicit output and no-launch. See [expert replay](../archive/timing_and_input/EXPERT_ACTION_REPLAY_2026_11_12.md). |
| `--oracle-map-file PATH` | none | Actual installed test1 BSP to fingerprint for oracle capture. |
| `--oracle-checkpoint PATH` | deployed recovery checkpoint | Reference checkpoint/sidecar for oracle mouse-bin provenance. |
| `--turn-direction {left,right}` | required in proactive mode | Store the intended turn direction in episode metadata. |
| `--output NAME` | first detected output | Wayland monitor name from `wf-recorder -L`. |
| `--mouse-device PATH_OR_NAME` | auto-detected pointer | Exact `/dev/input/event*` path or case-insensitive fragment of a device name. |
| `--no-launch` | off | Require Portal 2 to be running instead of launching it through Steam. |

During an active recording, press **Esc** to pause or resume. Pausing writes no video frames or action rows and does not consume the `--duration` limit. Press **K** to end the session; a partial attempt is saved under `interrupted` and the chamber is not restarted. Ctrl+C remains an emergency stop. These controls also apply to `record_recovery.py` and the low-level `recorder.py`, not to model inference (where Esc still stops the policy). The recorder validates positive duration, ready timeout, FPS, width, and height; delays and episode target must be nonnegative, and map names must be unique. Run it as the desktop user, not with `sudo`.

## `scripts/analysis/dataset_stats.py`

Examples: `.venv/bin/python -m scripts.analysis.dataset_stats`,
`.venv/bin/python -m scripts.analysis.dataset_stats episodes/recovery/goal_reached`, or
`.venv/bin/python -m scripts.analysis.dataset_stats episodes/recovery/goal_reached --cache-dir data/datasets/recovery_cached_frames`

| Argument | Default | Meaning |
|---|---:|---|
| `dataset_dir` | `episodes` | Directory to scan for completed episodes. Passing the success folder limits the report to successful recordings. |
| `--cache-dir PATH` | none | Compare complete source episode IDs with preprocessing metadata in this cache; reports missing and cache-only IDs. |

## `models.imitation.preprocess`

Recommended command: `.venv/bin/python -m models.imitation.preprocess --recordings-dir episodes/goal_reached`

| Flag | Default | Meaning |
|---|---:|---|
| `--recordings-dir PATH` | `episodes` | Source tree. The default includes failed outcomes; choose `episodes/goal_reached` for expert-only training data. |
| `--cache-dir PATH` | `data/datasets/cached_frames` | Output directory for frame, action, and metadata cache files. |
| `--overwrite` | off | Rebuild episodes already present in the cache. Without it, complete cached episodes are skipped. |

The command checks frame/action alignment and stops with an error when a source episode violates the cache contract.
New caches store the map name. Training can also read it from the source recording for older caches.

## `models.imitation.train_bc`

Example: `.venv/bin/python -m models.imitation.train_bc --checkpoint-dir models/imitation/checkpoints/runs/new_v5 --checkpoint-every 0`

| Flag | Default | Meaning |
|---|---:|---|
| `--cache-dir PATH` | `data/datasets/cached_frames` | Cached frame/action dataset. |
| `--train-extra-cache-dir PATH` | none | Repeat to add cached correction episodes to training only, after the base episode split. |
| `--split-manifest PATH` | `data/splits/frozen_v1.json` | Enforce the versioned episode split, including validation and evaluation exclusions. |
| `--unfrozen-split` | off | Explicitly bypass the frozen manifest for experimental training only. |
| `--correction-sampling-fraction FLOAT` | `0` | Expected fraction of optimizer draws from the extra caches, such as `0.10`; requires extra cached episodes. |
| `--correction-group-fraction GROUP=FRACTION` | none | Repeat for every selected extra cache group, e.g. `proactive_turn=0.05` and `recovery=0.05`. Base receives the remainder. Each fraction must be positive and their sum below 1; cannot combine with a nonzero combined correction fraction. Frozen manifests identify groups even if a cache directory is moved. |
| `--start-window-frames N` | `8` | Usable frames after each episode's first action eligible for opening sampling boost. |
| `--start-sampling-boost FLOAT` | `1` | Multiply opening-frame sampling weight; `5` gives openings more training exposure. |
| `--map NAME` | all cached maps | Repeat to train on only the named chambers. An unknown or duplicate name is an error. |
| `--holdout-map NAME` | frozen test11/test12 | Optional under the frozen split; if supplied, values must exactly match test11/test12. Under `--unfrozen-split`, repeat to reserve complete chambers for validation. |
| `--epochs N` | `20` | Total number of epochs in the run; on resume this remains the total target. |
| `--batch-size N` | `8` | Training batch size. |
| `--validation-batch-size N` | `32` | Larger inference-only validation batch. Metrics are sample-weighted, so changing it does not change the contribution of the final partial batch. |
| `--learning-rate FLOAT` | `2e-4` | AdamW learning rate. |
| `--lr-scheduler plateau\|none` | `plateau` | Reduce the learning rate after validation stops improving, or keep it fixed. |
| `--lr-reduction-factor FLOAT` | `0.25` | Multiply the learning rate by this value when the plateau scheduler fires. |
| `--lr-reduction-patience N` | `0` | Extra unimproved epochs to wait before reducing the learning rate; `0` reduces it after the first miss. |
| `--min-learning-rate FLOAT` | `1e-6` | Learning-rate floor for plateau reductions. |
| `--weight-decay FLOAT` | `1e-4` | AdamW parameter regularization. |
| `--max-grad-norm FLOAT` | `1` | Global gradient clipping threshold; `0` disables clipping. |
| `--label-smoothing FLOAT` | `0.01` | Cross-entropy label smoothing for binary and binned mouse heads. |
| `--brightness-augmentation FLOAT` | `0.05` | Per-stack random brightness offset. All temporal frames receive the same transform. |
| `--contrast-augmentation FLOAT` | `0.10` | Per-stack random contrast variation around 1.0. |
| `--horizontal-flip-probability FLOAT` | `0` | Optional mirror augmentation. The trainer swaps A/D and negates mouse dx; it remains off by default because the Portal gun/HUD is asymmetric. |
| `--validation-fraction FLOAT` | `0.2` | Fraction of complete episodes used for validation only under `--unfrozen-split`; the frozen split uses declared roles. |
| `--seed N` | `0` | Shuffle seed for episode split and epoch order. |
| `--sampling chamber-balanced\|uniform` | `chamber-balanced` | Draw equal expected numbers of usable frames from each training map per epoch, or use legacy uniform frame sampling. The epoch still contains one draw per usable training frame. |
| `--binary-class-weighting balanced\|none` | `none` | Reweight binary action losses, or leave every class at weight 1 so recorded action frequencies determine the loss. Unweighted is the calibrated default. |
| `--jump-positive-weight FLOAT` | `3` | Set the positive jump weight as a multiple of the no-jump weight. |
| `--mouse-head gaussian\|binned` | `binned` | Gaussian head or independent dx/dy classification heads. Bins avoid averaging conflicting left/right demonstrations. |
| `--mouse-bins N` | `15` | Requested odd class count per axis for the binned head. Quantile edges are fitted from usable training actions only, with an exact zero class. |
| `--workers N` | `0` | PyTorch data-loader worker processes. |
| `--device auto\|cuda\|cpu` | `auto` | Training device; `auto` uses CUDA when available. |
| `--checkpoint-dir PATH` | `models/imitation/checkpoints_v5` | Directory for `best.pt`, `last.pt`, step checkpoints, and matching JSON files. Use `models/imitation/checkpoints/runs/<name>` for a new run on the extra drive. |
| `--checkpoint-every N` | `10000` | Save a `step_*.pt` checkpoint and refresh `last.pt` every N optimizer steps. `0` disables step checkpoints; epoch-end `last.pt` and improved `best.pt` remain. |
| `--log-every N` | `100` | Print average running loss every N training batches. `0` suppresses batch logs. |
| `--early-stop-patience N` | `2` | Stop after N complete epochs without a lower validation loss. `0` disables early stopping; `--epochs` remains the maximum. |
| `--resume PATH` | none | Resume model, optimizer, scheduler, and early-stopping state from a compatible checkpoint. Legacy checkpoints recover the consecutive-unimproved count from `metrics.jsonl`; a checkpoint that already meets patience exits without another epoch. Use `--lr-scheduler none` for legacy fixed-LR checkpoints that predate scheduler configuration. |

The default cache is not filtered by chamber or outcome; prepare it intentionally. With the default opening and correction weights, `--sampling uniform` shuffles every usable training frame once per epoch, retaining the recorded frame proportions between maps. Boosted openings or a correction fraction use weighted draws with replacement. `--binary-class-weighting none` disables action-class reweighting. Mouse deltas are still scaled numerically for Gaussian training; this does not change sample frequencies. On a larger dataset, frequent step checkpoints can consume substantial disk space. Each completed epoch also appends sample-weighted train/validation totals, per-action losses, the learning rate used, and the next learning rate to `metrics.jsonl`. The number of epochs and batches determines training time; this command does not run the live game.

For mouse, jump, and forward calibration procedures, see the
[benchmark workflow](BENCHMARKING.md). Binned checkpoints keep the fitted edges
and representative deltas inside the checkpoint. They use argmax independently
on each axis during inference.

For the 450-episode cutdown experiment (`dataset_test2` and `dataset_test5` through `dataset_test12`), use a separate checkpoint directory:

```bash
.venv/bin/python -m models.imitation.train_bc \
  --map dataset_test2 \
  --map dataset_test5 --map dataset_test6 --map dataset_test7 --map dataset_test8 \
  --map dataset_test9 --map dataset_test10 --map dataset_test11 --map dataset_test12 \
  --sampling uniform --binary-class-weighting none \
  --device cuda \
  --checkpoint-dir models/imitation/checkpoints/runs/cutdown_uniform_v1 \
  --checkpoint-every 0
```

## `scripts/experiments/run_recovery_probe.py`

Default is read-only planning. It verifies frozen train/validation membership,
excludes the six assessment episodes, and reports expected exposure without
constructing a GPU model or creating an output directory. Only `--execute`
starts training. Use [the runbook's service command](../TRAINING_RUNBOOK.md) for
the outer20-minute runtime limit; the Python deadline cannot interrupt blocked
GPU/I/O calls. No game interaction occurs in either mode.

| Option | Default | Meaning |
|---|---|---|
| `--execute` | off | Run both short warm-start arms, sequentially. |
| `--source PATH` | `models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt` | Supported V5 binned checkpoint; target contract is preserved. |
| `--output PATH` | `models/imitation/checkpoints/runs/recovery_onset_probe_v1` | Must be absent when execution begins; never overwrite an old experiment. |
| `--steps INT` | `1000` | Per-arm optimizer updates,1–1000. |
| `--time-budget-seconds FLOAT` | `1080` | Shared soft budget across setup, baseline, both arms and all evaluation; at most 1080. |
| `--window-frames INT` | `24` | Usable opening frames of recovery episodes to emphasize. |
| `--boost FLOAT` | `8` | Finite multiplier >1 for recovery openings; control uses1. Total recovery share remains5%. |
| `--learning-rate FLOAT` | `0.00001` | Same fresh-optimizer learning rate for both arms. |
| `--batch-size INT` / `--validation-batch-size INT` | `8` / `32` | Training/evaluation batches. Training/evaluation are float32. |
| `--seed INT` | `0` | Reset identically before each arm. |
| `--device cpu\|cuda` | `cuda` | No automatic CPU fallback. |
| `--split-manifest PATH` | `data/splits/frozen_v3.json` | Must match source split digest and exact episode membership. |
| `--base-cache PATH` | `data/datasets/cached_frames` | Frozen base cache. |
| `--recovery-cache PATH` | `data/datasets/recovery_cached_frames` | Frozen recovery training cache. |
| `--proactive-cache PATH` | `data/datasets/proactive_turn_cached_frames` | Frozen proactive training cache. |
| `--assessment-cache PATH` | `model_attempts/recovery_assessment_20261101/cache` | Exactly six fresh episodes; never sampled for gradients or endpoint selection. |

Read `report.json` and require `paired_complete: true` before comparing arms.
There is no automatic winner or promotion. Endpoints load for inference or a
fresh warm start; generic optimizer resume is rejected. The probe does not
claim a full dataset epoch from its capped updates.

## `run_imitation.py`

Example: `.venv/bin/python run_imitation.py --checkpoint models/imitation/checkpoints_v3/best.pt --map dataset_test3 --dry-run --max-seconds 10`

| Flag | Default | Meaning |
|---|---:|---|
| `--checkpoint PATH` | `models/imitation/checkpoints/best.pt` | Checkpoint to load. The Bash, Fish, and SSH launchers require this flag explicitly. |
| `--device auto\|cuda\|cpu` | `auto` | Device for policy inference. |
| `--jump-threshold FLOAT` | binary argmax | Use a validation-selected threshold between 0 and 1 for the jump action. |
| `--move-w-threshold FLOAT` | binary argmax | Override the forward action threshold between 0 and 1 for calibration tests. |
| `--mouse-decode argmax\|hierarchical\|expected` | `argmax` | Binned mouse decoder. `expected` uses the probability-weighted representative; `hierarchical` first gates zero using the next threshold. Argmax preserves current behavior. |
| `--mouse-move-threshold FLOAT` | `0.5` | For hierarchical decoding, output zero when its probability is at least this threshold. |
| `--mouse-max-abs N` | none | Experimental positive cap applied independently to mouse dx/dy. Raw and applied actions are both retained in JSONL. |
| `--port N` | `8020` | Portal 2 netconsole port. |
| `--fps FLOAT` | `24` | Observation/input tick rate; screen capture/video FPS use a rounded positive integer. |
| `--model-fps FLOAT` | same as `--fps` | Optional decision rate, an integer divisor of `--fps`; holds commands between decisions while updating frame history. See [experiment semantics](../architecture/MODEL_DECISION_RATE.md). |
| `--expert-replay PATH` | off | Diagnostic action source; bypasses neural inference. Use `run_expert_replay.py` to enforce the matching safety/timing profile. |
| `--replay-encoding raw\|binned` | `raw` | Replay original camera labels or source-bin encode/decode labels. |
| `--width N` | `1920` | Capture/video frame width. |
| `--height N` | `1080` | Capture/video frame height. |
| `--output NAME` | first detected output | Wayland monitor from `wf-recorder -L`. |
| `--map NAME` | none | Optionally load a chamber after connecting. |
| `--countdown SECONDS` | `3` | Delay before the policy loop starts; Escape can cancel during this period. |
| `--max-seconds SECONDS` | `60` | Local run limit. `0` removes the local limit; goal/failure events can still stop the run. |
| `--dry-run` | off | Compute predictions without applying them to the game. Capture, map loading, and optional logging still run. |
| `--no-launch` | off | Require an already-running Portal 2 process. |
| `--continue-after-event` | off | Continue the run after a goal/failure event, resetting policy history and releasing held actions. |
| `--record-video` | off | Save a timestamped model-attempt MP4 and matching JSONL diagnostics. |
| `--recording-dir PATH` | `model_attempts` | Directory for attempt videos and default diagnostic logs. |
| `--log-actions` | off | Write per-tick JSONL diagnostics without requiring `--record-video`. |
| `--log-file PATH` | none | Write diagnostics to this JSONL file; implies logging. |
| `--verbose` | off | Print a compact status line periodically. |
| `--status-every SECONDS` | `1` | Interval for status printing; telemetry and focus checks run separately. |
| `--telemetry-hz FLOAT` | `15` | Desktop/camera sampling target (1–20 Hz); logged runs sample desktop state outside inference. |
| `--mouse-preflight` | off | Verify opposing yaw responses, then reload the map before inference. Requires `--map` and `--keep-focused`; incompatible with dry-run/recovery handoff. Implies diagnostics logging. |
| `--keep-focused` | off | On Hyprland, focus Portal 2, enter compositor fullscreen, enable/equip the portal-gun viewmodel, activate XWayland input through `xte` without zooming, and restore focus/input after a loss. Requires `xte` (from `xautomation`). |
| `--hyprland-focus-guard` | off | Temporarily disable hover focus; stop on focus/window/workspace/monitor changes. Requires `--keep-focused` on Hyprland without recovery handoff; restores the previous setting on cleanup. Implies logging. |
| `--hyprland-confine-pointer` | off | Add a temporary confinement rule for the selected game window. Implies focus guard; requires mouse preflight. Stops if containment is outside/unknown and disables the rule/removes its tag on cleanup. |
| `--hyprland-instance VALUE` | `auto` | Hyprland instance signature; `auto` discovers candidates, including for SSH sessions. |

Positive `--max-seconds` makes the runner ignore chamber-only `episode_failed|timeout` as a stop signal; its own time limit remains authoritative. `--max-seconds 0` lets that event end the run. Escape and Ctrl+C stop the policy; held controls are released during cleanup.

## `run_model_sequence.py`

Example: `.venv/bin/python run_model_sequence.py --checkpoint old=models/imitation/checkpoints_v3/best.pt --checkpoint new=models/imitation/checkpoints_450_v3/best.pt --map dataset_test1 --map evaluation1 --repeats 3 --output DP-1`

The runner makes a full checkpoint × chamber matrix. By default, each repeat visits one chamber with every model before moving to the next chamber. Add `--plan-only` to print the jobs without opening Portal 2. All checkpoints and matching `.json` files must exist before the sequence starts.

| Flag | Default | Meaning |
|---|---:|---|
| `--checkpoint PATH` or `--checkpoint LABEL=PATH` | required, repeatable | Model checkpoint. A label names its result folders; without one, the checkpoint directory and filename become the label. |
| `--map NAME` | required, repeatable | Chamber to load for every model. |
| `--repeats N` | `1` | Number of attempts per model/chamber pair. |
| `--order map-first\|model-first` | `map-first` | Visit models within each chamber or chambers within each model, repeated N times. |
| `--recording-root PATH` | `model_attempts/sequences` | Parent directory for timestamped sequence folders. |
| `--max-seconds SECONDS` | `60` | Maximum live-policy time per attempt; `0` waits for an event or manual stop. |
| `--countdown SECONDS` | `3` | Delay before each policy attempt. |
| `--pause-seconds SECONDS` | `1` | Pause between attempts. |
| `--output NAME` | first detected output | Wayland monitor passed to each run. |
| `--device auto\|cuda\|cpu` | `auto` | Policy inference device. |
| `--jump-threshold FLOAT` | binary argmax | Pass a validation-selected jump threshold to every live attempt. |
| `--move-w-threshold FLOAT` | binary argmax | Pass a forward action threshold to every live attempt. |
| `--mouse-decode argmax\|hierarchical\|expected` | `argmax` | Pass the selected binned mouse decoder to every live attempt. |
| `--mouse-move-threshold FLOAT` | `0.5` | Pass the zero-bin gate threshold when using hierarchical decoding. |
| `--mouse-max-abs N` | none | Pass the experimental mouse-delta cap to every live attempt. |
| `--port N` | `8020` | Portal 2 netconsole port. |
| `--fps FLOAT` | `24` | Observation/input/capture rate. |
| `--model-fps FLOAT` | same as `--fps` | Forward the optional lower decision rate to each attempt. |
| `--width N`, `--height N` | `1920`, `1080` | Screen/video size. |
| `--status-every SECONDS` | `1` | Status printing interval passed to each run. |
| `--telemetry-hz FLOAT` | `15` | Desktop/camera sampling target (1–20 Hz). |
| `--mouse-preflight` / `--no-mouse-preflight` | on | Check both mouse directions before every attempt and reload the map. Automatically skipped for dry-run. Failure stops the sequence even with `--continue-on-error`. |
| `--hyprland-focus-guard` | off | Forward the temporary hover-focus guard to every attempt. Guard failure always stops the sequence. |
| `--hyprland-confine-pointer` | off | Forward temporary game-window confinement to each attempt. Implies focus guard; requires live mouse preflight. |
| `--hyprland-instance VALUE` | `auto` | Hyprland instance signature for focus handling. |
| `--no-video` | off | Keep JSONL diagnostics but omit MP4 videos. |
| `--no-launch` | off | Require an already-running game. |
| `--keep-focused` / `--no-keep-focused` | on | Prepare the game and restore focus/input through the active compositor. Disabling requires `--no-mouse-preflight` unless dry-run. |
| `--dry-run` | off | Predict without applying controls; still loads maps and records attempts. |
| `--verbose` | off | Print periodic live-runner status. |
| `--continue-on-error` | off | Try later jobs after a runner process fails; the sequence still exits nonzero. |
| `--persistent-mouse` | off | Run attempts in one Python process, sharing one virtual mouse until the sequence ends. Checkpoints/capture/preflight still reset per attempt. |
| `--plan-only` | off | Show the job order without creating files or launching the game. |

Every job gets a separate `attempt_*.jsonl` and, unless `--no-video` is used, MP4. `sequence.jsonl` in the timestamped folder records each job's checkpoint, map, return code, stop reason, and paths. A completed sequence also writes `benchmark_summary.json` with per-model, per-map success rates. `goal_reached` and `episode_failed` require chamber event signals; `time_limit` means no terminal event was received before the local deadline. Escape or Ctrl+C cancels the remaining jobs. The sequence stops on a process error unless `--continue-on-error` is set; mouse-preflight failures always stop it. Attempt logs use `action` for the limited action request, `action_applied` for successful submission, and `raw_action` for the unchanged policy output; `mouse_limited` records whether the cap changed that tick.

## Benchmark reports

See [the benchmark workflow](BENCHMARKING.md) for complete commands and how to keep evaluation recordings outside the training cache.

`.venv/bin/python -m scripts.benchmarking.benchmark_expert --checkpoint PATH` scores validation expert frames named by the checkpoint's training split. `--cache-dir PATH` selects a cache, `--map NAME` limits maps, `--subset all` scores every episode in a separate evaluation cache, `--final-frames N` changes the final-frame segment, and `--output-dir PATH` chooses where `summary.json` and `action_comparison.csv` are written. `--mouse-decode` and `--mouse-move-threshold` select and record an opt-in binned mouse decoder; argmax remains the default. The default output is a timestamped folder under `model_attempts/benchmarks/`.

`.venv/bin/python benchmark_sequence.py PATH` summarizes a `run_model_sequence.py` directory or its `sequence.jsonl`. It writes `benchmark_summary.json` beside the manifest by default; `--output PATH` changes the report path.

`.venv/bin/python -m scripts.benchmarking.benchmark_jump PATH/TO/action_comparison.csv` sweeps jump thresholds on an expert-frame comparison CSV and writes per-map and overall precision/recall to `jump_thresholds.json`. Repeat `--threshold FLOAT` to use custom thresholds.

`.venv/bin/python -m scripts.analysis.analyze_mouse_rollout PATH/TO/attempt.jsonl --wall-window START:END` reports bin entropy, peak gap, opposing-direction peaks, and jump rates for manually annotated wall-facing seconds of a binned live attempt. Repeat `--wall-window` for separate sections.

`.venv/bin/python -m scripts.analysis.analyze_mouse_validation PATH/TO/action_comparison.csv --wall-ranges PATH/TO/wall_ranges.csv` measures those mouse-bin statistics and jump false positives on annotated expert validation frames. The annotation CSV needs `episode,start_frame,end_frame` columns with inclusive frame ranges. `--jump-threshold` selects a calibrated threshold for the error comparison.

`.venv/bin/python record_recovery.py --map NAME --source-attempt PATH/TO/attempt.jsonl` records a human recovery from the current Portal 2 position without reloading the chamber. It saves under `episodes/recovery/goal_reached` on success. Esc pauses/resumes; after the resume press, recovery capture waits three seconds for the Portal 2 menu to disappear, writing no frames or actions during that wait. K ends the session and saves a partial attempt under `interrupted`. In a supervised session (`--session-controls`), R rejects the partial correction, saves it under `episodes/recovery/discarded/` for review rather than training, and restarts that chamber's model attempt. At handoff, the direct XWayland path recenters the pointer and reacquires input; the Gamescope path briefly switches to an empty Hyprland workspace and back. Keep the mouse still until the focus prompt, then sweep it toward the other monitor and back to test confinement; in automatic-focus mode return the camera near its starting angle before the wait ends. The runner checks camera response before recording and, in automatic-focus mode, checks Hyprland cursor position/focus during the sweep. A weak mouse response triggers one capture retry. If the cursor escapes, focus is lost, or the camera ends up far from its starting angle, the session retries the same chamber without saving a correction. Manual-focus mode allows re-alignment at the operator's pace while still checking that physical mouse motion turns the camera before starting the clip. If the chamber finishes before recording starts, the session also retries that chamber without a correction. With `--keep-focused`, `--focus-delay` must be at least two seconds. `--max-seconds`, `--focus-delay`, `--episodes-root`, `--port`, `--fps`, `--output`, and `--mouse-device` adjust capture settings.

`run_recovery_session.py` runs repeated model attempts on training chambers only. During a model attempt, **P** stops the policy and starts `record_recovery.py` without reloading the chamber. **R** restarts the current chamber from a fresh model attempt, **K** stops the session, and a model time limit also retries the same chamber. If the model finishes before takeover, the same chamber is reloaded for another model attempt; only a successful human correction advances to the next chamber and counts toward the target. An incomplete correction stops the session. The model-attempt MP4 ends at handoff; the recovery MP4 and actions CSV are separate and start only after the focus wait. `--no-model-video` omits only the model-attempt MP4 while still saving real recovery clips, for comparing video-encoding effects on handoff. Use `--map` repeatedly to select a rotation, `--target-corrections` to set the success goal, and `--max-model-attempts` to bound retries as well as new chambers. The `[1/100]` prefix is the current model attempt out of that maximum, including retries; `(0/5 corrections)` is successful human corrections out of the target. `--model-seconds` is the model's normal code time limit (60 seconds by default), independent of the chamber timer. `--recovery-seconds` defaults to `0`, so human correction has no local timer. `--session-root` and `--episodes-root` control the separate model-log and correction directories. P must be unbound in Portal 2; the runner temporarily unbinds R and restores its prior binding when each model or correction phase ends. The session uses the opt-in `run_imitation.py --recovery-handoff --disable-chamber-timeout` and `record_recovery.py --keep-focused --disable-chamber-timeout --session-controls`; the updated installed VScript must acknowledge suppression before control begins. `record_recovery.py --result-file PATH` writes a machine-readable outcome for the session runner.

If the automatic focus check prevents a useful recovery, add `--manual-focus` to `run_recovery_session.py`. After the first P handoff, check the mouse and re-align the stuck-state view yourself. Press P again when ready; only then does the separate recovery MP4/CSV start. This mode skips the automatic pointer and camera-angle reset checks, but still rejects clearly ineffective physical mouse movement and checks that the chamber is active. R retries the same chamber and K ends the session. P must be unbound in Portal 2.

Add `--test-mode` to exercise chamber loading, policy control, P handoff, focus checks, R/K controls, and goal detection without saving any model MP4 or recovery MP4/CSV. It still uses live screen capture for inference and keeps JSONL diagnostics under `model_attempts/recovery_tests/` by default; no episode directory is created. Combine it with `--manual-focus` to test the manual handoff and press P a second time to begin the no-save recovery phase. A test-mode goal counts toward that test session's `--target-corrections`, but creates no training clip.

Every supervised handoff now writes `handoff_diagnostics.jsonl` beside its `recovery_result.json`. It samples cumulative physical mouse movement without consuming training input, the game's camera angles, and Hyprland cursor/focus during the pre-recording wait. A substantial left/right physical sweep with almost no corresponding camera yaw causes one recapture attempt and then a same-chamber retry, without saving a recovery clip. Review these diagnostics when an early takeover works but a wall-stuck takeover does not. Gamescope workspace refresh was live-verified on 2026-10-13; see [`handoff.md`](../archive/session_reports/handoff.md) for the dated pilot evidence.

When Portal 2 is launched inside fullscreen Gamescope with `--force-grab-cursor`, the runner recognizes a `gamescope` window titled `PORTAL 2 - ...` and focuses that exact window. The direct XWayland path still uses an XTEST click; the Gamescope handoff briefly switches to an empty workspace and back to refresh its intermittent mouse grab, then verifies the original game window is focused. The Gamescope path uses no synthetic click or host pointer warp. This happens before recovery recording starts and is also used for a weak-input retry. The workspace refresh passed a live no-save test and a real saved pilot on 2026-10-13. See [`handoff.md`](../archive/session_reports/handoff.md) for the dated pilot path.

## Matched turn-onset comparison

`scripts/experiments/run_turn_onset_comparison.py` is plan-only by default; `--execute` runs two
matched arms from the pinned clean source. The only factor is the proactive
frame pool (whole usable episode versus reviewed approach/onset window).

| Option | Default / limits |
|---|---|
| `--protocol` | `data/annotations/turn_onset_comparison_v1.json` |
| `--output` | `models/imitation/checkpoints/runs/turn_onset_comparison_v1`; must not exist. |
| `--steps` | `1500` per arm, positive and at most 1500. |
| `--learning-rate` | `5e-5`, positive finite and at most 5e-5. |
| `--seed` | `0`, bounded nonnegative integer. |
| `--time-budget-seconds` | `1080`, positive finite and at most 1080. |
| `--device` | `cuda`, no fallback; `cpu` for synthetic tests. |
| `--base-cache` / `--recovery-cache` / `--proactive-cache` | Existing frozen cache roots under `data/datasets/`. |
| `--assessment-cache` | `model_attempts/recovery_assessment_20261101/cache`; diagnostics only. |

Batch size/composition are fixed at 5 base / 2 static-recovery / 1 proactive. Both arm
endpoints require a complete paired report; no automatic promotion or resume.
See the [runbook](../TRAINING_RUNBOOK.md#prepared-turn-onset-comparison--2026-11-03)
for 12–18 minute estimate, 20-minute outer limit, clean split, evaluation and
publication requirements. There is no `--source` override: the experiment uses
its pinned balanced checkpoint to preserve the development holdout.

For sustained recovery scoring and the additional 22/9/6 development split, see
`scripts/benchmarking/benchmark_recovery_transfer.py --help` and the
[recovery transfer protocol](../archive/navigation/RECOVERY_TRANSFER_PROTOCOL_2026_11_03.md).
This scorer runs offline only; `--validate-only` checks the pinned source and
partitions without loading a policy. Scoring arbitrary checkpoints explicitly
reports recorded recovery-validation exposure. Reports refuse existing output
and stay outside data caches. Histories (`--history normal` / `--history repeated`)
are reported separately; default is normal, batch 32, CUDA with no fallback.

## Stationary-replay candidate

`.venv/bin/python -m scripts.experiments.run_stationary_replay` validates and prints a single-candidate
plan; `--execute` enables the fixed-budget fine-tune and full before/after
evaluation. Batches are fixed at two stationary TRAIN starts plus six regular
frames. Assessment data never enters gradients or checkpoint selection.

| Option | Default / limits |
|---|---|
| `--execute` | Off; no training without it. |
| `--source` | `models/imitation/checkpoints/runs/recovery_history_probe_v1/endpoint.pt` |
| `--output` | `models/imitation/checkpoints/runs/v5_stationary_replay_v1`; existing output refused. |
| `--steps` | `2000`, positive and at most 2000. |
| `--learning-rate` | `5e-5`, positive finite and at most 5e-5. |
| `--seed` | `0`, nonnegative and below 2**63−2. |
| `--time-budget-seconds` | `720`, positive finite and at most 720. |
| `--device` | `cuda`, no fallback; `cpu` for synthetic checks. |
| `--split-manifest` | `data/splits/frozen_v3.json`; source/frozen membership must match. |
| `--base-cache` | `data/datasets/cached_frames` |
| `--recovery-cache` | `data/datasets/recovery_cached_frames` |
| `--proactive-cache` | `data/datasets/proactive_turn_cached_frames` |
| `--assessment-cache` | `model_attempts/recovery_assessment_20261101/cache`; exactly six disjoint episodes, evaluation only. |

Outputs are `report.json` and, only after complete fixed-endpoint evaluation,
`candidate.pt` plus its sidecar. A partial `pending.pt` is not a completed
candidate. See the [runbook](../TRAINING_RUNBOOK.md#prepared-stationary-replay-candidate--2026-11-02)
for the 6–10 minute estimate, 14-minute outer limit, regression screen, cache
fingerprint limitations and explicit no-promotion policy.

## Recovery-fit diagnostic

`.venv/bin/python -m scripts.experiments.run_recovery_fit_probe` plans an intentional memorization
check on 31 frozen recovery TRAIN starts. No assessment/validation data is
loaded. `--execute` enables 400 fresh-optimizer updates on repeated-current RGB;
only before/after JSON scores are saved, not a checkpoint.

| Option | Default / limits |
|---|---|
| `--execute` | Off; plan only unless explicitly enabled. |
| `--source` | `models/imitation/checkpoints/runs/recovery_history_probe_v1/endpoint.pt` |
| `--output` | `model_attempts/diagnostics/recovery_fit_probe_v1`; existing output refused. |
| `--recovery-cache` | `data/datasets/recovery_cached_frames`; must match 31 frozen TRAIN episodes. |
| `--split-manifest` | `data/splits/frozen_v3.json`; must match source. |
| `--steps` / `--batch-size` | `400` / `8`, positive and at most these defaults. |
| `--learning-rate` / `--seed` | `5e-5` (positive finite, at most 5e-5) / `0` (nonnegative). |
| `--time-budget-seconds` | `240`, positive finite and at most 240. |
| `--device` | `cuda`, no CPU fallback; `cpu` supported for synthetic checks. |

See the [runbook](../TRAINING_RUNBOOK.md#recovery-fit-sanity-check--2026-11-02)
for the 1–3 minute estimate, outer 5-minute limit, class-based scoring and limits
of training-set fit as evidence of navigation.

## Recovery history probe

`.venv/bin/python -m scripts.experiments.run_recovery_history_probe` validates the existing completed
control and prints a single-arm plan; training requires `--execute`. It uses the
same parent, sample order and 1,000-update budget as that control, with current
RGB repeated across four history slots on selected recovery draws only.

| Option | Default / behavior |
|---|---|
| `--execute` | Off; explicitly enables the new arm. |
| `--reference` | `models/imitation/checkpoints/runs/recovery_onset_probe_v1/report.json`; requires a completed compatible pair. |
| `--output` | `models/imitation/checkpoints/runs/recovery_history_probe_v1`; existing output refused. |
| `--split-manifest` | `data/splits/frozen_v3.json`; must match reference. |
| `--repeat-probability` | `0.5`; finite in `(0, 1]`, recovery samples only. |
| `--time-budget-seconds` | `600`; positive and at most 600, shared preparation/train/eval budget. |
| `--device` | `cuda` (no fallback); `cpu` also supported for synthetic checks. |

See the [runbook](../TRAINING_RUNBOOK.md#recovery-history-probe--2026-11-02)
for runtime estimate, the outer 12-minute service limit, reuse limitations and
completion criteria. Assessment clips never enter training; no model is promoted.

## Shell, Fish, and direct diagnostics

Recording CSVs now include additive frame receive-time and input-snapshot
diagnostics; policy JSONL ticks include frame IDs, reuse/skips and inference/
action receive ages. No new flags or freshness gates are added. See the
[history/timing audit](../archive/timing_and_input/HISTORY_TIMING_AUDIT_2026_11_02.md) for field meaning and
the isolated 20-second user-run calibration command.

| Command | Options/defaults |
|---|---|
| `./install_dependencies.sh` | Installs/updates `.venv` and Python requirements. `--system` installs `wf-recorder` if missing, `--permissions` configures input/uinput access, `--all` does both, and `-h`/`--help` prints usage. Without the flags, it may prompt interactively for missing system setup. |
| `./check_dependencies.sh` | No flags. Reports environment and hardware setup. |
| `./hammerpp-home.sh` | No flags. Opens Hammer++ from the workstation Steam path; set `SHIONN_HAMMER_DIR` to a different Portal 2 `bin` directory if needed. |
| `./run_model.sh --checkpoint PATH [options]` | Shared Bash launcher for `run_imitation.py`: starts `dataset_test1` with video and status output. Other runner defaults apply, including automatic Wayland output detection. Checks that the selected checkpoint exists before touching the game. |
| `./run_model.fish --checkpoint PATH [options]` | Fish entry point that forwards to the shared Bash launcher. |
| `./run_model_ssh.sh --checkpoint PATH [options]` | SSH entry point that forwards to the shared launcher with `--no-launch` and `--keep-focused`. |
| `.venv/bin/python recorder.py` | No flags. Low-level recorder that listens for game events without loading/resetting the chamber. |
| `.venv/bin/python wrapper.py` | No flags. Manual preview-map and jump smoke test. |

### Manual hardware diagnostics

These commands operate on the real screen or input devices. Run them only in
the intended Wayland/game session; they are not automated tests.

| Command | Effect |
|---|---|
| `.venv/bin/python -m scripts.diagnostics.input_movement` | Waits three seconds, then presses and releases `W` through a virtual keyboard. |
| `.venv/bin/python -m scripts.diagnostics.input_mouselook` | Waits three seconds, then sends a short relative mouse movement. |
| `.venv/bin/python -m scripts.diagnostics.capture_bytes` | Reads five seconds of raw `wf-recorder` bytes from `DP-1` at 1280×720/20 FPS. |
| `.venv/bin/python -m scripts.diagnostics.capture_motion` | Captures two Wayland frames and reports visual change. |

Automated tests run with
`.venv/bin/python -m unittest discover -s tests -p 'test_*.py'`.


## `run_expert_replay.py`

`--episode PATH` selects a reviewed fresh oracle source. Default operation validates
files and prints commands without touching the game. `--execute` runs raw replay,
then binned replay only if raw reaches the goal. `--recording-root PATH` changes
the dedicated diagnostic output root. These outcomes are not model scores or
expert training targets. See [protocol and interpretation](../archive/timing_and_input/EXPERT_ACTION_REPLAY_2026_11_12.md).
