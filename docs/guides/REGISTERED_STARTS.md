# Registered interior starts

The restore helper was implemented 2026-11-15. On 2026-11-24, the imitation
runner's existing cube-door-start hook was connected through
`scripts/diagnostics/run_registered_start_teacher.py`; at that time, the
adapter did not modify the runner or start helper. The shared runner now has
an opt-in pickup-area calibration argument (default 900), and the adapter now
verifies the complete pinned runtime manifest. A live restore of `cube_closed_door_v2` on
`shionn_cube_button_v1` passed two-sample verification and a bounded approach
probe passed mouse/focus/input checks. The probe stopped at
`pickup_alignment_candidate`; it does not validate pickup, alternate headings,
or puzzle completion. Original commands retain doorway/current-state behavior.

## Contract

`record_recovery.py --registered-start NAME` implies --load-map. It loads the
specified map through the existing bounded chamber-ready handshake, releases
policy-held actions, restores setpos/setang and verifies two fresh pose samples.
It then prepares input/camera monitoring and waits for the user. Immediately
before test monitoring or episode writing it verifies again, and discards pending
preparation input. Failed verification raises an error and writes a failed result
without starting a video/CSV episode. Existing capture invalidation remains active.

Configuration schema is shionn_registered_starts_v1. The initial entry in
`configs/registered_starts_v1.json` is goal_choice_interior_01, map goal_choice_v1,
position [320,26.443790,64.031250], angles [0.001461,90,0]. These values came from
the user's screenshot/getpos; actual restoration still requires supervised check.
A/B must use this same entry/configuration and the same capture/control settings.

Fresh getpos replies are bracketed by unique whole-line markers with a two-second
per-query limit and bounded 64-KiB buffer. Echoed/stale/partial/ambiguous responses
cannot authorize recording. Position tolerance is Euclidean distance ≤1 engine
unit; wrapped per-axis camera tolerance ≤0.5°. Two readings separated by 0.1s
must move ≤0.25 units. This is a stability proxy, not measured engine velocity.
Restoration uses at most two attempts, then fails. Every query is bounded; worst
case setup may take tens of seconds, so the existing 60-second chamber timer still
matters. No timeout suppression or expansion is automatic.

The precise development mechanism is setpos/setang, using sv_cheats temporarily.
The existing cvar setting must be readable before positioning; its original value
is restored in finally and read back. If restoration cannot be verified, recording
is refused; the error may require checking the cvar manually. No keyboard movement
sequence or guessed spatial offset is used. The player should leave all movement
controls untouched during positioning and verification; release_policy_actions
cannot forcibly release physically held keys.

Metadata records start identity, config SHA-256/path, requested pose, tolerances,
two measured restore samples, attempt count and final pre-recording verification.
All pose telemetry is setup/evaluator-only and never an input to the visual policy.
New start records should include `map_bsp_sha256`, the SHA-256 of the installed
map used to validate the pose. The dataset recorder rejects a pinned record
when its supplied `--map-file` hash differs; the frozen-teacher adapter does
the same when `--map-bsp` is supplied and requires that argument for pinned
records. `record_recovery.py` checks the same pin whenever `--map-file` is
supplied and requires it for pinned records. Legacy unpinned starts remain
pending and their capture metadata marks the BSP pin as `unbound` when a BSP
fingerprint is recorded. The paired-capture review also compares the recorded
map hash against the start pin when one is present. The paired collection
registrar's `register` action now requires the installed `--map-file` and
writes its hash into newly created start records; those records still require
live pose, accessibility, and collision validation.
The helper is reusable by later benchmarks/reset adapters, but is not automatically
wired into run_model_sequence or PPO. Map/object/door state and actual velocity
are not certified by pose alone; map reload plus chamber validation remain required.
No candidate/training membership is approved by a successful start check.

## Human dataset recorder

`record_dataset.py` also accepts `--registered-start ID --start-config PATH`.
Use one map per invocation, supply the actual installed `--map-file`, and enable
`--ordered-camera-frames`. The recorder loads the map, watches setup events,
releases policy-held actions, restores and verifies the pose twice, discards
setup input, rejects puzzle/terminal events or active controls during setup, and
verifies the pose again immediately before capture. It records the registry and
BSP hashes, a configuration fingerprint, a command-session ID, and
`training_approved=false`. Named-start recordings stay outside `episodes/`,
`data/datasets/`, and `models/`; the default root is
`model_attempts/human_registered_start_pending/`.

Use `--setup-check-seconds N` (1–30) for one diagnostic-only capture after a
registered start restores. It exits after that capture and tags it
`dataset_role=diagnostic_only`, `training_approved=false`; the default output is
`model_attempts/registered_start_validation/`. This capture can check camera/action
alignment and recording initialization, but does not prove that the cube and
button are reachable or that the pose is collision-safe.

The 2026-11-28 setup check on the current installed
`shionn_cube_button_v1.bsp` (SHA-256
`d60fee0165612e5d38d10e06430e591aaa4fcbfe13c014a5ca72da5e724f7360`) refused
the pending `cube_closed_door_v2` pose. It requested Z `64.03125`; Portal 2
reported Z `84.51265` at the same X/Y, outside the 1-unit position tolerance.
No episode was started. Treat the earlier frozen-runner restore as historical
evidence, not current validation for the dataset recorder and installed BSP.
Register and validate a fresh visible safe pose before issuing varied-start
recording commands.

### Current pending candidate: `cube_closed_door_floor_z100_v4`

The 2026-11-29 setup-only run `registered_start_candidate_v7` entered only
`shionn_cube_button_v1` and attempted the BSP-pinned `cube_closed_door_floor_z84_v3`
pose. The requested X/Y were reproduced, but the fresh pose reply was
`[320.0, 697.778564, 100.61068]` with angles `[0.147804, 89.981651, 0.0]`;
the requested Z was `84.51265`, so position error was 16.098 units and setup
was refused before recording. A new pending candidate copies that observed
pose in `configs/cube_approach_starts_v4.json`; its source fingerprint is
`d39efd7ce27a9f3af8ee8fbb071c18c5676bb8dca61cf2c6f3c1b7dcc5df8c1c`.

The one follow-up setup check, `registered_start_candidate_v8`, timed out before
either fresh getpos marker appeared. It started no episode. Its cleanup sidecar
records all input-release commands accepted, the virtual mouse closed, and a
Source `Dropped KlunnyS from server` acknowledgement. Do not run another pose
probe until the intermittent fresh-getpos query failure is understood. Keep
both candidate records pending; neither establishes collision clearance,
target accessibility, or repeatability. `eval01` remains held out.

Run artifacts are under `model_attempts/registered_start_candidate_v7/` and
`model_attempts/registered_start_candidate_v8/`. The v7 disconnect lacked a
Source acknowledgement on the first attempt; after a supervisor retry, a
focused screenshot visibly confirmed the main menu and that Portal 2 remained
running. See `cleanup-recovery.json` and its pinned screenshot in the v7 folder.

## Frozen-teacher runner adapter

Use the adapter to route the runner's existing `--cube-door-start` lookup
to a selected versioned start record. It verifies the preserved historical teacher
reference plus the current pinned execution manifest, which includes
`run_imitation.py`, `registered_starts.py`, `gameplay_cleanup.py`, and the adapter
itself. The 35-file manifest recorded for named-start run v17 is
`68b7e70cf1c080484fad49696ad29da0c4e11edd48bdc6f24021812480a686d1`.
After the explicit registered-start pickup gate was added, the current
35-file execution manifest is
`5533a836ad2486104e19259531b1c12cfeacc68d20fcd7eb239119fac8807dcf`.
Abbreviated long options are disabled so runner `--map` is not consumed as
`--map-bsp`. The adapter records the selected start/configuration and optional
installed-BSP path/hash in the normal attempt JSONL. Supply `--map-bsp` for a comparable map fingerprint;
without it, the log records `map_bsp_hash_status=not_supplied`. The adapter does
not make a pending start eligible for collection.

The adapter rejects autonomous pickup from a registered start by default.
This opt-in is currently restricted to `shionn_cube_button_v1`. For a bounded
development check, add `--allow-development-pickup` and provide
`--cube-sustained --cube-pickup-aim --cube-close-in
--cube-autonomous-pickup`, a cube detector, and an explicit `--max-seconds`
limit no greater than 45 seconds. Also provide the installed `--map-bsp`; it
must match the selected start's hash pin. The adapter then passes a private
runner opt-in and logs it in attempt metadata. Placement, staged contact,
target-loss probes, and exit verification are rejected in this mode. The
registered start remains pending until its setup, collision clearance, and
interaction reachability are independently verified. The frozen original-spawn
pickup behavior and historical teacher reference remain unchanged.

Example for the current `cube_floor_y697_yaw270_v7` development candidate:

```bash
.venv/bin/python -m scripts.diagnostics.run_registered_start_teacher \
  --start-config configs/cube_approach_starts_v8.json \
  --registered-start cube_floor_y697_yaw270_v7 \
  --map-bsp "/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/maps/shionn_cube_button_v1.bsp" \
  --map shionn_cube_button_v1 --no-launch \
  --allow-development-pickup \
  --checkpoint docs/local/puzzle-first-completion-k3mUjQ/pilot.pt --device cpu \
  --cube-approach docs/local/puzzle-first-completion-k3mUjQ/pilot.pt \
  --cube-sustained --cube-pickup-aim --cube-close-in \
  --cube-autonomous-pickup --cube-carry --max-seconds 20 \
  --virtual-policy-input --keep-focused --mouse-preflight \
  --hyprland-focus-guard --hyprland-confine-pointer \
  --record-video --log-actions \
  --recording-dir model_attempts/named_start_pickup_baseline \
  --log-file model_attempts/named_start_pickup_baseline/attempt.jsonl \
  --output DP-1
```

For the matched baseline, use the same command and start but omit
`--cube-visual-memory`; for the memory-aware attempt add that flag. Run one
attempt at a time so each cleanup and menu return is verified before reset.

```bash
.venv/bin/python -m scripts.diagnostics.run_registered_start_teacher \
  --start-config configs/cube_approach_starts_v1.json \
  --registered-start cube_closed_door_v2 \
  --map-bsp "/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/maps/shionn_cube_button_v1.bsp" \
  --map shionn_cube_button_v1 --no-launch \
  --cube-approach docs/local/puzzle-first-completion-k3mUjQ/pilot.pt \
  --cube-sustained --virtual-policy-input --keep-focused --mouse-preflight \
  --hyprland-focus-guard --hyprland-confine-pointer --max-seconds 10 \
  --record-video --log-actions \
  --recording-dir model_attempts/registered_start_probe_v1 \
  --log-file model_attempts/registered_start_probe_v1/attempt.jsonl
```

The 2026-11-24 run restored `[320.0, 697.778564, 64.03125]`, yaw `90°`, with
two stable samples under configuration SHA-256
`2e122cadf02e146bea3e1ce170230c81fe94ecc6845abf1f5f58777ec2661be0`. Its 133
action ticks scored as a valid approach-stage failure with no pickup. The log and
video are in `model_attempts/registered_start_probe_v1/`; the run folder carries
the frozen bundle manifest for scorer audit. Verbose status printing is omitted:
the frozen runner's status line assumes both horizontal and vertical mouse keys,
while this approach checkpoint emits only `mouse_dx`, and `--verbose` can stop
the probe with `KeyError: 'mouse_dy'`.

A restore-only-in-purpose one-second guarded probe then verified the same floor
position at yaw `0°`, using the development-pending record
`cube_closed_door_v2_yaw0` in `configs/cube_approach_starts_v2.json`. It recorded
two stable pose samples and passed input/focus checks (24 bounded policy ticks,
no pickup). The configuration SHA-256 is
`db9aa53844541d6ea969119963a17654153697ea0566102162d74af73a7fb4ad`; the log and
video are in `model_attempts/registered_start_probe_v2/`. This verifies a second
camera heading at one known-safe player position; it does not establish
multi-position coverage or eligibility for dataset collection.
The saved attempt metadata does not include an installed-BSP hash. Therefore
the Nov. 24 restore cannot establish that the pose was checked against the BSP
used on Nov. 28, and the difference between the two measured Z values remains
unexplained. Treat the earlier restore only as historical evidence.

## First user-run A command

Portal 2 must already be running with netconsole and healthy desktop capture.
Run from the active Wayland desktop terminal. The recorder loads the map itself.

```bash
.venv/bin/python record_recovery.py \
  --map goal_choice_v1 \
  --registered-start goal_choice_interior_01 \
  --requested-waypoint A \
  --manual-focus --session-controls \
  --max-seconds 20 --output DP-1 \
  --episodes-root model_attempts/goal_navigation_pending/interior_01/waypoint_A \
  --result-file model_attempts/goal_navigation_pending/interior_01/waypoint_A/result.json
```

Wait for the restored-start message. Return focus to the game without changing
camera or position. Press P when prompted; wait for STARTING RECORDING, then walk
to A (RIGHT floor button) without pressing it. Correct region entry stops recording.
If verification fails, do not manually compensate during the run: inspect the
error and retry from a fresh invocation after correcting the actual fault.
Keep this first new-start pair development_pending for protocol review.

## B command, after A review

```bash
.venv/bin/python record_recovery.py \
  --map goal_choice_v1 \
  --registered-start goal_choice_interior_01 \
  --requested-waypoint B \
  --manual-focus --session-controls \
  --max-seconds 20 --output DP-1 \
  --episodes-root model_attempts/goal_navigation_pending/interior_01/waypoint_B \
  --result-file model_attempts/goal_navigation_pending/interior_01/waypoint_B/result.json
```

Walk to B (LEFT cube) without pickup. Do not use K to finalize success; K interrupts
and invalidates a clip. Wrong waypoint/final exit remains a distinct failure.

## Register another start

1. Choose an unused start ID and safe stationary position in the desired chamber.
2. Read getpos yourself, save the screenshot and source/provenance. Use actual
   setpos/setang values; coordinates are setup evidence, never visual labels.
3. Copy the config to a NEW versioned filename, preserving historical config bytes.
   The paired collection registrar's `register` action requires the actual
   installed `--map-file` and pins its hash alongside the unique ID, map, pose
   and provenance. A generated record remains pending until live
   restore/accessibility checks pass.
4. Use --start-config PATH --registered-start ID with the appropriate --map.
   Map mismatch, missing/duplicate IDs and nonfinite coordinates are rejected.
5. Hand-check the first restored view, collision safety and unchanged object state.
   Compare metadata/config fingerprints for A/B and review before approving any split.

Existing default-spawn commands still work by omitting --registered-start. Random
start generators may select a registered entry later, but must log the realized
configuration and satisfy the same checks. No randomization is implemented here.

## Validation

Focused offline tests cover named configs/CLI defaults, map mismatch,
nonfinite coordinates, fresh chunked marker replies, timeout/command failure,
tolerance/wrapped angles, two-sample stability, successful retry and cleanup,
bounded failure, metadata/waypoint integration and final-pose failure refusal.
The human dataset integration also has focused tests for setup-event rejection,
setup-input flushing, provenance checks and diagnostic-only capture behavior.
The current installed map's dataset-recorder validation failed closed on the Z
mismatch above; no successful smoke capture or varied-start record is proven.

### Live startup settling correction — 2026-11-15

User's first attempt failed with 47.294-unit/0.522-degree error, while subsequent
manual getpos showed the exact requested position and 0.372-degree yaw error.
This is consistent with transient positioning/load settling, though intermediate
pose telemetry was not logged. Verification now polls within its original
two-second deadline for two consecutive in-tolerance stable samples. It does not
relax spatial/angular limits or extend episode timeouts. Persistent mismatch still
fails and now includes measured XYZ/angles. Thirteen focused tests pass, including
transient mismatch followed by stable success and persistent instability rejection.
