# SHIONN Recorder

Record human Portal 2 demonstrations at 24 Hz, review them locally, and export
validated video and actions. The Linux CLI comes with the SHIONN event scripts
and a registry of compatible chambers. Supply BSP files from your own authorized
copy of the maps.

## Quick start

1. Install Python 3.10 or newer, pipx, FFmpeg with the libx264 encoder and
   ffprobe, and wf-recorder for a compatible Wayland compositor. Run from your
   normal desktop account. Install this directory or the wheel:

   ```sh
   pipx install .
   shionn-recorder --version
   ```

2. In Steam, add `-netconport 8020` to the Portal 2 launch options. Start the
   game yourself. Use the standard WASD, Space, E and mouse bindings. Set crouch
   to left Ctrl or C. Keep the game on the selected capture output.
3. Run setup. The optional display probe receives a frame in memory. On a
   multimonitor Wayland system, find the output using `wf-recorder -L` and pass
   its name with `--output`. Setup can discover standard Steam installations,
   additional Steam libraries, and Flatpak Steam. Use the global `--portal2 PATH`
   before the subcommand when needed.

   ```sh
   shionn-recorder setup --save --probe-display
   shionn-recorder chambers verify shionn_cube_button_v1
   ```

4. If the puzzle chamber is missing, place your authorized
   `shionn_cube_button_v1.bsp` in `PATH_TO_ASSETS/maps/`. Check the plan before
   confirming the write. The installer can supply the required
   `shionn_puzzle.nut` from the package.

   ```sh
   shionn-recorder chambers install shionn_cube_button_v1 --source PATH_TO_ASSETS
   shionn-recorder chambers verify shionn_cube_button_v1
   ```

5. With Portal 2 open, start the recorder and focus the game during the
   countdown. Leave the cube on the button and reach the exit. Use K or Ctrl+C
   to cancel. An Escape pause ends the strict capture.

   ```sh
   shionn-recorder record puzzle --map shionn_cube_button_v1 --duration 60 \
     --width 1280 --height 720
   ```

6. Use the episode path printed by the recorder. Open the generated HTML
   report in a local browser and scrub the video to inspect the action row
   for that frame. A failed validation blocks export.

   ```sh
   shionn-recorder validate PATH_TO_EPISODE
   shionn-recorder validate-session PATH_TO_SESSION
   shionn-recorder review PATH_TO_EPISODE --output review.html
   shionn-recorder export PATH_TO_EPISODE ./exported-episode
   ```

## Chamber assets

`shionn-recorder chambers list` includes tasks, installed paths, events, source
availability, durations and accepted hashes. The pinned inventory covers
`dataset_test1` through `dataset_test12`, `goal_choice_v1`, and
`shionn_cube_button_v1`. The hashes and event hooks were inspected on the
development workstation. `dataset_test13` is an authoring example with no
available BSP or source in the inspected inventory. Map files and Valve game
content are user-supplied. The bundled instrumentation scripts are part of the
GPL-licensed SHIONN source.

`chambers install --all --source PATH_TO_ASSETS` selects the pinned maps.
`setup --source PATH_TO_ASSETS` instead offers only available assets that need
installation. Scripts normally come from the package. To supply a compatible
script revision with a known hash, put it at its game-relative path under the
source directory. `chambers check` shows missing, unpinned, mismatched, and
verified assets. `chambers verify ID` exits unsuccessfully for an unverified
asset. The game content directory's `.shionn-recorder-assets.json` records
checked hashes and backups. `chambers remove ID` confirms before removing
unchanged managed BSPs or restoring their backups. Shared scripts are retained
because a map outside the managed inventory can reference them.

For a map you rebuilt from an authorized VMF, use Portal 2's authoring tools
where available. Place the VMF under the game's SDK map directory so Hammer can
resolve stock instances. The logic script must load the registry's scripts in
order. Confirm the start trigger calls `SignalChamberReady()`, the exit calls
`SignalGoalReached()`, and the timer calls `SignalTimeout()`. For goal and
puzzle maps, also add the corresponding waypoint or cube and floor button
calls. Run VBSP, VVIS and VRAD through Hammer's Run Map dialog, with game launch
disabled. Stage the resulting BSP under `maps/`, compute its SHA-256, and pass
`--pins pins.json` to installation. The file is a JSON object such as
`{"maps/shionn_cube_button_v1.bsp": "<64-character SHA-256>"}`. Pins verify
integrity for a build you trust. The installer also inspects entity hooks.
Test the chamber's triggers and mechanics in Portal 2 before collecting data.

## Recording tasks

- `record demonstration --map dataset_test1` captures a full navigation attempt.
  `record demonstration --map shionn_cube_button_v1` also captures puzzle events.
- `record recovery --map dataset_test1` reloads the chamber and requires the
  script to acknowledge that its map timer is suspended. Move to a difficult
  state, then press physical P to collect the correction. K cancels during setup.
- `record goal --map goal_choice_v1 --goal A` ends at the first waypoint and
  records whether it matches the requested goal. B is also supported.
- `record puzzle --map shionn_cube_button_v1` records pickup, activation,
  release, exit and failure signals for review. A valid timed-out attempt is
  labeled as such. A successful puzzle requires a recorded use action and
  pickup followed by button activation sustained through the finish signal.

Recordings default to `$XDG_DATA_HOME/shionn-recorder/sessions`, with
`~/.local/share` as the fallback for the data directory. Each invocation uses
its own session. Use `--sessions-root` to select another location.
Add `--input-timing` to retain the bounded evdev event and snapshot trace for
diagnosis. The trace contains raw input timing, so close other applications
before using it and review it before sharing.

A registered pose can be used with any supported task:

```sh
shionn-recorder starts register --map dataset_test1 --id pre-turn \
  --position 128 64 32 --angles 0 90 0 --description "Example pose"
shionn-recorder starts list
shionn-recorder record recovery --map dataset_test1 --start pre-turn
```

Replace the example coordinates with your own verified pose. The recorder
reloads the map, applies the pose through the local console, checks two stable
pose readings against the registered tolerances, and restores the initial
`sv_cheats` value. Omitting `--start` uses the map's normal spawn.

## Validation and export contract

The copied recorder retains SHIONN's original `actions.csv` columns and
H.264 `video.mp4`. CSV row `i` labels video frame `i` with zero frame shift.
Each row contains a snapshot of held keys and within-tick presses and the
mouse deltas accumulated since the previous reset. Frame receipt and input
snapshot brackets use the host monotonic clock. Receipt time marks a complete
raw frame in Python. It cannot establish compositor exposure time or identify
a duplicate generated upstream by a capture backend. The default latest-frame
sampling matches the original recorder. `--camera-sampling ordered` enables its
existing short-buffer mode and records that choice in metadata.

Strict validation checks decoded frame count, 24 Hz video rate, contiguous
IDs, input state values, discarded input, capture freshness and cadence, session
provenance, checksums, episode boundaries and chamber event sequence. Invalid
attempts are stored under `invalid/`. Interrupted processes may leave
unpublished files under `.in_progress/`. Historical SHIONN captures can be
opened for review and inspected against the frame/action checks, with missing
standalone provenance reported. Strict export requires that provenance.

Export creates a new directory with `manifest.json` in format
`shionn_recorder_export_v1`, `validation.json`, and an episode subdirectory
with byte-preserved video, CSV, metadata and events. The manifest covers their
SHA-256 digests and states label offset and input ownership. When present, the
optional timing trace is also preserved. Engine events, pose checks and input
diagnostics remain sidecars. Review and export leave training approval false.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Wayland backend cannot open the capture output | Run in the desktop session and check `WAYLAND_DISPLAY` and `wf-recorder -L`. wf-recorder requires compositor screencopy support. Keep the game visible and select the gameplay monitor explicitly when needed. |
| Wayland compositor lacks screencopy | If you already have an authorized PipeWire video node, use `--backend pipewire --pipewire-node ID`. Install GStreamer, its PipeWire, base video and file-descriptor sink plugins. An external session or portal client must keep the authorized stream open. |
| Native X11 or XWayland | Use `--backend x11 --display DISPLAY_VALUE` with FFmpeg x11grab. Native Wayland windows can be invisible to XWayland grabs. Use the setup display probe to check transport. Inspect the resulting video to check that the game was visible. |
| No physical keyboard or mouse | Check desktop user read access to the relevant `/dev/input/event*` nodes. Use `--keyboard-device` and `--mouse-device` with event paths or names. Ask your system administrator for narrowly scoped access. Device access exposes keystrokes. |
| Netconsole or map readiness times out | Check Steam launch options, relaunch Portal 2 manually, and verify the installed BSP and VScript revisions. The TCP check establishes connectivity. Recording also requires the requested map-load acknowledgment and chamber-ready signal. |
| Strict capture rejected | Review the reason and the action timeline. Confirm focus, capture output and pointer selection. Try 1280×720 if encoding falls behind. The desktop capture does not enforce game focus and evdev sees physical events sent to other applications. |

Linux is the target. Wayland, PipeWire and X11 require a live desktop check on
the target machine, and Windows compatibility has not been tested. Automated
tests use synthetic video and mocked game and device interfaces. Run them from
the source directory with `PYTHONPATH=src python -m unittest discover -s tests -v`.
