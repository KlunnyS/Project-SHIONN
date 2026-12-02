# Portable recorder installation (Linux)

This bundle installs the SHIONN recorder, its pinned VScript files, and five
custom chamber BSPs (`shionn_cube_layout_dev01`–`dev04` and
`shionn_cube_button_v1`). It does **not** contain Portal 2, Steam, system
libraries, or Valve game content. Install Portal 2 through Steam on the target
machine first. The target is a logged-in Linux desktop session; the recorder
has not been verified on Windows.

## 1. Install system dependencies

Use the package manager for your distribution. On Debian or Ubuntu:

```sh
sudo apt update
sudo apt install python3 python3-venv pipx python3-dev build-essential \
  ffmpeg wf-recorder
pipx ensurepath
```

On Arch Linux:

```sh
sudo pacman -Syu python python-pipx base-devel ffmpeg wf-recorder
pipx ensurepath
```

`ffmpeg` must include the `libx264` encoder; `ffprobe` is provided by the
FFmpeg package. `wf-recorder` is used on Wayland. On X11/XWayland, FFmpeg's
`x11grab` backend is available; native Wayland windows may not be visible to
it. PipeWire capture requires the corresponding GStreamer PipeWire, video and
file-descriptor sink plugins, plus an already authorized PipeWire stream.
Log out and back in if your shell does not find `pipx` after `ensurepath`.

## 2. Unpack and verify the release

Extract `shionn-recorder-portable-0.2.0.zip`, then from the extracted directory
run:

```sh
sha256sum -c SHA256SUMS
```

The command should report `OK` for every listed file. Install the included
wheel in an isolated pipx environment:

```sh
pipx install ./shionn_recorder-0.2.0-py3-none-any.whl
shionn-recorder --version
```

The release README and GPL license are included beside the wheel. Keep the
archive or extracted directory; it is also the offline install source.

## 3. Prepare Portal 2

In Steam, open Portal 2 **Properties → General → Launch Options** and add:

```text
-netconport 8020
```

Launch Portal 2 from Steam and leave it running in the desktop session. The
recorder does not launch or terminate the game. It uses Portal 2's local
netconsole to load a map and receive chamber events. Run the recorder as your
normal desktop user, never with `sudo`.

Find the game installation if it is not detected automatically:

```sh
shionn-recorder setup
```

For a nonstandard installation, specify it before the subcommand:

```sh
shionn-recorder --portal2 "/path/to/Portal 2" setup --save --probe-display
```

`--portal2` should point at the Portal 2 game directory (the directory
containing `portal2/`). Select the capture output reported by setup. On
Wayland, list outputs with `wf-recorder -L` and pass the chosen output to
recording as `--output OUTPUT_NAME` when needed.

## 4. Install and verify the bundled chambers

This writes the included maps and scripts into the Portal 2 game directory.
The installer prints its plan, verifies pinned SHA-256 values, and asks before
overwriting files; it preserves backups. Review the plan before confirming.

```sh
shionn-recorder chambers install \
  shionn_cube_layout_dev01 shionn_cube_layout_dev02 \
  shionn_cube_layout_dev03 shionn_cube_layout_dev04 \
  shionn_cube_button_v1

shionn-recorder chambers verify \
  shionn_cube_layout_dev01 shionn_cube_layout_dev02 \
  shionn_cube_layout_dev03 shionn_cube_layout_dev04 \
  shionn_cube_button_v1
```

The command discovers a normal Steam installation. If yours is elsewhere,
place `--portal2 "/path/to/Portal 2"` before `chambers` in both commands.
Verification should report the bundled BSP and required VScript files as
verified. Resolve any missing or mismatched asset before recording.

## 5. Check input and capture access

The recorder needs permission to read a physical keyboard and mouse through
`/dev/input/event*`, and a working desktop capture backend. Check setup output
as your normal user:

```sh
shionn-recorder setup --probe-display
```

If no input device is detected, inspect the device list and use
`--keyboard-device` / `--mouse-device` with the appropriate event path or
device name. Ask the machine administrator for a narrowly scoped udev/group
rule if access is needed; do not make input nodes world-readable. Input access
can observe keystrokes, so close unrelated applications during collection.

## 6. Record the recovery assignment

This assignment uses four maps in one physical sitting, so use one unique
session ID for all four commands. A later sitting must use a new ID. The
commands below are written for **fish**; they record one bounded, human-driven
attempt per map. `--skill-focus` is only a collection-intent tag. It does not
label individual frames, make an episode valid, or approve it for training.

```fish
set recordings_root "$HOME/shionn-recorder-data/sessions"
set session_id human-skills-2026-12-recovery-s01
set maps shionn_cube_layout_dev01 shionn_cube_layout_dev02 shionn_cube_layout_dev03 shionn_cube_layout_dev04

mkdir -p $recordings_root
for map in $maps
    printf 'Record a recovery example on %s\n' $map
    shionn-recorder record puzzle --map $map --duration 120 \
        --camera-sampling ordered \
        --collection-session-id $session_id \
        --skill-focus interaction_recovery \
        --sessions-root $recordings_root
    or break
end

shionn-recorder validate-session "$recordings_root/$session_id"
```

During each attempt, demonstrate an actual failed interaction and correction:

- **Dev01 or dev02, pickup correction:** aim or approach so the first `E`
  press visibly fails to attach the cube; change aim or position, retry, and
  visibly pick it up. Continue carrying if convenient.
- **Dev03 or dev04, placement correction:** carry the cube to the button and
  make a visibly unsuccessful placement (the button stays inactive); retrieve
  or re-grasp it, realign, and place it so the button visibly activates.
- Keep several seconds of footage before and after the failed attempt and
  correction. Do not manufacture a failure that risks losing the cube or
  falling into a pit. If the intended behavior did not occur, say so during
  review rather than describing it as recovery.

If the recorder stops on capture error or interruption, inspect the printed
episode path. Failed attempts are retained under `invalid/` and are useful
only after video review; do not delete them before review. A complete session
validation checks structural integrity, not whether the requested behavior is
visually present. Review each episode and retain genuinely useful ordinary
pickup/carry/placement examples separately from true failure-and-correction
examples. Export reviewed episodes individually if needed:

```sh
shionn-recorder review PATH_TO_EPISODE --output review.html
shionn-recorder export PATH_TO_EPISODE ./exported-episode
```

Training membership and approval are handled separately from recording and
export. Keep the original raw session unchanged and share the session folder
using your project's approved transfer method.

## Troubleshooting

- **Port 8020 is unavailable:** confirm Portal 2 is running and the Steam
  launch option is present; restart Portal 2 after changing it.
- **Map load/event timeout:** rerun `chambers verify` and check for mismatched
  assets; make sure the game is at a state where the requested map can load.
- **Wayland capture fails:** check `WAYLAND_DISPLAY`, run `wf-recorder -L`,
  choose the game monitor with `--output`, and ensure the compositor allows
  screencopy.
- **Input access denied:** use a narrowly scoped administrator-managed rule;
  do not run the recorder with `sudo`.
- **Capture gaps or stale frames:** select the monitor showing the game, close
  heavy applications, and lower capture size with `--width 1280 --height 720`.

For supported commands, run `shionn-recorder --help` or
`shionn-recorder COMMAND --help`.
