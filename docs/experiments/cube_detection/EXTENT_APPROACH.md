# Cube extent revision and guarded approach

The controlled CPU run kept the 640×360 input, focal and hard-negative losses,
seed 0, threshold 0.50 and 360 updates. Eight training frames gained estimated
cube bounds in a separate annotation manifest. Those bounds supervise a
small apparent-width head and replace the original point with the box center
on those eight training rows. The original 26 evaluation frames, roles and
center labels were kept unchanged. A separate challenge adds two partial
placed-cube views and nine confusing open-exit negatives from the same
evaluation sessions. These are additional views of known sessions.

## Side-by-side replay

| Measure | Prior detector | Extent detector |
|---|---:|---:|
| Visible recall | 18/18 | 18/18 |
| Bearing within 16 px | 16/18 | 16/18 |
| Spawn bearing | 6/6 | 6/6 |
| Distant bearing | 7/7 | 7/7 |
| Close approach bearing | 3/4 | 3/4 |
| Absent false positives | 1/8 | 0/8 |
| Median bearing error | 1.33 px | 1.33 px |
| CPU inference median / p95 | 6.76 / 7.81 ms | 6.58 / 7.06 ms |
| Extra open-exit false positives | 5/9 | 2/9 |
| Extra partial-view recall | 0/2 | 0/2 |

The same two original close-range views remained outside tolerance. Frame
205 of `121012_109358` contains a held cube whose predicted bearing missed
by 28 px with the revision. Open-exit frames 300 of that clip and 235 of
`120646_300691` were false detections on the challenge. The width head
estimated about 15–17% of screen width at spawn and about 10–12% on sampled
approach images. That contradicts the use of estimated width as a reliable
close-range cue.

The original checkpoint remains in `/tmp/shionn-cube-heatmap.NyeUwq/run`.
The extent checkpoint and per-frame comparison with checkpoint hash
fingerprints are under `/tmp/shionn-cube-extent.JtaM4c`. Neither checkpoint
has been promoted. Reproduce training with a fresh output directory:

```sh
.venv/bin/python -m scripts.diagnostics.train_cube_heatmap --extent --steps 360 \
    --annotations docs/experiments/cube_detection/extent_annotations.json \
    --output /tmp/shionn-cube-extent-repeat
```

## Approach protocol prepared for a passing detector

The existing runner can load the screenshot-only controller through
`--cube-approach`. It requires focus guarding, mouse preflight, uinput,
video, JSONL, 24 Hz control and a maximum 15-second run. The controller turns
before advancing, requires three consistent detections, and stops on the
first confidence loss or inconsistent jump after acquisition. A bounded
search rotates in place. A separate budget limits forward updates. Stale
capture, focus loss and input submission failure release held actions.
The current tentative close cue is logged as an uncalibrated stop, not a
success. The candidate misses the 90% bearing gate and has an unreliable
close cue. Hold live trials until the close cue and bearing error are resolved.

The closed-door start is recorded in `configs/cube_approach_starts_v1.json`
from the phase GRU's last pose. Only the setup runner reads and restores
that pose. It checks placement before control. Live restore has yet to be
verified. The controller receives screenshots only.

Once cleared, run this in Fish with Portal 2 already open. Use the validated
extent checkpoint as `$detector`. Repeat a fresh run with
`--cube-door-start` appended for the closed-door condition.

```fish
set run (mktemp -d model_attempts/cube_approach.XXXXXX)
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
    --cube-approach "$detector" --virtual-policy-input --keep-focused \
    --mouse-preflight --hyprland-focus-guard --output DP-1 \
    --width 1280 --height 720 --max-seconds 15 --record-video \
    --recording-dir "$run" --log-file "$run/attempt.jsonl"
```

Score five valid attempts per start. From logs and video, record time to
first confirmed cube detection, first turn direction, losses, collisions,
stalls, and the reason and time of the final stop. After the attempt, a
stationary manual use probe can verify pickup range. Keep that probe outside
the autonomous log. An attempt succeeds when the controller stops within
range with the cube aligned and the probe succeeds. Retain infrastructure
failures separately. Advance to pickup work after at least 4/5 successes
per start, then proceed to carry, placement and visual activation.

## Limited live steering screen

The full pickup-range trial above stays gated. A separate guarded mode can
test whether steering improves the cube bearing after SHIONN moves its own
camera. Keep the same detector threshold of 0.50. After three consistent
detections, require a target-guided turn before allowing a single forward
pulse. A search turn does not count. Stop at 12 forward updates (about
half a second at 24 Hz), on lost confidence, or if alignment is lost during
the pulse. The width output remains diagnostic for this mode. An initially
centered detection stops without moving. There is no automatic use or fire.

Offline playback of the guarded mode started with the correct left turn
at spawn. Two closed-door clips produced an in-place search and zero
forward commands. The two known open-exit false positive sequences
initially caused one and seven forward ticks. With the target-guided turn
requirement, both produced zero forward ticks. On three held-out expert approaches replayed from frame 48,
the first target-guided turn was left in all three and the controller emitted
12, 3 and 12 forward ticks within the reviewed windows. Playback offers evidence
about these specific failure sequences. It cannot establish feedback or
collision behavior after the policy moves the camera.

Run one attempt per start in Fish with Portal 2 open:

```fish
set detector /tmp/shionn-cube-extent.JtaM4c/run/pilot.pt
for start in spawn door
    set -l pose
    if test "$start" = door
        set pose --cube-door-start
    end
    set run (mktemp -d "model_attempts/cube_guarded.$start.XXXXXX")
    echo "$run"
    .venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
        --cube-approach "$detector" --cube-guarded-pulse $pose \
        --virtual-policy-input --keep-focused --mouse-preflight \
        --hyprland-focus-guard --output DP-1 --width 1280 --height 720 \
        --max-seconds 15 --record-video --recording-dir "$run" \
        --log-file "$run/attempt.jsonl"
    or break
end
```

Keep hands off while the runner has control. Report both output folders.
Use video and JSONL to score the first target-guided turn, change in cube
bearing, pulse duration, and stop reason. The door run must rotate in place
before any accepted detection. Treat a focus, capture or pose verification
failure as an invalid attempt. If either run advances toward a false
target or holds forward after target loss, stop the live screen. A correct
turn and bounded forward pulse toward the real cube support further
approach testing. Pickup-range validation remains a separate milestone.

## First live setup results

Both attempts passed mouse preflight, but neither reached action submission.
Spawn stopped at the first action freshness check. The closed-door restore
logged `setpos into world` followed by out-of-tolerance position samples.
The runner now warms the detector and video encoder before active control
and logs one video preroll frame. The 100 ms action freshness gate is intact.
The door retry selects `cube_closed_door_v2`, a recorded pose roughly 61
units short of the original contact point. Repeat the same two-start command.
The alternative pose still requires live verification before input.

Spawn retry `cube_guarded.spawn.IcluIM` produced 26 applied ticks with
preflight passed and zero focus losses or reported injection failures.
Video confirms the cube stayed visible as the camera turned left. Horizontal
center error fell from 9.375% of screen width to 5.0% before forward motion.
Yaw moved from 90.0° to 97.06°. Eleven forward updates were followed by an
empty action and `bearing_changed_during_pulse` at tick 26. The latest pose
sample before cleanup had moved about 62 units from spawn. This is a valid
guarded turning result from spawn. Pickup range and the revised door pose
remain unverified.

Door retry `cube_guarded.door.DmWCjG` verified the v2 pose and passed input
preflight. The cube was outside the view. The exit sign caused a false
lock at scores 0.514–0.519 and three right-turn commands. The controller
stopped on confidence loss at tick 6 and issued zero forward updates.
Guarded acquisition now requires a score of 0.55 before the first lock.
The offline detector cutoff and acquired-target loss cutoff remain 0.50.
This is a targeted runtime safeguard from the exposed failure, and live
door reacquisition is still unverified.

Door retry `cube_guarded.door.vQZWXH` verified the pose and passed preflight
with zero reported focus losses or injection failures. The controller searched
in place for 55 updates and acquired the visible cube at the far left.
Video confirms that the target moved toward screen center. At lock, x was
0.056; during forward it reached 0.456. The runner submitted five forward
updates across the pulse window and stopped on `bearing_changed_during_pulse`
at tick 98. Final sampled yaw was -125.11°. This is one valid guarded run
from each pose. Neither run establishes pickup range.

## Sustained approach pilot

Use the existing extent checkpoint with `--cube-sustained`. This mode
repeats up to eight forward updates and then three no-movement updates,
using fresh screenshots to correct bearing. It releases forward immediately
when the target drops or jumps, then searches in place for at most eight
updates per recovery, with at most two recoveries. A forward budget of
144 ticks, a 25-second wall-clock cap, and a visual stall stop remain active.
Stall evidence comes from image change in two successive complete pulses.
The original guarded mode remains available.

Three centered detections with at least 400 connected blue pixels near the
detected cube stop with `pickup_alignment_candidate`. The apparent-width
head does not authorize motion or set the stopping point in this mode.
A paired offline screen ran the controller on seven human trajectories.
It selected five stop candidates, 2–21 frames before the first successful
use onset, and did not select one on two clips. On a stationary closed-door
negative it exhausted search with zero forward updates. These are replayed
observations. They do not show policy-caused motion or verified range.

Run one pilot from each start in Fish. Open Portal 2 first and keep hands
off during control.

```fish
set detector /tmp/shionn-cube-extent.JtaM4c/run/pilot.pt
for start in spawn door
    set -l pose
    if test "$start" = door
        set pose --cube-door-start
    end
    set run (mktemp -d "model_attempts/cube_sustained.$start.XXXXXX")
    echo "$run"
    .venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
        --cube-approach "$detector" --cube-sustained --cube-pickup-aim $pose \
        --virtual-policy-input --keep-focused --mouse-preflight \
        --hyprland-focus-guard --hyprland-confine-pointer --output DP-1 --width 1280 --height 720 \
        --max-seconds 25 --record-video --recording-dir "$run" \
        --log-file "$run/attempt.jsonl"
    or break
    read -P 'Candidate stop? Probe with E in Portal 2, then enter lifted, no_lift, or no_probe: ' probe
    or break
    printf '%s\n' "$probe" > "$run/manual_pickup_probe.txt"
end
```

After a `pickup_probe_ready` stop and input release, leave the view and position
unchanged and press E once as the independent pickup probe. Report whether
the cube visibly lifts. If the policy stopped on another reason, preserve
the run and report that outcome. Submit both folders. Score time to first
target-guided turn, first and final bearing, repeated forward steps, image
progress, evaluator pose change, losses/recoveries and stop reason. Report a
pickup-range success only when the stationary use probe succeeds. Keep the
probe outside the autonomous control window. Repeat trials only after
reviewing this initial pair.

A follow-up replay used the footage from the two successful guarded runs,
both stationary closed-door clips, and the two known open-exit false-positive
sequences. The sustained controller issued 8 and 6 forward updates on the
spawn and door guarded footage respectively. It issued zero forward updates
on all four cube-absent clips. The largest ring area in the guarded footage
was 45 pixels from spawn and 358 from the door. Neither reached the 400-pixel
stop cue. These checks support running the first pilot with the current
limits. They establish no pickup outcome because action commands were only
computed against recorded frames.


In the first live pair, spawn `OPIX28` issued 46 forward updates and
moved about 433 game units before the visual stop. The cube is clearly
visible low in the final view. The stationary use outcome was not captured.
Door `ktgoyu` reacquired the cube, then yaw stopped changing after tick
75. The pointer left the game window despite continued host mouse
submissions. It issued zero forward updates and ended at the time limit.
Retry the door with pointer confinement. The controller now also checks
for visible turning progress and stops after 12 ineffective turn
updates. Replaying the two videos with this guard preserves the spawn
candidate stop and ends the door replay at frame 88 with zero advances.


The spawn terminal frame has the cube well below the crosshair. The optional
`--cube-pickup-aim` stage releases movement on the same proximity cue, waits
for motion to settle, and uses screenshot bearing on both axes. It emits
mouse deltas only. It stops after three centered observations, on detection
loss, or after a 36-frame budget. A static replay of the recorded terminal
view issued downward mouse input and reached the aim budget with zero
forward or use commands. The stationary manual use probe still establishes
whether the final pose is in range.

A synthetic feedback check used the real spawn terminal screenshot and
translated it in response to the emitted yaw and pitch commands. With
three assumed mouse-to-image gains, the controller reached
`pickup_probe_ready` in 20–29 observations. Each run stopped with the
cube within 1.9% horizontally and 2.2% vertically of screen center and
issued zero forward or use commands. This checks feedback sign and
bounded behavior. Image translation approximates camera motion and does
not verify Portal input response, camera perspective, or pickup range.

The confined-pointer door run `EXPOpf` advanced for 15 updates and stopped
on `pickup_probe_ready` at tick 165. Its final reported detection was at
x=0.488, y=0.533. Preflight passed and no focus losses, cursor exits or input
submission failures were recorded. The operator's stationary E probe was
`no_lift`. This run demonstrates camera alignment and approach movement,
with pickup range still unverified. The runner now prints a prominent
stop reason and probe instruction after releasing control.

The final spawn aiming run `Lx9ewe` stopped at screen x=0.481, y=0.478.
The operator reported `no_lift` and that the cube was still too far away.
The approach cue therefore stops too early to establish interaction range.
The optional `--cube-close-in` extension adds up to three centered
six-update forward pulses with settling and visual reconfirmation between
them. It never issues use. The next stationary E check measures whether
the extra approach was enough.

The spawn close-in run `GVMVUj` moved about 501 game units before stopping.
It completed six close-in forward updates, then stopped on
`pickup_aim_lost_target`. Preflight passed with no focus losses, cursor exits,
or injection failures. The operator reported that the stationary manual E
probe lifted the cube. This is one demonstrated autonomous arrival within
pickup range from spawn. It did not pass the controller's own probe-ready
criterion. Autonomous pickup and pickup range from the closed-door start
remain unverified.

## Autonomous pickup pilot

This is a separate opt-in run from the original spawn. Keep the existing
approach and manual probe commands for comparison. The successful manual
probe followed the first close-in burst. The last observed pose was yaw
117.7° and pitch 38.5°. The final frame still shows the cube across the
crosshair, although the detector peak jumps from x=0.488, y=0.667 to
x=0.556, y=0.444. Confidence stays near 0.58. This is an unstable
bearing, with evidence consistent with a face switch. The frame supplies
no evidence that the cube disappeared or that model scale alone caused
the jump.

The pickup pilot requires prior visual close-in motion and four successive
close views of a large blue component in the central screenshot. It
releases steering and movement while checking those views and emits at
most one E action. No E retry is sent if verification is uncertain, since
a second press could drop an already held cube. The screenshot-only
confirmation looks for a persistent green-white pickup effect near the
gun above the pre-use baseline. It emits no input while checking and
reports uncertainty if the cue fails to persist in the 30-frame window.
The visual cue can miss early held frames. Verify the lift on video and
cross-check the evaluator's pickup event separately.

Run in Fish with Portal 2 open:

```fish
set run (mktemp -d model_attempts/cube_pickup.spawn.XXXXXX)
echo "$run"
.venv/bin/python run_imitation.py --no-launch --map shionn_cube_button_v1 \
    --cube-approach /tmp/shionn-cube-extent.JtaM4c/run/pilot.pt \
    --cube-sustained --cube-pickup-aim --cube-close-in --cube-autonomous-pickup \
    --virtual-policy-input --keep-focused --mouse-preflight \
    --hyprland-focus-guard --hyprland-confine-pointer --output DP-1 \
    --width 1280 --height 720 --max-seconds 25 --record-video \
    --recording-dir "$run" --log-file "$run/attempt.jsonl"
```

Keep all controls untouched, including after the stop. A valid pickup
requires an applied policy use, a lift on video, a logged cube pickup event,
and logged visual confirmation observations. If the visual classifier
disagrees, retain that separately. Repeat the same command in a new folder
only after reviewing the first successful run. Subsequent carry work uses
the existing visual skill state machine, an offline red floor-button
candidate, and verified held/activation views before enabling live release.

Offline replay emitted one use request on the verified-range spawn
recording at frame 190, and zero on both recorded no-lift endpoints.
Actions were evaluated against recorded frames and did not affect those
frames. The carry glow rule fired 6–13 frames after first use in all six
reviewed human demonstrations from the two sessions. Its baseline was
the image at the logged use onset. This does not isolate the cue from
coincident camera or lighting changes in the human clips. The live trial
keeps the view stationary after use and logs all post-use scores.

The first live autonomous pickup, `cube_pickup.spawn.uuiIhK`, applied
one use at tick 141. The evaluator logged `cube_picked_up` at tick 142 and
the video shows the cube lift with the carry effect. Preflight passed
with no focus losses, cursor exits or injection failures. Visual
confirmation was attempted and ended uncertain. Widening the glow crop
toward the bottom edge makes the revised cue confirm on replay seven
frames after use. It still confirms in all six previously reviewed
human sequences. The adjusted confirmation awaits the repeat live run.

Repeat `cube_pickup.spawn.nPFIS6` applied one use at tick 138. The evaluator
logged pickup at tick 139. Video independently shows the lift and carry
effect. At tick 150 the screenshot-only check confirmed pickup after three
matching glow observations, 12 updates after use. Preflight passed with zero
reported focus losses, cursor exits or input failures. Both spawn trials
lifted the cube. The revised visual check was live-tested on the repeat.
