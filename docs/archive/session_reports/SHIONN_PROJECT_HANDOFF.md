# SHIONN project handoff

Target 2027-03-01 for a reproducible autonomous cube pickup, button placement and exit inside Portal 2. See [delivery plan](../previous_roadmaps/MARCH_2027_PLAN.md) and [collection plan](../previous_roadmaps/DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md) for the acceptance gate and operator commands.

| Subsystem | Current evidence |
|---|---|
| Control and recording | Desktop capture, recorded key/mouse labels including E, reset and terminal detection are implemented. Historical runs used netconsole for key actions and virtual mouse movement. The runner now offers opt-in uinput for both, with mocked-device coverage and live verification pending. Successful raw expert replay confirms a route can be reproduced. This is an input transport check. |
| Feedforward imitation | Stacked images and residual CNN with binned action heads are available. Deployed checkpoint is `models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt`. The late screen showed deployed and onset policies each succeeding on test12 and timing out on test1 and test11. The earlier matched comparison was 5/5 each on test12 and 0/5 each on test1. |
| Recurrent imitation | GRU loading, sequence training and benchmarking exist. Ordered GRU failed its development gate and temporal-readout GRU failed the horizontal steering guard. Live improvement is unverified. |
| Puzzle progress | An experimental GRU checkpoint can predict pickup, carry and exit phases and condition action logits on those predictions. The CPU inference smoke test uses synthetic frames. The trainer accepts reviewed phase boundaries and can initialize the CNN from the deployed checkpoint. Training on real captures and live gameplay remain pending. |
| Visual goals | Persistent image target embedding, goal dataset and training code exist. Earlier exposed A/B and interior clips exist under `model_attempts/goal_navigation_pending`. No completed new clean triplet or trained visual-goal run was identified in the inspected output locations. |
| Data | Cached frame datasets and frozen manifests v1–v3 exist. Use manifest membership for existing supervised comparisons. New puzzle data requires a separately reviewed split. |
| RL | No PPO or Stable Baselines implementation identified in Python sources. Netconsole reset and rewards are reusable groundwork. |
| Maps and assessment | Navigation maps, waypoint chamber and automation have live evidence. Current cycle adds puzzle milestone events and offline scoring. The capture review command locates candidate milestone frames from recorder metadata and action timestamps. Live integration and autonomous interaction remain unverified. |

CPU is a Ryzen 7 5800X with 31 GiB RAM visible. This environment exposes no NVIDIA device and `nvidia-smi` cannot reach the driver. Measure throughput on the user’s training host before reserving GPU time.

Use the [November 18–20 screen](CLOSED_LOOP_HANDOFF_2026_11_18.md), [GRU comparison](../navigation/TEMPORAL_READOUT_COMPARISON.md), [visual goal implementation](../../architecture/VISUAL_GOAL_IMPLEMENTATION_2026_11_15.md), and [training runbook](../../TRAINING_RUNBOOK.md) for experiment details. Timing and replay work is provisionally closed. Offset zero remains the compatibility default. Prior worktree changes are in place.

The installed cube-button chamber passed the first human capture pilot at
1280×720 and 24 FPS. Episode `episode_20261121_115321_627814` in
`model_attempts/puzzle_pilot.YfjkM5/goal_reached` has 365 decoded video frames
and 365 action rows. Pickup and sustained activation events preceded exit.
Video shows the cube moving into the held pose at frame 236, remaining held
after button activation, and released before the player turns to the exit.
For phase review, use visible release rather than button activation as the
carry-to-exit boundary. This pilot is exposed development evidence.
The next desktop task is the baseline neural policy attempt and then
additional reviewed collection informed by its first failure.

The first 720p baseline ran 1,413 ticks, with 125 forward commands and no
turn or use commands. Mouse preflight passed and the runner reported zero
focus losses and injection failures. Video shows forward motion into the
closed exit followed by a stationary view. No puzzle milestone fired.
Prioritize clearing the opening turn toward the cube and include distinct
approach angles in the next full demonstrations.

The two-epoch matched puzzle pair ran 74 updates per model. On the held-out
expert footage the phase GRU turned in the expert direction on both clips
and the plain GRU did so on one. Neither decoded use on those clips.
Live attempts under `model_attempts/puzzle_live.*` both held W for all 1,435
action ticks with zero mouse motion or use. Both passed mouse preflight with
zero focus losses and injection failures. Video shows the cube visible to
the left early, then both policies stopping against the closed exit.
The phase model's offline directional gain did not transfer to live play.
Collect correction trajectories from the straight-ahead approach before
the cube leaves view and from the closed-door failure pose.

Both correction clips in `model_attempts/puzzle_correction.Ti017Z` completed
with valid milestone metadata. The second shows the closed-door failure view,
then a successful turn back toward the cube. It includes a drop and re-pickup,
so the current monotonic phase label would mislabel part of the recovery.

Pause bulk route collection. The next experiment uses existing video from
the opening, failure views and corrections to test direct cube localization
from pixels. Measure visible target bearing and absent-target false positives
on a separate session. If localization passes, test a visual feedback
controller on cube approach from spawn and the closed door. Keep it labeled
as a chamber-specific baseline while evaluating learned progress and skills.

The initial screenshot-only cube localizer uses three training-session crops
and multiscale template matching. Replay its offline screen with
`.venv/bin/python -m scripts.diagnostics.probe_cube_localizer`. At threshold
0.75 it localized 2/11 visible cube bearings within 10 pixels at 320×180
and returned no detections on 6 sampled closed-door views. One visible
frame produced a match on the wrong side. Every sampled spawn view missed.
Keep this as an exploratory baseline. Reliable far-cube detection is the
dependency for closed-loop approach.

A 640×360 learned cube heatmap passed 6/6 sampled spawn and 7/7 distant
bearings. The targeted hard-negative follow-up removed the closed-door
false alarms on four sampled frames, but still missed the bearing gate
at 16/18 overall and produced one open-exit false alarm. No approach
controller was connected. See [the detector pilot](../../experiments/cube_detection/README.md)
for the annotation split, failures and updated gate.
