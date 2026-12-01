# March 2027 delivery plan

Planning baseline 2026-11-21. Internal freeze 2027-03-01. The submission target is feasible if the chamber and capture pilot arrive in late November and isolated pickup and placement pass in December. The current checkpoint evidence does not establish either interaction or a reliable way to recover off route. GPU access and desktop test availability must be confirmed.

## November 21 replan after live trials

The deployed policy and both pilot GRUs walked into the closed exit. The
phase GRU improved turn direction on recorded expert views and issued zero
turns live. Put the [cube perception pilot](../../experiments/cube_detection/README.md)
on the critical path and defer another full-route cloning run.

| Target | Required evidence |
|---|---|
| Late November | Pass a session-separated cube bearing and false-positive screen, with special attention to spawn and the closed exit. |
| Early December | Verify isolated approach from spawn and the closed-door pose with bounded lost-target behavior. |
| Late December | Verify isolated pickup, carry, and placement. Add visual button confirmation and record failures by skill. |
| January | Integrate learned visual progress and validated skills. Seek the first entire visual-only run. |
| February | Replicate across starts and freeze an untouched assessment batch. |
| March 1 | Freeze the submission candidate and execute the 4-of-5 full-puzzle gate. |

## Architecture

Use a shared pretrained residual visual encoder with learned recurrent goal progress over full episodes. Train progress supervision from visible clips around pickup, placement and door opening. The predicted progress selects a learned embedding or learned skill head for approach and pickup, carry and placement, and exit. Keep camera and keyboard output on the existing live control path. Condition movement on visual features and on the persistent internal goal. Train the controller on whole-episode examples and phase-balanced transition windows, including failed approaches and corrective demonstrations. Train with predicted progress and check for premature transitions in live runs. The evaluator can generate labels from engine events and receives the logs independently of inference.

The fallback is a chamber-specific residual behavior-cloning policy with short frame history and a matched corrective dataset, adding a small recurrent action readout only if it clears the existing steering gate. Switch if learned progress repeatedly moves to the wrong stage and the direct policy completes more full puzzle runs under matched starts and compute. If both reach the cube but miss use, add target approach and use-transition data before changing backbones. The visual-goal crop path is an option if the pretrained features support target discrimination on paired examples. Preserve production mouse bins and compare an alternative only if held-out near-object aiming shows a consistent quantization failure. Initialized PPO with shaped pickup, placement and exit rewards is a later option after reliable unattended resets and demonstrated interaction under BC. Desktop gameplay at 24 Hz caps real-time transitions near 86,000 per hour before reload overhead. Sparse exit-only training and a new simulator or world model carry substantial schedule risk. Smaller frozen-backbone pilot runs reduce memory use on an 8 GB GPU.

## Minimal chamber and gate

Build `shionn_cube_button_v1` in Puzzle Maker. Use one well-lit room, one accessible marked weighted cube, one cube-only floor button and one door wired directly to that button. Put cube and button at different visible bearings and the exit behind the locked door. Use visible floor texture and lighting to distinguish approach areas. Avoid jumps, hazards, portals and extra objects. Place the finish trigger beyond the door. Check on reload that the cube is loose, the door is shut and the goal cannot be reached without the cube. Start with one reproducible spawn and mark two unobstructed alternate positions for later evaluation. Register alternate starts for reset only.

Install the event script using the [chamber authoring procedure](../../guides/CHAMBER_AUTHORING.md). Add these Hammer output rows with target `shionn_event_script`, input `RunScriptCode`, zero delay and repeat enabled. The installed Portal 2 FGD defines these entity outputs.

| Source | Output | Parameter |
|---|---|---|
| `prop_weighted_cube` | `OnPlayerPickup` | `SignalCubePickedUp()` |
| `prop_floor_cube_button` | `OnPressed` | `SignalButtonActivated()` |
| `prop_floor_cube_button` | `OnUnPressed` | `SignalButtonReleased()` |

The installed `goal_choice_v1` map has a standard cube and a regular floor button. Its room can serve as an authoring starting point. Save a fresh VMF, replace the floor button with the cube-only variant and explicitly wire the exit door. Use existing ready and exit events. Confirm the installed map's outputs against a human run and a negative control. The offline scorer verifies ordering and a still-active button at exit. Video and run configuration establish actual gameplay, policy-only control and absence of engine-state inputs. The scored accepted target is at least 4 of 5 valid untouched policy attempts from a documented spawn, each within 60 seconds. Retain all valid failures and record infrastructure-invalid attempts with reasons. Freeze map and checkpoint hashes, commands, videos, and per-attempt outcomes before reporting. Extra starts and a small layout variation are stretch evaluations.

### Generate the draft chamber

The existing room has a cube at the left bearing, a button at the right bearing
and an instrumented finish brush beyond the exit. Generate a separate VMF from
the installed user-authored source:

```sh
game_dir='/mnt/game-main/SteamLibrary/steamapps/common/Portal 2'
draft_dir=$(mktemp -d)
.venv/bin/python -m scripts.preparation.prepare_cube_button_map \
  "$game_dir/sdk_content/maps/goal_choice_v1.vmf" \
  "$draft_dir/shionn_cube_button_v1.vmf"
printf '%s\n' "$draft_dir/shionn_cube_button_v1.vmf"
```

Open the generated VMF in Hammer and save it under the SDK maps directory so
stock instance paths resolve. Install the updated VScript as `shionn_puzzle.nut` and compile using
the [chamber authoring procedure](../../guides/CHAMBER_AUTHORING.md). The draft sets the
exit instance to one required connection and starts it closed. Button activation
adds one to the compiled exit counter and release subtracts one. Verify that
the door stays closed without the cube, opens when the cube settles, closes
when the cube is removed, and emits the expected progress before the finish
trigger. The generated draft passed VBSP, VVIS and VRAD offline. The compiled entity
lump contains the cube-only button, the one-connection exit counter, the
initially false door branch, progress hooks and the final trigger.

The pilot BSP and its separate `scripts/vscripts/shionn_puzzle.nut` are
installed on the gameplay workstation. The editable VMF is in the same
`portal2/maps` folder as the installed BSP. The staged BSP, compiler log
and script are at `/tmp/shionn-cube-button.sCwDuA`. For a fresh
installation, verify the bundle and copy only the two pilot files:

```sh
bundle=/tmp/shionn-cube-button.sCwDuA
game_dir='/mnt/game-main/SteamLibrary/steamapps/common/Portal 2'
(cd "$bundle" && sha256sum --ignore-missing -c SHA256SUMS) &&
  cp -n "$bundle/shionn_puzzle.nut" "$game_dir/portal2/scripts/vscripts/" &&
  cp -n "$bundle/shionn_cube_button_v1.bsp" "$game_dir/portal2/maps/"
```

If the temporary bundle expires, regenerate and compile from the source above
and copy the current repository event script under the name `shionn_puzzle.nut`.
The Wine command-line compile worked when the staged VMF was inside the
selected temporary game root's `maps` directory. Gameplay verification and the
human pilot still require the desktop session.

## Milestones

| Target | Capability and dependency | Initial data and operator time | Engineering and compute | Gate and contingency |
|---|---|---|---|---|
| Nov 30 | Chamber, deterministic reload, evaluation events and capture pilot | One complete recording and one negative control, 20–30 min after authoring | 1–2 engineering days including chamber integration, CPU only | Match events to visible mechanics. Fix authoring or capture faults before requesting more data. |
| Dec 20 | Learn turns, pickup and placement from phase windows with reused backbone | Six full clips and four corrections, 45–60 min including review | 3–5 days, cap initial matched pair at two GPU hours total, 45 min live | At least 3/5 pickup and 3/5 placement from their isolated starts, then run full puzzle. If either fails, collect the dominant missing transition. |
| Jan 24 | Predicted transitions drive the full visual-only puzzle | Four new full clips only if transition coverage is missing, 30 min | 4–6 days, 2–4 GPU hours, 1–2 h live | At least one complete valid run. Compare fallback on the same starts if progress selection causes repeated failures. |
| Feb 21 | Reliability and reproducible assessment | Two sealed alternate start groups plus up to four further failure-targeted corrections, 45 min | 3–5 days, 2–6 GPU hours, 2 h live | Reach 4/5 at standard spawn on a development batch and characterize alternate starts. Keep the final batch sealed. |
| Mar 1 | Frozen candidate, final repeated live assessment and submission artifacts | No new final-set data after freeze | 1–2 days, CPU scoring and 1 h live | Apply the final gate above. Use March contingency for the dominant failure and report any missed criterion explicitly. |

Track A owns the cube/button/exit result and the above gates. Track B can reuse goal-conditioned movement, progress labels and visual interaction heads for later unfamiliar-room research. Keep paired A/B experiments separate so their results neither consume puzzle collection time nor stand in for a mechanic demonstration.

## Earlier plan

# Development plan through March 2027

> Current navigation work: [status](../navigation/NAVIGATION.md), [paired collection](../goal_conditioning/PAIRED_VISUAL_GOAL_COLLECTION_2026_11_15.md), [data plan](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md). Dated results/schedules below remain historical records, not authorization to launch a new experiment.

Planning baseline: 2026-10-31. Target a working demonstration by **2027-03-01**;
reserve March for evaluation, fixes, and the final report. These are delivery
targets, not claims that the current model already solves puzzles. Until the
user supplies an availability estimate, budget 6–10 hours of human work per
week, plus unattended training time. Replan if that budget is unavailable.

## Deliverable and scope

Deliver a vision-only learned policy that completes short, instrumented custom
Portal 2 puzzles from screen images without keyboard/mouse assistance. The
core target is two puzzle families: activate a button to open a door, and pick
up a cube, place it on a pressure button, then exit. The preferred third family
requires aiming and placing a portal to reach the exit. This is a constrained
custom-chamber result, not a claim to solve arbitrary Portal 2 levels.

Use one selected multi-task checkpoint for the final core demonstration. Keep
task-specific checkpoints as diagnostic baselines. If only specialist policies
work by the deadline, present that honestly as a reduced-scope result; do not
claim that externally selecting a policy demonstrates learned task selection.

Each puzzle must require its mechanic: a finish trigger reachable by walking
around the button/cube/portal is a map defect. Keep task state, positions,
rewards, and netconsole events out of policy observations. Use events only for
reset, assessment, and (if later implemented) training rewards. Do not add
scripted button/portal sequences to inflate learned-policy success.

Minimum delivery gate: **at least 8/10 autonomous completions on each of the
two core families' reserved evaluation variants**, within 120 seconds per
attempt. Report the raw denominator and all failures; ten trials are a small
sample, not a precise reliability estimate. Apply the same gate to the portal
family if it is included in the final claimed scope. Report performance on
training layouts separately. March's larger evaluation should use 20 attempts
per claimed family if time permits.

## Why the current plan needs to change

The recorder, trainer, runner, binary use/portal action heads, and event script
already exist. The tested local capture profile passed five consecutive
confirmation attempts; those assisted runs did not establish autonomous
navigation quality. Current V5 policies still show wall idling and pitch drift.
The base navigation data does not teach positive use or portal-fire behavior.
More navigation-only training cannot establish puzzle-solving ability.

Start interaction curriculum work before navigation is perfect. Use short
approaches in early puzzle maps so navigation errors do not consume the entire
schedule. Behaviour cloning with targeted human corrections is the primary
route. A compact temporal variant is a bounded contingency. PPO, Windows
support, broad Niri support, momentum, and general multi-room reasoning are
outside the critical path. Niri becomes necessary only if the final demo must
run on that laptop; otherwise use the verified workstation configuration.

## Dated milestones

| Dates | Work and concrete output | Decision / completion gate | Existing issues |
|---|---|---|---|
| Nov 1–14 | Preserve baseline reports; run the clean 2-model × 3-map × 5-repeat navigation comparison. Audit idle/turn/action alignment and correction sampling. Build and hand-verify one button-door map in parallel. | Publish 30 valid unassisted attempts, with capture faults reported separately, and a working button pilot. Stop navigation experimentation at the end of this window and carry the best usable baseline forward. | #31, #27, #25, #13 |
| Nov 15–30 | Implement explicit base/proactive/recovery sampling groups if needed; compare baseline, 5%+5%, and 10%+10% correction draws at fixed training budget. Record button demonstrations, train the first button policy, and review failures. | By Nov 30, button mechanic learned on training layouts: target ≥8/10 autonomous completions. If it fails, reduce approach length, inspect use-label timing and visual coverage; do not collect hundreds of navigation clips by default. | #24–26, #13, #5 |
| Dec 1–20 | Build cube pickup/place/exit maps and independent variants. Verify use press/release behaviour during carrying, record positive interactions and failure-state corrections, and train a joint navigation/button/cube candidate. | By Dec 20, target ≥6/10 autonomous cube completions on development layouts and no material button regression. Pick/place/exit must all be observed in video. | #13, #5, #26 |
| Dec 21–Jan 3 | Light holiday buffer: data quality review, artifact backup, reproducibility, and queued training. | No essential new feature is scheduled in this buffer. | #22, #27 |
| Jan 4–24 | Improve joint-policy cube results; build a simple portal chamber with one preplaced portal and one required shot. If time permits, add a second chamber requiring both portal colours. Record aiming/fire examples and corrections. | By Jan 24, core button/cube families should reach ≥8/10 on development variants; portal candidate should show repeatable real traversals. If core families fail, pause extra portal complexity and repair the core. | #13, #14, #5 |
| Jan 25–Feb 14 | Integrate the best compact policy, correct measured failures, and run repeated development evaluations. Compare one temporal variant only if the decision rule below was triggered. | By Feb 14, select final candidate(s), declared scope, task limits, maps and evaluation protocol. If portals remain unreliable, publish the two-family core result and describe portals as incomplete. | #26, #27, #14 |
| Feb 15–28 | Freeze checkpoint, preprocessing, input settings, and evaluation map versions. Run reserved evaluation variants; record videos, per-task metrics and limitations. Prepare a reproducible demo and backup machine/files. | By Mar 1, a runnable demo and preliminary report meet the declared delivery gate. Freeze features. | #27, documentation |
| Mar 1–14 | Larger repeated evaluation, failure analysis, report/diagrams, setup verification and demo rehearsal. | Evidence package links every result to its checkpoint, split, map version and attempt log. | final evaluation |
| Mar 15–31 | Submission buffer and critical fixes only. | Submit code, report, videos, reproducibility instructions and honest scope/limitations. | final delivery |

The 30-run navigation comparison belongs in the first window; it must not
become a requirement to solve every navigation map before opening puzzle work.
If invalid capture persists, investigate that specific fault and record it as
a blocker rather than converting assisted runs into benchmark successes.

## Data and training protocol

For each family, prepare two training layout variants, one development variant,
and one reserved evaluation variant. Mirror or reposition objects and start
poses enough to require visual decisions. A camera angle alone is not an
independent layout. Build only the next family's maps rather than all twelve
at once. The user authors, compiles and hand-tests maps using
[the chamber guide](../../guides/CHAMBER_AUTHORING.md); code support can prepare specifications,
instrumentation, and validation tools. Archive VMF/BSP versions and map hashes.

Begin with three inspected pilot episodes per training variant. Then target
40–60 successful demonstrations per family across its training variants,
covering different approaches and action timing. This is a first batch budget,
not an assurance of sufficient data. Reserve 10–20 independent development
episodes before training. Freeze a new manifest rather than changing frozen
v3; no existing training clip becomes a validation clip. Do not record final
evaluation demonstrations into training caches.

After each candidate, review roughly ten autonomous development attempts and
collect 10–20 targeted correction clips from common failure states. Label
human takeover intervals, family, map version, objective stage and outcome.
Autonomous rollout data and human corrections have different provenance;
only reviewed human-labelled segments become expert targets. Keep interaction
and portal caches separate from base navigation and recovery caches.

Count positive use/left-fire/right-fire frames and inspect alignment before
training. Evaluate action precision/recall on interaction windows, aiming
error, and actual completion of pickup, placement, door activation and portal
traversal. A large average action-match score dominated by walking/idle frames
does not meet a puzzle milestone. Check that a learned policy releases use
between separate interactions instead of holding it throughout a task.

For the initial navigation sampler experiment, compare natural group draws,
90/5/5 base/proactive/recovery and 80/10/10 at fixed architecture, split, seed,
and update budget. Report measured draws as well as configured weights. The
existing correction fraction combines correction caches; independent group
control needs verification/implementation. For puzzle training, introduce an
explicit puzzle group and tune a small, recorded set of recipes rather than
allowing 1,100 navigation episodes to drown rare use/fire actions. Start by
comparing 50% navigation / 50% puzzle draws against 25% / 75%; balance puzzle
families within their group. Recheck navigation and previously learned tasks
after every joint fine-tune. Keep the prior working checkpoint.

Budget two or three complete training jobs per week, not a broad hyperparameter
search. The recorded older V5 run took about three hours; measure new dataset
and architecture costs before booking further experiments. Run the best recipe
with a second seed before claiming a stable training improvement when feasible.
Training, dataset manifests, checkpoint sidecars and logs must be resumable.

## Architecture and reinforcement-learning decisions

Keep V5 as the first puzzle baseline. If two correction rounds still produce
repeatable failures that depend on task history (for example dropping a cube
after pickup or forgetting an activated door), document paired examples and
compare one small CNN+GRU variant. Give that experiment at most two weeks;
implement recurrent dataset boundaries, inference reset, checkpoint and
latency checks together. Use previous visual/action history only, without
privileged task-stage labels at inference. A GRU is a hypothesis to evaluate,
not a guaranteed solution. Do not wait until February to begin this decision:
review at the Dec 20 cube milestone, or earlier if the evidence is clear.

Do not make PPO a dependency for puzzles. Revisit it only if button and cube
imitation already work, reset/outcome events are dependable, and a measured
rollout budget fits the remaining calendar. Issues #6, #10 and #15 remain a
later track otherwise. If PPO is required academically, schedule a small
environment/reward prototype after the imitation demo is secured and report
it separately; do not promise a trained RL improvement without rollout data.

## Evaluation, ownership and weekly cadence

The user runs all game-involved work: map hand-tests, recordings, live policy
attempts and final demos. The assistant handles code, isolated tests, saved
artifact analysis, experiment commands, documentation and issue updates when
requested. Do not launch/control the game or alter the live compositor on the
user's behalf. Keyboard-assisted runs remain capture/data diagnostics.

Until availability is confirmed, reserve about 2–3 hours/week for maps and
recordings, 1–2 for unassisted tests and clip review, 2–3 for implementation
and experiment review, and up to 2 for reporting and buffer. Keep long training
outside these interactive sessions. If only 3–5 hours/week are available,
prioritize button and cube families, one training layout each initially,
and defer portal/multi-platform work. This fallback reduces demonstrated
generality; retain a separate evaluation variant per claimed family.

Each week publish one short evidence entry: changed code/maps/data, checkpoint
and manifest, family completion counts, capture-invalid and human-assisted
counts, dominant failure, next experiment, and hours spent. Triage priorities
weekly. Every two weeks require a saved video of the current best autonomous
behaviour, even if it fails. This prevents training loss becoming the only
progress signal.

Freeze a deterministic list of evaluation starts before candidate selection.
Keep untouched evaluation layouts hidden from model selection until the final
protocol; select checkpoints on development variants. If final-test failures
are used to change training, label that set as development and create a fresh
reserved set before making unseen-layout claims. Report per-family successes,
timeouts, wall stalls, interaction/aiming failures, elapsed time, and input
faults. Log every scheduled attempt: replace capture-invalid trials to meet
the valid-trial target, and report the invalid count and reason separately.
Archive evidence outside `/tmp`, which is not durable storage.

## Next seven days

1. Preserve the current working capture profile and mount/verify local model
   storage. Copy useful existing evidence out of `/tmp` if it still exists.
2. Run the 30-attempt unassisted comparison using the documented persistent
   mouse/confinement profile; review input flags before interpreting results.
3. Audit sampler group draws, positive interaction labels and turn-onset
   alignment. Define the three bounded navigation recipes above.
4. Specify and build the first button-door map: short approach, visible button,
   exit physically blocked until activation, exactly one ready/terminal event.
5. Inspect three human pilot recordings, then begin the first button batch.

See [the model roadmap](MODEL_ROADMAP.md) for historical evidence and
[the board](https://github.com/orgs/SPSE-Zochova-2627-4c/projects/5) for task status.
Existing issues retain their acceptance criteria; this schedule does not close
unfinished tasks or authorize additional platform work automatically.
