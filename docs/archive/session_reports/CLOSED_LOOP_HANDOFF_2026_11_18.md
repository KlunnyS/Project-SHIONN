# Replay closure and closed-loop navigation screen · November 18

All four videos decoded to the logged tick counts. The montage shows ticks 290, 310, 320 and the final tick from each attempt, in execution order. All four approaches enter the circular doorway with the exit sign ahead. The failed replay remains in the corridor. No video identifies the invisible trigger boundary. [Exit comparison](../../experiments/closed_loop_20261118/exit.jpg)

| Attempt | Extra W | First zero W after last source submission | Last sampled position (x,y,z) | Estimated net travel since last source action, units | Last moving pose query after tick | Goal observed at tick |
|---|---:|---:|---|---:|---:|---|
| 1 | 0 | 43 ms | 843.87, 777.24, 192.86 | 30.66 | 325 | 327 |
| 2 | 125 ms | 168 ms | 842.41, 774.26, 192.03 | 27.76 | 323 | 325 |
| 3 | 125 ms | 167 ms | 838.34, 772.30, 192.03 | 27.68 | 323 | 325 |
| 4 | 0 | 41 ms | 846.30, 783.41, 193.03 | 45.84 | 331 | none through 332 |

Times measure host submissions relative to source row 319. Positions are the last returned samples. Travel interpolates the pose at the final source submission using query/reply midpoints and measures straight-line displacement to the last sample. All four advanced mainly along positive Y, including after W release. The last moving query in each log was also its final query (>0.01 units between adjacent samples). A physical stopping time and engine key-up time are unobserved. Earlier goal events shorten the available traces. Final pitch ranged 6.016657–6.016690 degrees, yaw 94.325142–94.325150 degrees and roll was zero.

**Verdict.** The source ends with W held when the human reaches the goal. Replay faithfully exhausts those labels and submits release. Extra W is synthetic. Its 2/2 successes versus 1/2 with normal release support a possible terminal-margin effect. The failure traveled furthest during its longer observation window. Neither distance remaining to trigger nor a missed key release can be established. Small physical trajectory differences are measured. Timing-dependent persistence, engine reset variability and exact trigger contact remain unresolved. Explicit reset release failed to separate outcomes in the reversed block (1/2 each). Raw succeeded 4/4 in the counterbalanced block. Ownership, capture and submission checks passed. Close this investigation provisionally for this setup. Reopen for repeatable raw failures or evidence of dropped/misowned inputs. Keep synthetic extensions and experimental decoders diagnostic-only. [Margin results](../../reviews/terminal_margin_probe_20261117.json) · [Reset review](../timing_and_input/RESET_RELEASE_TRAJECTORY_REVIEW_2026_11_17.md)

## User-run navigation screen

With Portal 2 running on DP-1 and console port 8020 available, run from the project root:

```sh
bash docs/experiments/closed_loop_20261118/screen.sh live
```

Use `plan` in place of `live` for offline verification. Allow 10–15 minutes, six attempts capped at 60 seconds of control each. Leave controls untouched; focus/preflight failure invalidates the attempt. The runner creates a timestamped output directory. Compare deployed and the previously live-tested onset candidate with production decoding and matched conditions. Test1 is the primary exposed investigation map, test11 validation-only, test12 a regression check. One episode per cell and fixed order support failure triage only. The compatible temporal-readout GRU is CPU-benchmarkable but failed the horizontal steering guard; the ordered GRU also failed its development gate. Keep both out of live scoring until an eligible recurrent checkpoint exists. [GRU results](../navigation/TEMPORAL_READOUT_COMPARISON.md)

Score each valid episode by goal event or timeout. From synchronized ticks, poses and video report seconds to first movement and first turn (separately command and observed response), longest idle stretch, wall-facing movement without displacement, repeated action loops, and recovery to sustained route progress. Mark the furthest visible route landmark and whether the exit corridor was entered then lost. Record ambiguous cases as unknown. These maps measure following the route to a single exit; destination switching requires the paired-goal chamber. Compare episodes per map and retain all valid failures. Historical deployed/onset results were both 0/5 on test1 and 5/5 on test12. A single new success motivates a replicated comparison and cannot justify promotion. [Earlier route review](../navigation/ROUTE_CONTINUATION_REVIEW_2026_11_04.md)

**Next learning experiment.** If the valid screen reproduces active wandering after a recognizable route landmark, isolate corrective route-to-exit demonstrations. Start with one reviewed human takeover from that failure, budget 10–15 minutes including annotation. Expand only after verifying human ownership, aligned capture, meaningful off-route recovery and completion. Keep whole episodes together and reserve independently collected starts for evaluation. Compare feedforward rehearsal alone against matched rehearsal with corrections at fixed update count, source, optimizer and decoding. Prioritize autonomous returns to route, exit completion and preservation of test12; a gain requires replication across starts. If capture fails, repair that first. If the primary failure is remaining stationary, review action-transition examples before collecting route corrections. Persistent visual-goal work continues on its separate paired-destination protocol.

Offline regression: 588 tests passed in 33.714 seconds. Both checkpoint hashes verified and the offline runner enumerated six expected jobs.

## November 20 screen result

Sequence `sequence_20261120_112633_774240` completed all six attempts. Both policies timed out on test1 and test11 and completed test12 (deployed 6.15 s, onset 6.19 s). All six passed mouse preflight and logged zero focus losses, cursor exits and injection failures. On test1 the first movement commands occurred at 1.31 s and 0.02 s respectively. Eight evenly spaced video samples per attempt showed repeated close wall views on test1, especially for onset, and an exit approach followed by wall views for deployed on test11. Both traversed the test12 stairs and exit. These samples cannot establish continuous wall contact. No checkpoint change is justified by one attempt per cell. Before collecting more corrections, compare these test1 failure views with the six previously reviewed wall-recovery clips. Prioritize a distinct landmark-to-wall transition if the existing clips start only after the route has already been lost.

### Recovery coverage check

I sampled five evenly spaced frames from each of the six reviewed human clips listed in the recovery protocol. Five opened facing a nearby wall. Clip `161954_188319` opened looking toward the floor beside a wall, then moved toward the stairs. All six showed the stairs and exit later. The sampled starts support wall recovery coverage. A takeover while the route is still visible would add coverage of corrective steering before the policy loses sight of that route. On test1, use the visible stairs as the cue. The direct exit-abandonment example came from test11, which remains validation-only.

With Portal 2 already open on the desktop, use the verified recovery-session CLI for one bounded attempt:

```sh
.venv/bin/python run_recovery_session.py \
  --checkpoint models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt \
  --map dataset_test1 --target-corrections 1 --max-model-attempts 1 \
  --model-seconds 60 --recovery-seconds 30 --output DP-1 \
  --episodes-root model_attempts/route_continuation_20261120/episodes_pending \
  --session-root model_attempts/route_continuation_20261120/sessions
```

Press P once if the policy starts steering away from the visible stairs or exit approach. Wait for `STARTING RECORDING`, then continue to the exit. If the opportunity never occurs, let the attempt end. Review the linked model and human videos before using the clip, especially whether the landmark remains visible at the start of human control. Expected time is under five minutes with the game already open.

In the deployed test1 video, the stairs and exit sign are visible around 9–11 s. By 12 s the view pitches toward the wall beneath the sign. A second pass around 33–34 s has the lit stair treads in view before the camera faces the wall again at 35 s. Use the visible stairs and the turn away as the live cue. The times index this recording. [Stair approach frames](../../experiments/closed_loop_20261118/stair-cue.jpg)
