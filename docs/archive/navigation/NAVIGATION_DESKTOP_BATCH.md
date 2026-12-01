# SHIONN desktop batch

## First desktop block · allow 15–20 minutes

1. Open Portal 2 on DP-1 with the usual Gamescope options and console port 8020. From the project root, check `ss -ltn 'sport = :8020'` and `wf-recorder -L`. Confirm the listener, DP-1 and working physical camera movement. Review the [stair cue](../../experiments/closed_loop_20261118/stair-cue.jpg) once before starting.
2. Collect up to three candidate corrections on test1 using the command below. Keep your hands off while the policy plays. Press P once when the policy begins to steer away from the visible lit stairs or exit approach. Wait for STARTING RECORDING, then guide the player through the exit. Let the goal event end the clip. If the cue never appears, allow the attempt to time out. Skip identical starts when you can distinguish them live. Stop on lost focus, bad camera capture or timeout-script failure and keep the diagnostics.
3. Send one message after the block with the session directory or final manifest path, counts of apparent completions and any short notes about each handoff. Keep partial and failed attempts in place. The runner counts successful goal events, so geometric coverage and timing still need offline review.

```sh
.venv/bin/python run_recovery_session.py \
  --checkpoint models/imitation/checkpoints/runs/v5_recovery_proactive_v3/best.pt \
  --map dataset_test1 --target-corrections 3 --max-model-attempts 6 \
  --model-seconds 60 --recovery-seconds 30 --output DP-1 \
  --episodes-root model_attempts/route_continuation_20261120/episodes_pending \
  --session-root model_attempts/route_continuation_20261120/sessions
```

Three is a collection cap for this pilot. The six completed November 20 screen attempts already supply the current reference. Their scores were 0/1 each on test1 and test11 and 1/1 each on test12 for both models. [Screen review](../session_reports/CLOSED_LOOP_HANDOFF_2026_11_18.md)

**Optional while you have the desktop.** If the next registered A/B start and its commands are ready, capture both destinations in this same block and include both episode paths in the handoff. Allow 15–30 additional minutes. Follow the paired protocol's automated checks before extending the matrix and preserve complete A/B start groups. [Paired goal commands and gates](../goal_conditioning/PAIRED_VISUAL_GOAL_COLLECTION_2026_11_15.md)

## Offline work after the batch

Review all attempts together. Require linked model and human media, a visible route landmark at takeover and human motion onset, continuous valid human capture with aligned actions, and a verified goal event. Keep the existing late wall corrections available as reference. If the batch covers only late wall states, diagnose where the cue or handoff was missed before requesting further collection. If valid distinct early corrections exist, prepare a bounded feedforward comparison of rehearsal alone versus rehearsal with corrections, with fixed source, update budget and decoder. Preserve full episode groups and existing map roles. Training requires separate approval.

## Next desktop block · after a candidate is available

Run one bundled autonomous comparison of deployed versus correction candidate. Use three repeats per policy/map on test1, test11 and test12 (18 attempts, up to 18 minutes of control plus setup). Alternate policy order across repeats when preparing the command. Use the same capture, focus and 60-second settings as the November 20 run. Log completion, time to first movement, stair entry, whether the policy turns away after seeing the route, subsequent recovery, and exit progress. Retain all valid timeouts. Keep test11 validation-only and test12 as a regression check. Favor a candidate only if it improves test1 completion and route continuation across repeated trials and retains test12 performance. Treat this as an exposed navigation benchmark. A trained visual-goal candidate has a separate live A/B test on complete held-out starts.
