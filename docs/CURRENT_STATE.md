# Current state

Evidence reviewed through 2026-12-10. The historical capability table below
summarizes verified evidence through 2026-11-29; active planning and worktree
changes are updated here separately. SHIONN's objective is to learn reusable
visual puzzle-solving capabilities across simple cube-button environments.
The fixed chamber `shionn_cube_button_v1` is the current teacher testbed, not
the complete March submission objective. See the [revised delivery objective](MARCH_2027_DELIVERY.md).

## Active development state — 2026-12-10

- The Dec. 7 human recording batches are reviewed and integrity-valid. The
  three session04 clips show detached stable placement on an active button
  through capture end. Session05 dev02–dev04 each show a failed first seat,
  changed re-grasp/alignment, and later activation, supporting recovery labels.
  Session05 dev01 remains ordinary manipulation only; its recovery sequence is
  ambiguous. User-approved train-only membership adds all seven clips to
  `data/splits/puzzle-bc-dev-2026-12-v9.json` (54 train, the same five
  development-validation clips, and no evaluation/sealed changes). The v9
  coarse-phase action arm completed 20 epochs from v8 initialization. Its best
  checkpoint is epoch 2 (validation action loss 2.7476); final loss rose to
  3.1568 while training loss fell to 1.3122. On the seven new train clips,
  pickup event detection improved from 5/11 with v8 to 8/11, but release
  detection fell from 1/6 to 0/6 at the unchanged 0.5 decoder. These are
  in-sample score diagnostics, not generalization. The user approved the
  corrected fine-phase annotation hash for six train-only clips; JSON Schema
  validation and production hash/split loading passed, with all uncertainty
  masks preserved. The matched fine auxiliary-phase arm was paused by the user
  at 19/20 epochs. Its best epoch-8 checkpoint detected 11/11 pickup and 6/6
  release windows on those seven training clips (in-sample); its fine phase
  head still classified 0/12 deliberate-release frames correctly, mostly as
  placement verification. On reused validation, action exact accuracy was
  83.41% vs 82.33% coarse, recall remained 10/21, precision fell from 0.556 to
  0.435, AP rose from 0.471 to 0.555, and Brier worsened from 0.01153 to
  0.01233. This is mixed development evidence, not generalization. The user
  resumed the overall goal on 2026-12-08; fine-arm training remains paused
  under the explicit hold. Offline same-frame comparison of v8, coarse v9, and
  fine v9 plus two bounded fine-v9 gameplay runs are now complete. They show
  repeatable pickup/reacquisition but no verified stable placement. Do not
  restart training during the hold; any future data request should target the
  measured release/placement gap rather than repeat general-purpose episodes.
  Details:
  `docs/reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md` and
  `docs/NEXT_ACTIONS.md`.

- The targeted session06 release/recovery batch was recorded on 2026-12-10.
  Integrity review covered three clips (dev02: 430 rows, dev03: 327, dev04:
  478); each has a matching 1920×1080/24-fps video, contiguous frame IDs,
  increasing timestamps, no frame reuse or input discards, and verified input
  release/device cleanup/menu return. Visual review supports dev02 and dev04
  as failed-seat corrections: each shows an inactive first seat, a visible
  re-grasp with changed movement/aim, and later button activation. Dev03
  succeeds on its first placement and is ordinary manipulation only. The
  corrected active state remains visible for about 1.9 seconds (dev02) and 2.5
  seconds (dev04), below the requested five-second dwell target; exact release
  frames remain uncertain. A train-only behavior-cloning membership proposal
  pins all three source hashes and proposes a new immutable v10 while
  preserving v9. It is pending approval; none of these clips is in the active
  training split yet. See
  `docs/proposals/puzzle_bc_human_release_recovery_session06_train_proposal_20261210.json`.

- Four bounded neural-only v9 diagnostics have been attempted on 2026-12-08
  using the preserved fine epoch-8 checkpoint, unchanged decoder, and
  `shionn_cube_button_v1`. The first stopped before policy control because
  `getpos` returned no camera angle. After the user restarted Portal 2, the
  second got stable angles but three submitted leftward uinput pulses produced
  0.00 degrees of yaw, so preflight stopped it (`ticks=0`). The third kept the
  Hyprland focus guard but omitted `--hyprland-confine-pointer`; bidirectional
  preflight passed at +4.055/-4.055 degrees. This suggests the temporary
  confinement rule may interfere with Gamescope relative mouse capture in the
  current session, but one sequential comparison does not establish cause.
  The resulting 20-second policy run completed 444 ticks with no focus losses
  or injection failures. It picked up the cube at tick 210 and produced 16
  forward ticks after pickup. Selectively reviewed frames from roughly
  15–18.5 seconds show the cube held over or immediately beside the visible
  red pad; it remains tethered and the pad stays inactive. Exact contact is
  uncertain, so this is a plausible release opportunity rather than a verified
  failed-seat event. During approximate ticks 360–443 the policy emitted no
  `use`; raw interaction score peaked at 0.0854 (mean 0.0258), below the
  unchanged 0.5 decoder. The two-tick `use` span at 209–210 coincided with the
  pickup receipt; the separate tick 214 use has no associated event and remains
  semantically uncertain. The fine auxiliary phase output's top class was
  `carry_transit` on 57 frames and `placement_verification` on 27; it never
  chose `deliberate_release`. A stateful offline replay then scored the same
  444 screenshots with frozen v8, coarse v9, and fine v9 at the unchanged 0.5
  decoder. In the approximate pad window all three produced zero decoded
  `use` actions; mean raw scores were 0.0312, 0.0177, and 0.0256 respectively.
  Fine v9 was modestly above coarse v9 but remained low; its phase argmax was
  carry on 57/84 frames and placement verification on 27/84, with mean
  deliberate-release probability 0.0358. This same-observation replay does not
  establish closed-loop differences, score calibration, exact cube-pad contact,
  or generalization. It gives no evidence that the added data improved release
  action selection at the fixed decoder. In the same-map repeat, 12 `use`
  ticks included two spans aligned with pickup receipts and two without a
  logged event; the latter cannot be scored as false actions because release
  receipts are unavailable. Together, the two runs demonstrate pickup and
  reacquisition, but no confirmed release onto the button or stable placement.
  The second run's interactions occurred while the fine phase argmax favored
  carrying, alignment, or placement verification, not deliberate release.
  These observations narrow the failure to event/action timing or semantic
  selection under the late scene, but do not distinguish perception from
  policy representation, prove contact, or establish generalization.
  The attempt ended at the time limit. All inputs were released, both virtual
  devices detached, the focus guard restored, and return to menu was confirmed.
  Artifacts are under
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261207_cycle/v9/fine_live_diag/`,
  `.../fine_live_diag_retry1/`, and
  `.../fine_live_diag_retry2_no_pointer_confine/`. For a future bounded run,
  keep the focus guard and omit pointer confinement; do not infer successful
  placement from this incomplete manipulation attempt. A fourth 20-second
  same-map repeat also passed preflight, ran 457 ticks with zero focus or input
  failures, and completed cleanup/menu return. It emitted 12 `use` ticks in
  four spans; Source recorded pickups at ticks 157 and 382, but no button
  activation. Frames show the cube carried into the low foreground and
  manipulated again; they do not establish stable placement. The fine phase
  argmax was `placement_verification` for 258/457 ticks and `deliberate_release`
  for only 3; none of the use spans had deliberate-release argmax. This is
  repeat behavior from the same checkpoint, not a model gain. Offline replay
  of this second video gives a controlled same-frame checkpoint comparison:
  the fixed decoder overlaps both pickup receipts with fine-v9 use spans, but
  only the first with v8 or coarse v9. In ticks 370–410, fine v9 emits 10
  threshold-crossing use ticks, v8 emits 5, and coarse v9 emits none. Fine
  phase argmax remains mostly carry/alignment/verification, with no
  deliberate-release argmax at emitted use ticks. The two spans without logged
  receipts remain semantically unresolved, so the replay cannot establish
  release precision or stable placement. The review records the replay artifact,
  hashes, score windows, action counts, visual evidence, phase outputs, and
  cleanup:
  [`puzzle_bc_v9_live_diagnostic_20261208.json`](reviews/puzzle_bc_v9_live_diagnostic_20261208.json).
  Fine-arm training remains paused by the user's explicit hold.

- Two additional dev01 human clips from physical session
  `human-curriculum-devtrain-s03` were recorded, visually reviewed, and approved
  for behavior-cloning training only. The stable carry/place clip shows button
  activation, a brief release, reseating, and reactivation; it is ordinary
  manipulation coverage, not recovery. The second shows a missed seat, a later
  re-grasp, then activation, and is a genuine corrective-recovery example.
  Both have aligned 1920×1080/24 FPS video and action rows (293 and 459),
  contiguous frame indices and source IDs, increasing receive times, no reused
  frames or input discards, and verified release/device-detach/menu cleanup.
  Exact approval and hashes are in
  `docs/proposals/puzzle_bc_human_carry_recovery_session03_train_proposal_20261206.json`.
  The cache has hash-bound review decisions under
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261206_cycle/human_carry_recovery_session03`.
  Immutable v7 at `data/splits/puzzle-bc-dev-2026-12-v7.json` preserves all v6
  records and the same five validation episodes, adding these two as train-only
  in one session group. New immutable v8 at
  `data/splits/puzzle-bc-dev-2026-12-v8.json` adds the four separately approved
  Assignment B clips as ordinary behavior-cloning data only, raising the
  roster to 47 train and the same five validation episodes; the exact-hash
  cache is `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261206_cycle/v8/human_skill_batch_session01_ordinary_manipulation_addendum`.
  Their approval excludes recovery labels and annotation-tuning use. The four
  clips contain 965 aligned action rows, with 564 forward, 152 left, 63 right,
  and 20 `use` positive ticks across eight recorded `use` spans; backward,
  jump, and portal-fire labels are absent. They increase the prior v7 cohort's
  191 generic `use` ticks to 211 (+10.5%), but the spans are action labels, not
  verified semantic releases. Visual review supports ordinary cube
  manipulation through button interaction and exit, with no clear failed
  interaction followed by correction. The matched v6/v7 fit completed from the same frozen
  initialization, seed, architecture, and fixed decoder. Its action-level
  result is recorded in
  `docs/reviews/puzzle_bc_v6_v7_training_cycle_20261206.json`. The four earlier
  Assignment B recovery-intent clips remain excluded from recovery labels. The
  separately reviewed Assignment B.2 clips remain the approved recovery group
  in v6.

- On 2026-12-06, two bounded v7 learned-policy diagnostics ran on
  `shionn_cube_button_v1` with the unchanged decoder and no teacher control.
  Both passed mouse preflight, completed all policy ticks without focus loss or
  injection failure, released inputs, detached virtual devices, and verified
  return to the main menu. The 20-second run picked up the cube at tick 148 and
  issued 20 forward ticks after pickup, but did not activate the button. The
  follow-up picked up at tick 145, issued 19 forward ticks while carrying, and
  generated engine events for button activation at tick 320 followed by release
  at tick 340. Its four `use` ticks were all part of pickup; no later use/drop
  decision occurred. Video review shows the cube still tethered to the carry
  beam during transient button activation. The scorer therefore correctly
  reports pickup only and no completed placement. This points to a concrete
  next learning gap: the policy can carry the cube into brief pad contact but
  has not learned stable release and sustained activation. Compared with the
  prior single v6 pilot (pickup, then no movement key during 334 carry/place
  ticks), the two v7 trials show repeatable forward decisions during carrying;
  this cross-session comparison is suggestive, not a causal estimate or a
  reliability result. Detailed action counts, media hashes, and limitations
  are in `docs/reviews/puzzle_bc_v7_live_diagnostic_20261206.json`. Raw video,
  logs, and cleanup records remain in ignored `model_attempts/` artifacts.

- The completed v8 behavior-cloning cycle includes the eight approved session01
  skill clips, the four approved Assignment B ordinary-manipulation addendum
  clips, and the two approved session03 clips (one ordinary reseat and one
  visually reviewed corrective recovery), in addition to the earlier training
  cohort. The selected checkpoint records 47 train episodes and the same five
  reused development-validation episodes; no independent or sealed evaluation
  examples were used. Against v7 on those same 1,483 frames, fixed-threshold
  `use` tick recall increased from 4/21 to 9/21 and action-span recall from
  2/10 to 5/10, while precision fell from 0.667 to 0.391 per tick and 1.00 to
  0.625 per span. Average precision and Brier/ECE calibration summaries were
  slightly worse. This is a fixed-decoder validation tradeoff, not evidence of
  semantic release improvement or generalization. Paired metrics are in
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261206_cycle/paired_v7_v8_action_only/paired_interaction_comparison.json`.

- One bounded v8 live diagnostic ran on `shionn_cube_button_v1` on
  2026-12-07. The neural policy picked up the cube at tick 137; its four `use`
  ticks (136–139) aligned with the pickup event. It issued five forward ticks
  after pickup, no later `use`, and no button-activation event. The runner's
  inactivity diagnostic fired at 13.3 seconds and the attempt stopped at its
  20-second cap. Visual review shows the cube remained tethered. There was no
  stable placement or puzzle completion. Preflight passed; no focus or input
  injection failures occurred; input release, virtual-device detachment, and
  main-menu return were verified. This is a pickup demonstration in one
  exploratory attempt, but does not show improvement over v7's two runs (19
  and 20 post-pickup forward ticks) or support a regression claim. See
  `docs/reviews/puzzle_bc_v8_live_diagnostic_20261207.json`; raw media and logs
  remain outside Git in the cycle directory.

- A post-hoc counterfactual on the v7 carry follow-up and v8 live log isolates
  the coarse phase-to-action residual for `use`. It lowers the carry-phase
  logit by only 0.059 (v7) and 0.075 (v8) on average. Zeroing that residual
  offline changes v7's transient-contact maximum from 0.03482 to 0.03690 and
  v8's carry maximum from 0.04801 to 0.05159; no tick reaches the unchanged
  0.5 decoder in either version. This makes phase conditioning an insufficient
  explanation for the missing placement action and gives no support for
  lowering the threshold. The small fixed-start sample cannot distinguish
  inadequate release supervision from perception/state representation or
  interaction timing. Method, equations, checkpoint/log hashes, and per-stage
  results are recorded in the `phase_conditioning_counterfactual_analysis`
  field of `docs/reviews/puzzle_bc_v8_live_diagnostic_20261207.json`.

- An analysis-only event annotation draft now covers the two approved
  session03 episodes in v8. Video review distinguishes one ordinary reseat
  from one genuine missed-seat recovery, where an inactive-pad attempt is
  followed by a corrective re-grasp, alignment, activation, and a seated cube
  as the exit opens. The exact detachment frames remain uncertain and are
  masked; no phase intervals are assigned and no auxiliary-loss approval
  exists. The draft is
  `data/annotations/puzzle_manipulation_events_session03_prepared_20261207.json`.
  These same-session train clips cannot serve as independent validation.

- A versioned analysis-only phase draft,
  `data/annotations/puzzle_manipulation_events_session03_prepared_v2_20261207.json`,
  adds non-overlapping visually reviewed intervals for the one session03
  missed-seat clip: failed interaction (frames 300–312), corrective recovery
  (313–379), and placement verification (380–410). The verification interval
  is medium confidence because exact cube detachment is still unclear. The
  ordinary reseat clip receives no recovery phase. Every `fit_approval_id` is
  null, so the intervals cannot enter auxiliary loss. The one-session sample
  is exploratory and does not establish a held-out phase result.

- A frame-by-frame review of two approved teacher train episodes found
  supplementary recovery sequences in separate November session groups.
  `cube_repeat.1.e7NkiH` shows failed transient contact, camera realignment,
  later release, and active pressure through the exit transition. The
  `cube_full.direct_floor.6yhhf7` clip shows the same sequence with visible
  camera adjustments before final release. Hash-pinned phase/event annotations
  are in
  `data/annotations/puzzle_manipulation_events_prepared_v4_20261207.json`.
  Both are already in v8's approved behavior-cloning train roster; all phase
  fit approvals remain null. Together with the human missed-seat example,
  they give analysis labels from three session groups, but remain training
  examples rather than held-out evidence. They supplement and do not replace
  the assigned human recovery batch.

- A frozen v7/v8 score replay on the four hash-verified, annotated training
  episodes compared the unchanged `use` scores and 0.5 decoder across 2,053
  aligned frames. At the action-interval level, v8 crossed the decoder during
  6/8 unique reviewed pickup/release action intervals; v7 did so during 4/8.
  Annotation-relative predicted-span precision was 6/9 for v8 and 4/6 for v7
  (0.667 for both). Frame action recall rose from 0.412 to 0.765 while
  precision fell from 0.438 to 0.351, and Brier/ECE were slightly worse for
  v8. The two checkpoints were trained on these episodes, so these are
  in-sample score diagnostics, not generalization or evidence that v8 learned
  reliable release. In particular, v8 crossed 0.5 in two of three labeled
  release intervals while v7 crossed none, but the third v8 release was
  missed. No threshold or checkpoint was changed. Full score distributions,
  event definitions, hashes, and per-episode results are in
  `docs/reviews/puzzle_bc_v7_v8_train_event_score_replay_20261207.json`.

- A frozen v7 hidden-state probe compared visually bracketed approach, carry,
  and pad-contact intervals in three train-role clips. The linear readout was
  fit on the Nov. 28 and Dec. 2 session groups and tested on the Dec. 6 session
  group. It reached 0.667 balanced accuracy: approach recall 1.00, carry
  recall 0.67, and pad-contact recall 0.33 (6/9 pad-contact frames were read
  as carrying). This is exploratory only: v7 itself had trained on all three
  clips, samples within clips are correlated, and pad contact is not verified
  cube detachment. It suggests partial latent stage information but weak carry
  versus contact separation; it is not evidence that the GRU can recognize a
  successful release. A separate frame review verified one Dec. 2 dev04 failed
  seat, re-grasp, re-approach, and later activation sequence; the exact release
  action remains visually uncertain. See the v7 diagnostic review for frames,
  source episodes, probe split, and limitations.

- The controlled v9 coarse-data arm has completed. Its selected checkpoint
  improved in-sample pickup detection but missed all six annotated release
  windows, and its fixed validation action loss is worse than frozen v8
  (2.748 versus 2.627); this cross-version validation comparison is descriptive
  because v8 and v9 used different seeds and schedulers. Coarse phase accuracy
  remains near ceiling (99.72% versus 99.86% on the common validation targets),
  so that head does not establish fine manipulation-state separation. The
  matched fine-phase arm is the next experiment, but waits on exact-hash
  approval of the corrected annotation file. It retains the coarse
  action-conditioning path and adds a separate nine-class readout from the
  shared GRU state; the readout cannot control actions. The original approved
  annotation hash is rejected by the production loader due to overlapping
  intervals. The corrected annotation and pending request are
  `data/annotations/puzzle_manipulation_events_session04_session05_prepared_v2_20261207.json`
  and
  `docs/proposals/puzzle_phase_fit_session04_session05_v2_approval_request_20261207.json`.
  Preserve the 0.5 decoder, v8 baseline, and all independent/sealed boundaries.
  Full v9 evidence is in
  `docs/reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md`.

Repository stabilization branched from `df9bceff3f173f5343c1830d5dd0e96209091cad` without reset or stash. The 47-commit `codex/shionn-data-first-20261130` branch was merged into `KlunnyS/Project-SHIONN` `main` through PR #1 (`0f411d46`); the same topic branch is pushed to the organization repository. A follow-up cleanup branch now separates generated datasets and review images, which remain local, from source and documentation awaiting review. Existing user changes remain preserved. Generated checkpoints and gameplay recordings under `model_attempts/` remain outside Git.

- The user revised the data campaign on 2026-12-04: initially target 30
  training episodes per development chamber (10 complete solutions and five
  each of approach/pickup, carry/place, recovery, and exploration/reacquisition),
  expandable to 60 only when learning evidence justifies it. Train progressively
  at approximately 5, 10, 20, and 30 episodes per chamber. These are adjustable
  targets, not prerequisites for training. Preserve independent validation and
  sealed evaluation boundaries; see the active [data plan](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md).
- `record_dataset.py` supports `--max-attempts`, the non-label `--skill-focus`
  intent tag, and `--collection-session-id`. With a skill focus, `K` now ends
  and finalizes only the current bounded segment as `skill_segment_complete`;
  metadata limits `capture_valid` to recording integrity, and the runner
  continues until its attempt cap. This fixes the earlier behavior that marked
  a manually ended partial skill clip invalid. The focused command passed
  argument validation plus offline stop-event and two-attempt runner-loop
  smoke checks on 2026-11-30; the loop reached its cap after two focused
  segments. Actual media finalization and live capture remain unverified.
  Semantic skill success and training membership still need review and approval.
  A supplied ID is written to both `session_id` (used by frozen split validation) and
  `collection_session_id`; otherwise the recorder creates a UUID. Assignment A
  and earlier B templates also passed `parse_args()` and `validate_args()` on
  2026-11-30. Two focused unit tests passed during an earlier recorder check,
  before the focused-segment stop behavior was added. No campaign capture has
  tested the new stop behavior.
- Dataset preprocessing now preserves both session fields in cached metadata,
  fingerprints source metadata/video/actions, and invalidates cached training
  approval during a refresh or when source media changes. This closes the
  recording-to-cache provenance path needed for session-separated dataset
  membership; it does not itself approve any new recording.
- Assignment A training-candidate session 1 was recorded on 2026-12-01. It has
  four human `goal_reached` episodes, one each on `dev01`–`dev04`, sharing
  `human-complete-devtrain-s01`. All metadata marks capture valid. Videos and
  actions are 1:1 aligned (1,146 rows/frames total at 1920×1080/24 FPS), with
  contiguous frame indices/source IDs, strictly increasing timestamps, no
  reused frames, and zero input discards. Eight evenly spaced frames per clip
  visually show approach/pickup, carry, cube-on-button, and exit/goal
  progression. Targeted review around all eight use spans now supports at least
  one visually apparent pickup and one final cube-on-active-button state in
  each episode. A contiguous dev03 review brackets the visual inactive-to-active
  button transition at frames 190–191, while action row 191 is neutral; this is
  not a causal or engine-event label. Exact interaction counts and the reported
  failed-seat correction remain unverified. See the per-episode frame windows in
  `docs/reviews/puzzle_bc_dataset_statistics_20261201.json`.
  About 15–16 near-black startup frames occur at the beginning of each clip;
  the same 15–16-frame lead-in appears in each of the four Nov. 28 human
  training-candidate videos, so it is a consistent recorder startup fade. No
  trimming or event labels are proposed for this lead-in. The exact
  source-hash-pinned train-only proposal is
  `docs/proposals/puzzle_bc_human_complete_session01_addendum_20261201.json`;
  the user approved membership on 2026-12-01. The four clips are cached in
  `model_attempts/puzzle_bc_human_complete_session01_20261201/cache` and added
  as a distinct train-only group in immutable split
  `data/splits/puzzle-bc-dev-2026-12-v3.json`. Split validation resolves 29
  train episodes, one reused teacher validation episode, and no evaluation
  episodes. No model has been retrained. A sequential teacher-forced replay of
  the current v2 checkpoint on these future-train clips predicted 0/22 positive
  `use` ticks at the default decision; its `use` ROC AUC was 0.895, showing rank
  separation but not a usable operating point without many false positives at
  lower thresholds. This is diagnostic evidence only and must not be used to
  tune a threshold. See
  `docs/reviews/puzzle_bc_v2_on_human_session01_20261201.json`. The four
  recurrent phase boundaries have now been reviewed for the four session01
  clips and added to the versioned annotation map
  `data/annotations/puzzle_phase_boundaries_fullsplit_v3_reviewed_20261201.json`;
  the v2 map remains preserved. The new boundaries add visual phase supervision
  only and do not resolve exact interaction timing or the reported dev03
  realignment. Review evidence is in
  `docs/reviews/puzzle_phase_session01_boundaries_20261201.json`; the annotations
  for the four added clips were offline-validated against cache frame counts
  and the trainer contract.
  Commit `cbd5ee0` is pushed to the explicit organization topic branch.
  At the 2026-12-02 state checkpoint no new training had been run. Session02 and Assignment B are now recorded separately;
  the next-cycle decision is summarized in the active queue and below.
  Capture-time BSP hashes for these four clips are unavailable. The
  `cleanup.json` timestamp (15:51:17Z) predates the episode
  metadata timestamps (16:01:30Z–16:02:21Z), so that sidecar is not evidence
  for this batch. The post-capture retry at 16:04:44Z submitted input release,
  but Source gave no disconnect acknowledgement; a status query at 16:09:36Z
  returned no output. That session01 menu return remains unverified. A separate
  session02 recorder run later verified input release and Source-acknowledged
  menu return; Portal 2 remained running. The dataset count and action-span report is
  `docs/reviews/puzzle_bc_dataset_statistics_20261201.json`.
  Assignment A session02 produced four valid `goal_reached` episodes, one per
  `dev01`–`dev04`, from the separate `human-complete-devval-s02` sitting. The
  four 1920×1080 videos have 1,005 total aligned action rows, contiguous frame
  and source IDs, increasing timestamps, zero reused frames, and zero input
  discards. A sparse visual sample confirms broad cube/button-to-exit
  progression. Four pickup, five button-activation, and one button-release
  records were logged; the corresponding action labels contain 19 positive
  `use` ticks in eight spans. Event receipts are only candidate frame brackets,
  not exact causal labels or stable-placement outcomes. The session is kept
  completely out of training and phase-boundary annotation.
  The exact-hash validation addendum is
  `docs/proposals/puzzle_bc_human_complete_session02_validation_addendum_20261201.json`.
  It is cached with the preserved 24-entry base in
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261201_v4/base` and assigned
  `base`/`validation` in immutable split
  `data/splits/puzzle-bc-dev-2026-12-v4.json`. The v4 role-aware loader check
  confirms 29 train, five validation, and zero evaluation episodes; its
  phase-map entries for all four session02 clips are null. No model was trained.
  Assignment B then produced 12 capture-valid goal completions (one per four
  layouts and three intended focus categories), with 3,061 aligned action rows.
  Integrity checks found matching video/action frame counts, contiguous frame
  and source IDs, increasing sample times, and no frame reuse or input discards.
  The user approved the eight exact hash-pinned approach/pickup and carry/place
  clips train-only on 2026-12-02. Their verified cache is
  `model_attempts/puzzle_bc_human_skill_batch_session01_20261202/cache`; new
  immutable split v5 preserves v4 and registers them in a separate group.
  v5 verifies 37 train, five validation, and zero evaluation episodes. The
  v5-aligned phase-label map preserves every reviewed v4 boundary and adds
  null action-only entries for all eight approved clips; no phase boundaries
  were inferred for the skill-focused footage. It passed the trainer's frozen
  cache-group, membership, exact-key, and phase-boundary validation for all 37
  training and five validation episodes without changing the model or split.
  four `interaction_recovery`-intent clips show useful ordinary manipulation
  progression, but no clear failed interaction and correction; they are not
  recovery demonstrations and are not yet approved for training. A focused
  1-fps contact-sheet review also supports their pickup/button/exit progression;
  it does not establish exact action causality. Input release succeeded in all
  runs; menu return was
  verified in 10/12, while the first two Source acknowledgement timeouts remain
  unverified. A bounded offline code/artifact review found that cleanup sends
  `disconnect`, then polls the nonblocking netconsole for two seconds for a
  Source disconnect response. Both timeouts record `command_sent=true`, empty
  output, successful input release, and closed virtual devices. The later ten
  runs received the expected `Dropped <player> from server` response (preceded
  by a recurring Source warning). Evidence identifies a missing acknowledgement,
  not an input-release failure; it cannot establish whether the first two
  disconnects changed the rendered screen. No reproducible cause supports
  changing the timeout or cleanup code, and no new live run was made. Treat
  these two menu returns as unverified, but not a blocker to offline work.
  No training was run. The next recovery assignment is prepared below in the
  data plan. See
  `docs/proposals/puzzle_bc_human_skill_batch_session01_train_proposal_20261201.json`
  and `docs/reviews/puzzle_bc_assignment_b_membership_20261202.json`.
  The separate ordinary-manipulation versus recovery classification is in
  `docs/reviews/puzzle_bc_assignment_b_recovery_review_20261202.json`.
  The existing v2 CNN/GRU checkpoint was then replayed once on the four untouched
  session02 validation clips using action labels only, with no phase annotations
  or threshold tuning. On 776 usable frames it predicted zero positive `use`
  ticks against 19 labels and hit 0/8 encoded positive-use spans; semantic event
  recall remains unknown. Forward recall was 89.1%, left strafe 15.0%, and right
  strafe 21.4%; mouse-bin agreement was 36.5% dx and 29.0% dy. This is
  teacher-forced offline agreement, not gameplay or placement success. The fresh
  result supports collecting the missing corrective interactions before a
  bounded fit. A follow-up raw-score ranking check on the same frames gave
  ROC-AUC 0.893 and average precision 0.120 (4.9× the 2.45% positive-tick
  prevalence), but positive and negative scores overlap and the unchanged 0.5
  threshold still predicts 0/19 positive ticks. This is action-tick ranking on
  one small development-validation session, not semantic event recall or
  calibrated gameplay evidence; no threshold was searched or tuned. A repeat
  fixed-checkpoint audit measured action-span event recall 0/8, undefined event
  precision, raw Brier 0.0282 and fixed-bin ECE 0.0622. A non-selected inverse
  positive-weight transform had Brier 0.0228/ECE 0.0089 on the same small
  cohort; this is descriptive only. Candidate pickup receipts fell 0–2 frames
  after first use-span starts; activation receipts preceded second use-span
  starts by 4–10 frames, which is not causal alignment. The repeat ranking
  metrics were 0.8925/0.1201 versus the prior 0.89265/0.12019; the cause of the
  small difference is unverified. Full audit:
  `docs/reviews/puzzle_bc_v2_interaction_score_audit_20261202.json`.
- The 150-frame button feasibility proposal has completed visibility triage;
  all source hashes, frame counts, and selected-frame decoding were verified.
  The user approved the exact 11-train/4-evaluation video roles. A source-pixel
  annotation version reviews the 39 visible centers in enlarged crops decoded
  at native 1920×1080 or 1280×720. A permissive red-component centroid aided
  placement, with visual checks; median adjustment from the earlier coarse
  points was 5.1 source px (maximum 13.6). Typical estimated uncertainty is
  about 8 source px and up to 15 for difficult views. This aids point placement
  but may favor the color baseline. The fit keeps the 5 train and 2 evaluation
  session groups unchanged; the two-group holdout and repeated room geometry
  remain development-only. The 180-step source-pixel-label fit detected 7/7
  positives, localized 3/7 within 16 pixels at the 640×360 model-input scale,
  had 1/15 absent false positives, and median 2D center error 24.91 input px.
  The coarse-label v1 checkpoint scored 3/7 within 16 px and 0/15 false
  positives on the same source-pixel labels (median 23.51 px). The color
  baseline detected 4/7 positives, localized all four detections within 16 px,
  had 0/15 false positives, and median 2D error 1.205 px. The x/y replay is in
  `model_attempts/button_heatmap_feasibility_v2_xy_replay/evaluation.json` and
  `model_attempts/button_heatmap_feasibility_v1_on_v2_labels/evaluation.json`. A
  frame overlay shows six of seven learned predictions clustered at x=420–428
  despite labeled centers spanning x=418–460; those evaluation coordinates
  are all inside the train-center envelope (x=140–554, y=183–227). Thus simple
  coordinate extrapolation is insufficient to explain the misses. The absent
  false positive peaked at the top boundary. Seven positives across two eval
  groups do not establish a general failure mechanism. Decision: research-only; do not integrate or repeat on this holdout. See
  [`button_heatmap_feasibility_20261130_v2.json`](reviews/button_heatmap_feasibility_20261130_v2.json).
  `eval01` remains excluded.
- The existing CNN/GRU remains the learned baseline. Historical v2-checkpoint
  evidence on the former one-episode validation set remains 1/2 encoded
  interaction events after targeted weighting. At the 2026-12-02 pre-cycle
  checkpoint, no model had yet been trained using the v4 development-validation
  cohort. The paired v4/v6 cycle is now complete, but no learned manipulation
  success in gameplay was established at that checkpoint. A later bounded v6
  exploratory diagnostic has since produced one engine-confirmed learned cube
  pickup, but no button activation or puzzle completion; see the live evidence
  below.
  Split v2 has 25 train episodes and 12,647 usable action rows, with 76 `use`
  positive ticks (0.60%) across 52 spans. Split v4 has 29 train episodes and
  13,572 usable rows. Current split v5 has 37 train episodes and 15,227 usable
  rows, with 137 `use` positive ticks (0.90%) across
  76 contiguous action spans: 40 one-tick, 13 two-tick, 21 three-tick, and 2
  four-tick spans. These are button-action bursts, not independently verified
  interaction outcomes. The eight new Assignment B episodes add 1,655 usable
  rows and 39 positive `use` ticks; they remain one physical session on known
  ordinary starts. All four session01 episodes have `goal_reached` metadata.
  A train-partition-only v4/v5 coverage comparison found that v5 adds 211
  sequence-8 recurrent chunks, 165 `move_a` ticks, 115 `move_d` ticks, and 39
  `use` ticks relative to v4; the approved Assignment B group provides those
  165/115/39 positive ticks plus 1,094 forward ticks. Across v5, jump and both
  fire labels remain absent. The phase-supervised episode count stays at 18;
  all eight Assignment B clips contribute action-only supervision. These
  counts establish broader recorded lateral/interact actions, not better
  policy behavior. Full split/cache-verified profile:
  `docs/reviews/puzzle_bc_v4_v5_training_cohort_coverage_20261202.json`.
  The user reports that the dev03 recording includes a failed placement,
  corrective pickup/realignment, and later completion; exact event timing/counts
  are not event-logged. Validation now consists of the reused teacher episode
  and four session02 human episodes; v5 has no evaluation episodes. The next
  fit was gated on a reviewed, exact-hash-approved recovery batch. That
  dependency was resolved on 2026-12-04, and the planned paired v4/v6 training
  and fixed-decoder validation replay are now complete; see the active cycle
  result above. Session02 remains development validation, not independent
  evaluation. The 0.893 ROC-AUC and 0.120 average precision are the older raw
  v2-checkpoint action-tick ranking metrics; the new paired metrics are in the
  cycle review. Neither result establishes semantic event recall or gameplay
  success.
  Assignment A session01 remains approved, cached, and train-only; session02 is
  validation-only and excluded from training and annotation tuning. The four
  session01 clips add one
  ordinary-start solve on each known development layout, not within-layout or
  unseen-configuration diversity. A pre-fit sequential replay of the v2
  checkpoint on these four new episodes (925 usable frames; no checkpoint
  training overlap) predicted 0/22 `use` positive ticks and only 6/77 left
  strafe and 15/88 right strafe ticks, while forward recall was 487/572
  (85.1%). Mouse-bin agreement was 38.8% dx and 35.2% dy. This is screenshot-
  teacher-forced agreement on future training members, not held-out validation
  or closed-loop behavior; it reinforces the interaction/turning data gap but
  does not establish its cause. Full per-episode results are in
  `docs/reviews/puzzle_bc_v2_on_human_session01_20261201.json`. Spatial metadata
  remain sparse: v3 has
  five map labels; only 8/29 episodes have a configuration fingerprint, all on
  the pilot map (four distinct fingerprints), and 0/29 have a cached start ID
  or map hash. The four new clips have no capture-time BSP hash. Mouse action
  distribution and per-map coverage are recorded in
  `docs/reviews/puzzle_bc_dataset_statistics_20261201.json`.
- On 2026-12-04, the four Assignment B.2 recovery clips were approved for
  behavior-cloning train-only membership after exact source hashes were
  reverified. Their isolated cache group is
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261204_cycle/human_recovery_session02`;
  invalid dev01 capture remains excluded. Immutable split v6 preserves v5 and
  contains 41 train, five validation, and zero evaluation episodes. It has
  16,732 usable training rows; the v4 comparison cohort has 13,572. The
  v6-aligned phase map leaves the four new clips action-only. Membership and
  hashes are in `docs/reviews/puzzle_bc_human_recovery_membership_20261204.json`.
  The previously approved reacquisition cache was missing from external storage;
  its two hash-approved originals were reprocessed into the isolated cycle
  directory without changing v4/v5 artifacts.
- The controlled v4/v6 cycle completed on 2026-12-04 from the same frozen v2
  CNN/GRU/progress checkpoint, seed 20261204, fresh optimizer, schedule, fixed
  mouse bins, and unchanged 0.5 binary decoder. V4 used 29 training episodes;
  v6 used 41, adding eight approved skill episodes and four approved recovery
  episodes. Both used the same five v4 development-validation episodes; no
  evaluation or sealed data were loaded. V4 stopped after 7 epochs (best epoch
  5, total validation loss 2.9181, `use` loss 0.1346); v6 stopped after 14
  epochs (best epoch 12, total 2.6493, `use` loss 0.1083). On fixed-decoder
  replay, v4 predicted 0/21 positive action ticks and 0/10 action spans; v6
  predicted 5/21 positive ticks with one false positive, and overlapped 2/10
  recorded action spans. Both predicted spans are pickup-aligned: one on dev01
  and one on dev03; no placement-aligned second span was predicted on any of the
  four human validation maps. The first action spans fall within 0–2 frames of
  pickup receipts, while the second recorded spans fall 4–10 frames after
  button-activation receipts. These are candidate brackets, not causal timing.
  V6 raw score ROC-AUC/AP were 0.984/0.528 versus 0.974/0.305; Brier score/ECE
  were 0.0106/0.0287 versus 0.0127/0.0322. These are action-label results on a
  small reused development set, not semantic event recall or gameplay
  competence. Full evidence is in
  `docs/reviews/puzzle_bc_v4_v6_training_cycle_20261204.json`; checkpoints and
  full per-frame replay remain outside Git under
  `${SHIONN_ARTIFACT_ROOT}/puzzle_bc_dev_20261204_cycle/`.
  A subsequent fixed-decoder audit of all outputs on the same five episodes
  found movement F1 improved v4→v6 for forward (0.884→0.918), strafe-left
  (0.333→0.465), and strafe-right (0.539→0.611). Backward, jump, and portal
  fire have no positive labels in this validation set, so they cannot be
  assessed. Mouse decoded MAE improved 18.73→15.89 horizontal bins and
  7.70→6.83 vertical bins; median errors are 3→2 and 0→0 respectively. This
  is modest offline evidence only; it does not validate camera steering in
  gameplay. The expanded result is hash-pinned in the cycle review and its
  frame-level artifact remains outside Git.
- The matched v6/v7 cycle used 41 versus 43 approved train episodes, the same
  five development-validation episodes, seed 20261206, and fixed `use` threshold
  0.5. V7 best validation loss was 2.6783 versus 2.6860 for the reproduced v6
  arm. On replay, v6/v7 detected 4/21 positive action ticks each; false-positive
  ticks rose from one to two, so precision fell 0.80→0.67 and recall stayed
  0.190. Both predicted two spans and matched 2/10 labeled `use` spans. Ranking
  improved slightly (ROC-AUC 0.978→0.980, AP 0.444→0.501); Brier improved
  0.01097→0.01082 and ten-bin ECE changed 0.02825→0.02837. Matched span onset
  offsets were [0, 1] and [-1, 1] frames respectively. These spans are action
  labels, not semantic interaction events; the two added clips improved
  ranking but did not improve action recall at the existing decoder.
- A fresh lightweight readiness check after training found the Portal 2 process
  absent and no listener on TCP 8020. The bounded v7 diagnostic has not run.
  The exact user action required is to launch Portal 2 with `-netconport 8020`
  and leave it at the main menu; the single-chamber diagnostic can then use the
  existing guarded preflight and cleanup. No chamber was started in this
  readiness check.
- The first two bounded v6 live attempts failed the guarded mouse preflight:
  three left pulses yielded +92.71° and 0.00° despite focus being reported.
  Inspection showed that the runner did not refresh Gamescope's relative mouse
  grab before its response check, even though its existing recovery helper uses
  a workspace focus transition for this known focus-versus-grab mismatch. The
  preflight now refreshes that grab on the guarded Hyprland/Gamescope path and
  waits for stable `getpos` angles before applying test pulses. This is a
  targeted correction; those two earlier failures alone did not establish the
  exact cause.
- Two bounded live diagnostics then passed the corrected preflight twice, each
  measuring +4.0548° and -4.0548° from a stable 90° yaw baseline. The first
  five-second run issued 113 learned policy ticks, including 40 forward ticks,
  but no `use` and no puzzle milestone. The follow-up 20-second run issued 473
  ticks with the same v6 checkpoint and unchanged decoder; every action was
  applied, with zero focus losses or input-submission failures. The external
  puzzle-progress event stream recorded `cube_picked_up` at tick 135, following
  four consecutive learned `use` ticks; the phase head then switched to
  `carry_place`. It did not activate the button or complete the chamber. During
  all 334 ticks classified as `carry_place`, it issued no movement-key action
  (`move_w/a/s/d` all zero); mean `move_w` probability in that phase was 0.291
  under the unchanged decoder, and it did issue some mouse turns. A policy-freeze
  diagnostic occurred, but the run reached its 20-second limit. This is a
  first live learned pickup demonstration, not reliable pickup or learned
  carrying/placement. Both cleanup records verify input release, device detach,
  focus restoration, and Source-confirmed main-menu return; the Portal 2 process
  remained running. Logs, videos, and hashes are in the paired cycle review
  and under `model_attempts/learned_puzzle_bc_v6_live_diag_20261204_capture_refresh{,_20s}/`.
  The new user batch remains the next data priority: two behaviorally varied
  carry/place demonstrations per map, especially sustained movement while
  carrying, button approach, placement, and a visible missed-seat correction.
  The existing per-map queue, command forms, estimated effort, and acceptance
  criteria remain in `docs/DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`.
- The pre-registered one-attempt learned-policy diagnostic ran on 2026-11-30
  after user approval. It used the ordinary spawn, the v2 checkpoint and split,
  and no teacher substitution. The mouse preflight passed and the policy issued
  47 forward ticks and 51 nonzero mouse ticks in its first 6.2 seconds, then
  emitted idle decisions. It never predicted `use`; no pickup, button activation
  or goal event occurred. A `policy_freeze` diagnostic appeared at 7.25 seconds,
  but the runner kept idling until Hyprland focus moved to Code - OSS at 50.03
  seconds, when the guard stopped the attempt. Input release, device detach,
  focus restoration and Source-confirmed menu cleanup all succeeded; Portal 2
  stayed running. See
  `docs/reviews/learned_puzzle_bc_v2_live_diagnostic_20261130.json` and the
  hash-pinned media under `model_attempts/learned_puzzle_bc_v2_live_diagnostic_20261130/`.
  In response, `run_imitation.py` now has a conservative 10-second continuous-
  idle cutoff that records `policy_freeze` as the stop reason and enters the
  normal release/menu cleanup path. This code change was not tested or
  live-verified during that November 30 attempt. The later December 4 v6
  diagnostics and first learned pickup are recorded above.
- The missing named-start human recording was not found at the expected local
  root or external recording root during this continuation. No replacement is
  assigned; this does not block other data preparation.
- Repository stabilization remains time-boxed on
  `codex/shionn-data-first-20261130`. The inherited worktree is heavily
  modified (tracked edits/deletions and many untracked user/project files);
  those changes remain preserved and unstaged. Only reviewed coherent files
  were committed and pushed using the explicit repository URL; no broad
  staging, destructive cleanup, merge, or PR was performed. The
  configured `origin` has two push URLs, so continue to name the repository
  explicitly for pushes.
- The December 4 live authorization covered bounded v6 learned diagnostics.
  Two early attempts stopped at mouse preflight, then two attempts using the
  guarded capture refresh passed preflight and reached policy control. The
  longer run demonstrated a single pickup but no carry movement or placement.
  Any future run remains subject to explicit authorization scope and the
  existing input-release, device-detach, and menu-cleanup requirements. The
  November 30 attempt still establishes only an idle-policy failure signature.

## Verified capabilities and limits

| Area | Current evidence |
|---|---|
| Hybrid teacher | The frozen early-floor reference manifest is owner-local and excluded from this repository (SHA-256 `5dd3ebf58d880b1c2d27e2038be164f9eea9bdb7aba2f525e4fd30a5f6d6ae9f`) scored 4/6 across the Nov. 24 sessions, including 3/5 in the latest five-run batch. On the same `shionn_cube_button_v1` pilot, the Nov. 28 run `rPln9X` completed in 28.11 seconds; the next run `O856yr` picked up, released at tick 433, but stopped at `placement_visual_uncertain` after 19.51 seconds without confirmed placement. Both used the same frozen configuration, checkpoint, and recorded controller source fingerprints; their execution manifests differ only in `calibrate_puzzle.py`, which contains the supervisor cleanup change. Thus they are same-controller outcomes (one success, one failure), but two trials do not estimate reliability. `O856yr` used execution fingerprint `32315da3ff39c17934cc27809b75758426a7edb8c57fbae22f2ba6f7e14564be`. The historical reference manifest remains unchanged. The current separately pinned 35-file execution manifest is `5533a836ad2486104e19259531b1c12cfeacc68d20fcd7eb239119fac8807dcf`; it verifies the runtime and registered-start adapter. The no-exit reveal-branch run `cube_placement_reveal_20261128` stopped at tick 450 / 19.02 s on `placement_reposition_budget` before release. Log review found four `mouse_dx=-24` turns (ticks 419, 422, 425, 428), seven `mouse_dy=16` corrections (ticks 413, 416, 431, 434, 439, 442, 445), then two opposite camera corrections at ticks 448–449. The candidate center varied across x=0.444–0.748 and y=0.811–0.985 during the probe; the final cue was x=0.685, y=0.908, area 191 px². Sampled video shows the cube occluding most of the pad and a red portion at lower right, but does not prove candidate identity or exact action/frame timing. It does not establish that the reposition budget alone caused failure. See the follow-up review in `docs/reviews/teacher_placement_uncertainty_20261128.json`. The active goal authorizes bounded runs on this pilot and approved named-start variants without per-attempt approval. Keep each run within that scope; multi-map batches are not authorized. |
| Teacher failure modes | Pickup alignment/aim timeout; pad and carry cue loss during placement; exit reacquisition/view loss. In the latest Nov. 24 3/5 batch, two clean-input pickup-aim failures separated into an image-area gate miss and repeated vertical correction reversals; see `docs/reviews/pickup_aim_failure_audit_20261124.json`. The Nov. 28 `O856yr` attempt showed button activation and release while the cube was still held (events at ticks 358 and 360), then issued `use` at tick 433 with a small pad candidate (center x=0.455, y=0.971, area 147 px²) and held-cube glow of 82 px. The candidate disappeared by tick 438 and glow fell below threshold; no post-release activation or visual placement confirmation followed. At the release decision, candidate area was 147 px², below the 220 px² full-view gate; the direct-placement branch nevertheless accepted the aligned occluded-strip cue. Offline review of the final video frames shows the cube in the foreground while the pad is hidden near the lower edge; whether the cube rests on or beside the pad is unresolved. The run used the opt-in `direct_placement` path. This supports a placement/contact or post-release visibility failure, but does not establish that direct placement caused it. The evidence and next controlled comparison are in `docs/reviews/teacher_placement_uncertainty_20261128.json`. A frame-aligned center overlay of the no-direct reveal clip shows an abrupt image-region jump from tick 434 (x=0.481) to tick 436 (x=0.745) with little visible scene change. This supports unstable candidate localization; the marker cannot establish distinct physical targets because the pad remains heavily occluded. The current cue selects the largest red connected component without temporal identity association, while carry logic only resets its stability counter after a large horizontal jump; this is a plausible mechanism, not a proven cause. See `docs/reviews/teacher_placement_candidate_overlay_20261129.jpg`. A targeted Nov. 29 comparison stopped the 900 px² run at 892 px², while an opt-in 800 px² pickup-only run reached screenshot-based pickup confirmation. A carry-enabled follow-up at 800 px² stopped at `pickup_aim_lost_target` before pickup. This is one positive probe, not evidence of improved reliability; keep 800 experimental and see `docs/reviews/pickup_area_gate_live_review_20261129.json`. The opt-in 0.045 vertical aim deadband (default 0.035) remains untested live. |
| Perception | The original extent pilot found 18/18 visible cubes and localized 16/18 within 16 px at 640×360; it had 0/4 closed-door false positives but one open-exit false positive. A new offline frame-48 screen on four human-validated development layouts visually aligned the existing checkpoint with the cube in three views; `dev04` was below threshold and pointed about 150 px away. Selected `dev04` frames rose above threshold after the demonstration moved/turned, then fell below it when the cube was yellow on the button. Rough visual boxes show held-cube peak-to-center errors of 24–33 px despite scores above threshold. This is same-cohort replay, not autonomous reacquisition, independent generalization or a passed gate. Partial-occlusion coverage remains insufficient. Results are in `docs/experiments/cube_detection/README.md` and `docs/reviews/human_layout_validation_v1_audit.json`. |
| Learned navigation | Feedforward and GRU policies completed navigation test12 in a one-attempt screen; both timed out on test1 and test11. Puzzle learned policies advanced toward a closed exit without turning or using. No learned puzzle policy has demonstrated successful manipulation. |
| Puzzle data and learned manipulation | The original approved cohort remains four human `dev01`–`dev04` episodes plus 20 teacher episodes in frozen split v1 (23 train / 1 validation). The two supplemental human clips are user-approved for train-only use after exact raw hashes, ordered action rows, video frame counts, and cleanup were verified; they are isolated in cache group `human_reacquisition` and split v2 (25 train / 1 validation). On v2, the matched six-epoch baseline action loss was 1.313 and progress action-only loss was 1.304; phase accuracy was 99.3% on the same 707-frame validation episode. Both models missed both `use` positives. A targeted `use=5` fit produces one contiguous five-frame alert (rows 130–134) around the approach press at row 132; event-level it is one alert two frames early, with no extra press event, while the carry/place press at row 495 remains missed. The unweighted fit produces no alert; see `docs/reviews/puzzle_use_event_replay_20261129.json`. A separate frozen-state next-onset readout trained on 25 approved episodes and replayed all 710 validation frames from frame 0 emitted broad spans beginning 7 and 48 frames before the two presses, matching 0/2 events; the causal elapsed-time baseline also matched 0/2. A prior replay reset at the first action label and is explicitly superseded. The weighted action head remains best on this one screen at 1/2 presses. See `docs/reviews/puzzle_use_onset_readout_20261129.json`. A fit using reviewed phase boundaries for the new clips still misses both `use` rows, with mixed movement changes. Global balanced weighting on v1 recovered all forward positives but produced 107 false positives. `eval01` remains excluded. No learned pickup, placement, full-solve, or gameplay success is established; all checkpoints remain research-only. See `docs/reviews/puzzle_phase_fullsplit_20261129.json`, `docs/reviews/puzzle_phase_weighting_20261129.json`, `docs/reviews/puzzle_phase_human_v2_20261129.json`, `docs/reviews/puzzle_phase_useweight_20261129.json`, `docs/reviews/puzzle_phase_reviewed_labels_v2_20261129.json`, `docs/reviews/human_reacquisition_phase_boundaries_20261129.json`, and the approved addendum `docs/proposals/puzzle_bc_human_reacquisition_addendum_20261129.json`. |
| Learned carry steering | The readout remains offline. On six placement clips/261 frames it scored 42.9% agreement versus 84.3% for the bearing rule. The broader November 24 review-ready teacher index contains 5,927 carry action rows, including 25 negative-`mouse_dx` rows in four episodes: two in one fingerprinted placement-only episode and 23 in two legacy full solves plus one legacy placement-only episode. The legacy episodes have no configuration fingerprint; the indexed labels are development-review material and do not by themselves grant training approval or prove that each detected pad candidate is the correct visual target. The narrower fingerprinted full-solve fit subset still contains no trustworthy left corrections. This limits the old readout experiment, not meaningful learned manipulation or unrelated project work. |
| Awareness and memory | Existing learned components include an extent heatmap cube detector and recurrent policies. `puzzle_landmarks.py` has screenshot cues for pad/exit; `puzzle_skills.py` has a hand-designed interaction state machine. `visual_memory.py` tracks screenshot-derived object evidence, uncertainty, stale yaw and look-back direction. The selectable `MemoryAwareCubeCarry` (`--cube-visual-memory`) logs cube bearing/visibility/uncertainty/state alongside button memory and refreshes held-cube bearing only when the existing ring-continuity check supports it. The preceding telemetry-only integration passed 59 targeted offline tests across memory, carry and detector replay; it did not change actions. A later follow-up applies the memory variant’s 0.6 button-confidence floor consistently to carry steering and reacquisition while leaving the baseline floor at 0.0. Held-ring confidence 0.8 is an uncalibrated trust weight, not a probability. The existing button cue returned no candidate on frame 48 in all four layouts despite visible buttons; a relaxed offline color/component screen found one visually matching pad candidate in each start frame and no competing candidate in those frames. Selected-timeline screening also found visually judged aiming-reticle and exit-aperture components plus ambiguous candidates near interaction. A simple 2:1 width-to-height filter removes those two observed types while retaining the four start-view candidates in this small sample, but interaction detections remain ambiguous. Review of the selected candidate frames found that red cube-top details pass the shape filter, a distant pad can split into fragments, and close pad/cube/beam regions can merge; component area, 2:1 shape and cube-relative position do not yet justify a controller selector. No detector change is implemented or approved for control. A subsequent full-frame candidate-density scan covered all 1,198 frames in the same four clips: multiple red candidates fell from 335 frames to 54 after the shape filter, while remaining unlabeled and same-cohort; see `docs/experiments/cube_detection/button_timeline_full_20261128.json`. Contact sheets of all 54 multi-candidate frames show examples on the portal-gun area and cube surfaces alongside red button-pedestal components during interaction; the shape cue still does not identify the target object. In sampled `dev04` frames the existing cue first appeared at frame 192 after pickup. Two earlier one-off 24-step attempts confirmed pickup but neither reacquired the button. A controlled target-loss attempt then exposed a stale `approach_stop` diagnostic after one memory update; that stop was corrected. In a later early-handoff matched diagnostic, baseline `CubeCarry` stopped at `button_occlusion_budget` after 239 ticks without reacquisition. `MemoryAwareCubeCarry` reacquired the visually confirmed red pad at tick 239 after seven scan updates (confidence 0.8), continued, and timed out at 1080 ticks without placement or puzzle completion. In a repeat matched target-loss pair, the baseline induced loss and stopped at button_occlusion_budget at tick 239; MemoryAwareCubeCarry induced loss at tick 226, reacquired a screenshot-confirmed red floor pad at x=0.972, y=0.487, area 161 px² at tick 232 after six stationary scan updates, and continued to the 45-second limit at 1,069 ticks without placement. This replicates target reacquisition once but does not estimate reliability or demonstrate full-puzzle completion; evidence and media hashes are in docs/reviews/button_loss_probe_repeat_20261128.json. The one-time cube recovery-budget resume was not exercised in that live run. Details and hashes are in `docs/reviews/button_loss_probe_live_20261128.json` and `docs/reviews/button_loss_probe_early_memory_20261128.json`. `puzzle_progress.py` provides experimental recurrent phase conditioning. Generalized objective selection remains unverified. The active goal authorizes bounded runs on this pilot and approved named-start variants without per-attempt approval. Keep each run within that scope; multi-map batches are not authorized. |
| Chamber diversity | Four hash-pinned development layouts each have one standard-spawn human full solve; `eval01` remains held out. On 2026-11-29, setup diagnostics v9 showed the v4 Z 100.61068 request settling at floor Z 64.03125. V10/v11 exposed slow replies (~0.9 s each); the prior 2 s total pose window was too short. `registered_starts.py` now saves setup query transcripts and uses an 8 s bounded pose-stabilization window with each query capped at 2 s. Floor position [320, 697.778564, 64.03125] with yaw 270 passed two-sample restore and pre-recording verification on two separate map loads (v15/v16), with the current BSP hash matched. Focused ordered frames show both the red pressure plate and cube from this view, with open floor between them; the cube is partly behind the portal gun. The pose/view are ready for one human validation-candidate demonstration, but collision clearance and interaction reachability remain unverified until attempted. Yaw90 showed the exit; yaw0 was not visually assessed because that capture showed the terminal rather than the game. V11 cleanup acknowledgement timed out but a focused screenshot verified the menu; v12–v16 cleanup was Source-acknowledged. |
| Instrumentation | Synchronized video/actions, event logging, calibration, scoring, teacher indexing and input/focus telemetry are available. `CubeCarry` now records all accepted red floor-button components and the selected largest-area index in per-tick diagnostics; source inspection shows this does not alter action selection. This telemetry has not been live-verified. Engine events support reset, annotation and independent scoring; they are not policy inputs. |
| Run shutdown | Shared cleanup stops policy actions, releases inputs, detaches attempt-owned virtual devices, finalizes gameplay artifacts before menu return, and records cleanup separately. V11's Source acknowledgement timed out after input release/device-close; a focused screenshot verified the main menu and is saved at `model_attempts/registered_start_query_diag_v11/cleanup-recovery.json`. V12–v16 cleanup records are Source-acknowledged and verified. V13/v14 clips were capture-valid by timing but recorded the desktop terminal because Portal 2 was not explicitly focused; exclude them from visual or training evidence. V15/v16 were explicitly focused before capture. V17 reached `pickup_alignment_candidate` from `cube_floor_y697_yaw270_v7` after 59 policy ticks; no pickup was attempted. Cleanup sidecar and a main-menu screenshot verify return. See `docs/reviews/named_start_approach_v17_20261129.json`. The shared cleanup and named-start adapter focused suite passed 89 tests; issue #37 is Done. The latest batch fallback now attempts the menu return even when input release raises, and 32 focused cleanup/calibration tests pass. |

### Phase-conditioned imitation pilot — 2026-11-29

A matched offline run used 12 approved full-solve training episodes and one
existing held-out teacher episode. The phase-conditioned GRU reached 99.4%
phase accuracy on that single clip, but its action-only validation loss was
1.619 versus 1.611 for the matched GRU baseline. Carry/place dx-bin agreement
was 0.683 versus 0.660; dy agreement fell from 0.889 to 0.861. During the
exit phase it predicted 77 forward frames versus 32 labels, lowering raw
forward accuracy despite higher balanced accuracy. The held-out clip had only
two `use` labels and neither model predicted them. This is initial offline
evidence for phase recognition, not learned pickup/place competence or
generalization. The 11 approved placement-only teacher episodes were excluded
because the current auxiliary-label interface requires a full-solve phase
pair. Keep both checkpoints research-only. Full configuration, per-phase
counts, visual-label limits and hashes are in
`docs/reviews/puzzle_phase_pilot_20261129.json`.

An offline replay of `observe_floor_button` across all 1,198 frames in the four
human development clips returned candidates in 231 frames (19.3%). Both fixed
crop variants returned exactly the same detections; first detections occurred
at frames 179, 123, 229 and 106 for `dev01`–`dev04`, although the button was
visible in each start view. This follows human-controlled trajectories and has
no per-frame visibility labels, so it measures neither accuracy nor autonomous
discovery. Visual inspection found each first returned center on the red pad
assembly, but three detections were clipped or heavily occluded; this does not
establish pad-center accuracy. At the last detected frame, two candidates
overlap clipped pad rims and two are ambiguous in cube/pad overlap. These
selected frames still do not label intervening detections. The per-frame
results are in
`docs/experiments/cube_detection/button_cue_full_timeline_20261128.json`.
Approximate frame-48 assembly/red-top boxes with video hashes are preserved as
development-only labels in
`docs/experiments/cube_detection/button_start_frame_visual_labels_20261128.json`;
they are not training-approved or a detector benchmark. Four sampled cue-gap
frames show the pad partly visible but occluded in `dev01`/`dev03`, and out of
view in `dev02`/`dev04`; these selected frames motivate both improved pad
perception and memory, but do not label whole gaps or prove autonomous
reacquisition.

A component-level review of 11 selected interaction frames further separates
button fragments from cube-top and foreground distractors. A visible distant
pad produced two separate red fragments in `dev01` frame 101; close-up boxes
were usually clipped, occluded, or mixed with the cube, beam, or foreground,
and none supplied a clean button-center bearing. The source-hash-pinned labels
and numbered contact sheet are in
`docs/experiments/cube_detection/button_candidate_visual_review_20261128.json`
and `.jpg`. This selected same-cohort review supports candidate-identity and
occlusion as current cue limitations; it does not measure precision/recall or
justify a control change.

The existing extent-cube checkpoint was also replayed over all 1,198 frames.
It exceeded its uncalibrated 0.5 threshold on 700 frames; `dev04` was above
threshold on 139/304 frames and first crossed it at frame 91. The final
above-threshold frame in each clip was a cube-absent exit view with an
edge-position prediction (about 0.55 confidence). These four selected visual
negatives reinforce the known open-exit false-trigger risk but do not measure a
general false-positive rate. Approximate frame-48 horizontal cube labels put
the prediction within 16 pixels in `dev01`–`dev03` and about 150 pixels away in
`dev04`; the error estimate is only horizontal and same-cohort. Full outputs
and selected labels are in
`docs/experiments/cube_detection/cube_extent_full_timeline_20261128.json` and
`docs/experiments/cube_detection/cube_extent_visual_review_20261128.json`.
Ten event-selected pickup/activation screenshots also show the cube, but
pickup-receipt frames still appear pre-lift and activation-receipt frames retain
a visible carry beam; exact event-to-render alignment and stable release are
not established. The intentional `dev03` corrective pickup remains visible in
the review data with its held-versus-resting state marked uncertain.
The timing audit found frame receipt inside adjacent input-snapshot bounds on
1,191/1,198 rows; median receipt-to-snapshot-start ranged from 9.7 ms in
`dev01` to 28.7–29.4 ms in the other clips. Snapshot bounds do not expose
individual event times, and frame receipt is not camera exposure. This
quantifies residual label timing uncertainty without supporting a fixed action
shift; see `docs/reviews/human_layout_validation_v1_timing_20261128.json`.

The latest offline-only instrumentation change adds raw floor-button candidate
geometry, component area, and confidence to `MemoryAwareCubeCarry` diagnostics
before the 0.6 trust gate. It does not change control actions. The settled
memory attempt logged raw candidate diagnostics but did not activate
reacquisition. A subsequent early-handoff run did: at tick 238 its edge
candidate had confidence 0.507 and remained below the gate; at tick 239 a
candidate at x=0.976, y=0.452 had confidence 0.8 and became trusted. The saved
video at approximately 10 seconds shows the red floor-button pedestal at that
right-edge location, visually confirming target identity. The scan needed
seven active updates. The controller continued after reacquisition but timed
out at 1080 ticks without confirmed placement or puzzle completion. The matched
baseline stopped at `button_occlusion_budget` without reacquiring. This is one
matched diagnostic pair, not a reliability estimate or evidence of full-puzzle
benefit; details and hashes are in
`docs/reviews/button_loss_probe_early_memory_20261128.json`. An offline code review also found that the
reacquirer consulted a look-back direction that `advance()` reverses after each
mouse update, which can make a remembered-target scan alternate directions.
The current code latches its starting direction and uses a bounded four-phase
stationary sweep. This correction was present in the early-handoff run that
reacquired the button once; the single result cannot isolate the contribution
of direction latching from the other controller changes. The selected runner
passes through `MemoryAwareCubeCarry`, and per-tick JSONL retains both
actions and policy diagnostics; the latched scan-origin direction is now logged
for the next approved evaluation.

The selectable memory variant now also overrides the base approach recovery
after a previously stable cube detection is lost: it performs a bounded,
stationary screenshot search for up to 48 updates and returns to the base
approach behavior when a candidate reappears. Initial search remains unchanged.
An offline code-path review found that the inherited button-missing budget
stopped the carry controller before its advertised 48-update button scan could
finish. The memory variant now resumes only from that specific
`button_occlusion_budget` stop and continues its own bounded scan; other stop
reasons and near-placement handling remain unchanged. The early-handoff button
reacquisition path has now been exercised once and visually confirmed as
described above. Cube reacquisition and broad reliability remain unverified.
The variant is isolated from the frozen teacher. New cube-policy attempt logs also record the memory flag,
checkpoint SHA-256, and runner/controller source hashes; existing logs are not
retroactively fingerprinted. `scripts/analysis/analyze_visual_reacquisition.py`
is now available to summarize logged scan intervals and cue-return events. A
replay of the four historical baseline/memory logs recovered both old
24-update button searches as 24 mouse-only stationary ticks, taking about one
second each and ending without a cue return. In the v2 memory run, the first
trusted button cue appeared at tick 51 (2.12 s). Those logs predate cube-memory
diagnostics, so they cannot evaluate the new cube search.

### Current-source controlled memory comparison — 2026-11-29

A fresh standard-spawn pair used the same pilot checkpoint
(`e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46`),
installed BSP (`d60fee0165612e5d38d10e06430e591aaa4fcbfe13c014a5ca72da5e724f7360`),
1920×1080/24 FPS capture, pickup/carry flags, confidence threshold, mouse
preflight and controlled button-loss probe. Both runs had zero focus losses and
injection failures and verified their main-menu cleanup.

The `CubeCarry` baseline received the external `cube_picked_up` event at tick
146; its screenshot pickup detector first logged `lift_seen` at tick 150. It
tracked the button, lost it at tick 207 after the bounded probe, and stopped at
`button_occlusion_budget` on tick 221 without memory reacquisition.
`MemoryAwareCubeCarry` received the external pickup event at tick 150 and
visually confirmed lift at tick 155. Its cube-memory search was suppressed
during the local pickup window on ticks 146–160; no `pickup_visual_uncertain`
stop occurred. After button loss was confirmed at tick 235, memory searched for
seven updates (ticks 235–241). At tick 242 it trusted a candidate at
`(0.979, 0.496)`, area 105, confidence 0.70. The saved video shows the red
button/pedestal at that far-right location. The controller continued to the
45-second limit (1,071 ticks); the game logged transient button activation and
release at ticks 422 and 428 while the cube was still held, but no stable
placement or full solve. This verifies the current button reacquisition and
pickup-window deferral once; it does not verify cube-search recovery, reliability
across layouts, or a full manipulation benefit. Keep issue #36 In Review and do
not promote. Full hashes and logs are in
`docs/reviews/memory_aware_current_livepair_20261129.json`; the reacquisition
frames are in
`docs/reviews/memory_aware_reacquisition_current_livepair_20261129.jpg`.

### Cube-loss probe false-positive audit — 2026-11-29

The first controlled cube-loss pair logged `cube_target_reacquired_after_loss`
for both `CubeCarry` and `MemoryAwareCubeCarry`, but visual review found the
blue-centered cube left the image around 2.4–2.5 seconds and never returned in
either video. Both detections were a bottom-edge heatmap candidate near
x=0.819, y=0.967 with confidence about 0.50 and no blue-component pixels. The
probe had treated this as a cube. Reacquisition now requires confidence ≥0.55,
blue-component area ≥12 px², three consecutive observations, and a controller
search state. The focused offline suite passed 80 tests. In the follow-up
memory run the candidate was rejected and no visible cube return occurred;
the matched baseline stopped before the induced loss, so the pair does not
compare recovery. No cube reacquisition is verified. The probe results,
visual findings, fingerprints, and cleanup records are in
`docs/reviews/cube_loss_probe_live_review_20261129.json`. Keep issue #36 In
Review and do not promote.

An earlier attempt was interrupted during the user's simultaneous human
recording. It released inputs and detached its virtual devices, but the runner
and fallback both lacked a Source disconnect acknowledgement. The run's cleanup
sidecar records failure. Subsequent user recorder sessions and the later
controlled pair each obtained a Source menu acknowledgement; this does not
retroactively convert the interrupted attempt into a verified cleanup. The
event and exact failure are tracked in issue #37.

## Architecture status

The current cube-button teacher combines the learned cube extent detector with
hand-written screenshot-based approach, pickup, carry, placement, exit and
recovery rules. `scripts/diagnostics/run_registered_start_teacher.py` routes
the runner's existing named-start hook and verifies both the preserved historical
reference and the complete current execution manifest. It
now adds the selected start/configuration fingerprints and, when `--map-bsp` is
supplied, the installed BSP path/hash to attempt metadata. The
runner now has opt-in pickup-area and vertical aim-deadband parameters (defaults
900 px² and 0.035); the current execution manifest also pins an explicit,
BSP-checked adapter opt-in for bounded autonomous pickup from registered
development starts on `shionn_cube_button_v1` only. The adapter requires a
matching BSP pin, close-in pickup flags, and a 45-second maximum; placement
remains disabled in this mode. Thirteen
focused tests pass, but the new start mode has not been live-verified. The
default original-spawn restriction and historical teacher reference remain
unchanged. On 2026-11-29, named-start run v17 reached `pickup_alignment_candidate`
after 59 policy ticks (16 forward updates), with no pickup. Video shows the cube
near the player and the button visible; this supports approach access but does not
verify collision clearance, pickup, or full reachability. Cleanup was verified.
The general imitation stack has CNN and optional GRU policies,
multi-action heads, visual-goal conditioning and recurrent memory. Those
components are implemented, but their integration and live success vary by
task; the puzzle hybrid remains the only configuration with repeated
end-to-end puzzle completion. No reinforcement-learning environment/trainer
is currently verified: reset, observation, action, reward and termination
interfaces need an explicit throughput and correctness audit before RL.

The human `record_dataset.py` path can restore a registered start and write
map/config fingerprints, session identity, and training-pending metadata;
`record_recovery.py` can also record the installed BSP fingerprint for named
starts. Both reject a BSP mismatch when the start record includes
`map_bsp_sha256`. The paired-collection `register` command now requires the
installed BSP and stamps this pin into newly generated records. The dataset
diagnostic setup check remains ordered-frame and stays outside training roots.
All six start entries in the three active registered-start manifests are still
development-pending and unpinned.
The failed live Z verification shows that registration alone does not establish
a collision-safe start. The older Nov. 24 restore log lacks an installed-BSP
hash, so it cannot resolve the Z mismatch or establish that the same BSP was
used on both dates.

Keep the deployed decision contract visual-only: pixels, screenshot-derived
features, prior actions and internal memory. Privileged events/coordinates may
be used only by the external harness for setup, supervision, reset, reward and
evaluation.

## Immediate direction

Advance complementary workstreams: (1) preserve the teacher and address a
specific gameplay failure only when a proposed change can be compared; (2)
integrate and measure object awareness, memory and reacquisition; (3) establish
map-bound named starts and collect spatially diverse demonstrations; and (4)
train meaningful learned manipulation. The first hash-approved recurrent
imitation baseline is now measured offline, but sparse action positives and one
validation session leave its behavior unproven. The four
development layouts each now have one valid human full solve with ordered
capture and matching BSP fingerprints. This validates their mechanics from the
standard spawn, while reset repeatability and varied starts remain unverified.
The attempted registered pose failed the live Z gate and was not recorded.
Keep the fifth map held out. Missing left-turn labels do not block unrelated
work.
Prioritize small reversible changes and verify live behavior before claiming
capability.

Evidence: [cube-button operating history](guides/CUBE_BUTTON_PUZZLE.md),
[teacher/data index and analysis](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md),
[cube detection pilot](experiments/cube_detection/README.md),
[program architecture](architecture/PROGRAM_GUIDE.md),
[recurrent policy contract](architecture/RECURRENT_IMITATION.md),
[visual-goal implementation](architecture/VISUAL_GOAL_IMPLEMENTATION_2026_11_15.md),
The associated run-level teacher summaries and steering comparison remain
owner-local artifacts and are excluded from this publication; these historical
counts are not a reproducible current baseline.

### Memory-aware carry live comparison — 2026-11-28

One exploratory matched pair used the same map (`shionn_cube_button_v1`),
checkpoint (`e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46`),
and standard spawn. Both attempts stopped at `pickup_visual_uncertain` after
about 8.2 seconds, with no completed puzzle progress. The memory run logged 198
ticks; cube reacquisition ran for 32 stationary mouse updates from tick 166 to
198, then the inherited local pickup uncertainty stop ended the attempt. No
button reacquisition occurred. In the baseline, the external puzzle event
reported `cube_picked_up` at tick 167, but the screenshot policy did not confirm
the lift before stopping. These single attempts are exploratory, not a
reliability estimate or proof of a memory benefit.

Review of the paired logs found the memory scan starting while the local pickup
controller was in its confirmation window (`near_frames > 0` / `pickup_wait`),
overriding its local action. `MemoryAwareCubeCarry` now defers cube scanning
through that window; focused offline tests cover local confirmation and the
post-use visual receipt window. The corrected
`scripts/analysis/analyze_visual_reacquisition.py` reads cube scan fields from
the parent memory record and reports when a base policy stop interrupts a
scan. Reanalysis reports 32 active scan ticks ending in
`interrupted_by_policy_stop` (`pickup_visual_uncertain`); baseline had no
memory scan. Sixty-two focused tests pass. This code correction has not been
live-compared. Portal 2 was returned to the main menu after the baseline; no
further chamber was entered.

A later settled matched pair on the same `shionn_cube_button_v1` pilot used the
same checkpoint, BSP, 24 Hz capture profile, and 3-second countdown and
post-preflight settle. Baseline confirmed pickup at tick 149 and stopped at
`placement_pose_candidate` after 436 ticks; `MemoryAwareCubeCarry` confirmed
pickup at tick 251 and stopped at the same stage after 603 ticks. The memory
run logged 389 trusted button-cue ticks and 454 raw candidate ticks, but its
button-memory reacquisition state never activated. Neither run completed
placement or the puzzle, so this comparison does not demonstrate a memory
benefit. Both runner exits verified the main-menu cleanup. Full hashes and
attempt paths are in `settled_matched_pair_20261128` in the review JSON.

Raw attempt logs and videos are under
`model_attempts/live_verification_memory_20261128/{memory,baseline}/`;
the offline summary is `docs/reviews/memory_aware_carry_live_20261128.json`.

### Pickup-area gate live check — 2026-11-29

The frozen-reference attempt stopped at `pickup_close_view_lost` on tick 133
when the local cube cue measured 892 px² against its 900 px² gate; the final
video frame still shows the cube. A current-source, pickup-only attempt with
the opt-in 800 px² gate reached `pickup_visual_confirmation`: after one `use`,
the held-cube glow was 52 px, the lift cue persisted for five frames, and the
independent VScript event log recorded `cube_picked_up` at tick 146. A
carry-enabled attempt at 800 px² then stopped at `pickup_aim_lost_target` on
tick 99 before pickup. A later 800 px² carry attempt recorded pickup at tick
132, two brief button activation/release cycles, then stopped at
`button_occluded_near_placement` with the cube held. The opt-in local-aim flag
was enabled but had zero active ticks, so it did not cause that progress. All
four attempts verified input release, recording finalization, device detach
and main-menu return. Keep the frozen 900 px² configuration unchanged. This
does not estimate reliability or establish stable placement. The comparison's
fingerprints, hashes and exact limits are in
[`pickup_area_gate_live_review_20261129.json`](reviews/pickup_area_gate_live_review_20261129.json).

### Held-cube edge-contact release guard — 2026-11-29

Two immediately preceding memory-aware attempts further distinguish near-pad
activation from placement. The carry-only attempt picked up the cube at tick
145, then the independent event trace logged three brief button
activation/release cycles (ticks 348–350, 395–396, and 419–420); it stopped at
`placement_pose_candidate` with placement disabled. The release-enabled attempt
also picked up at tick 145 and logged transient button activation/release
between ticks 361 and 403, then stopped at `placement_reposition_budget`.
Both attempts issued only the pickup `use` at tick 144, so neither issued a
placement release or verified stable placement. Both returned to the main menu
with cleanup verified. These sequential diagnostic runs are not a matched
comparison; the events do not establish pad centering or a memory benefit. See
[`memory_aware_placement_followup_20261129.json`](reviews/memory_aware_placement_followup_20261129.json).

A release-enabled memory-aware trial showed why transient yellow pixels are not
enough to authorize placement: the detector counted the held cube's yellow
ring (818 pixels, center x=0.499) as activation while its selected red cue was
at x=0.624. The video shows the cube released off-center and falling to the
floor beside the actual pad. A proximity veto previously required a large red
component and missed this fragmented cue. Non-staged `--cube-place` runs now
enable the veto by default; if the pad and activation centers differ by more
than 0.12, held contact cannot trigger release, regardless of component size.
The attempt metadata records the effective setting. The focused carry and
memory suites passed 59 tests after follow-up changes. A guarded live attempt made no placement release
and stopped with the cube held at `placement_reposition_budget`; its contact
counter stayed at zero, so it confirms the effective configuration but does
not demonstrate the veto firing or placement success. The temporary continuity selector
was discarded after live evidence showed it could preserve an off-center red
component. Centering the cube over the pad and reliable pad identity under
occlusion remain unresolved. See
[`carry_edge_contact_guard_live_review_20261129.json`](reviews/carry_edge_contact_guard_live_review_20261129.json).

### Early carry correction and memory stop handoff — 2026-11-29

The existing bounded one-turn/one-lateral-pulse correction is now exposed as
opt-in `--cube-early-carry-correction`, and attempt metadata records the
setting. After the right strafe, the controller now keeps the baseline 0.14
carry offset instead of narrowing it to 0.07 and continuing yaw from the
fragmented cue. A first live run at tick 295 turned +28 and issued one right
strafe at tick 298, but ended at `carry_correction_repeated_occlusion` while
memory search had just started. The memory controller now clears that specific
base stop. In a retry it continued to the 45-second limit with 174 scan updates
across 44 reacquisition intervals. Visual review found the recurring red cue
consistent with the pressure-button fragment; its center remained obscured.
The cube stayed held and was not placed. A run with the post-strafe baseline
offset reached a visually close pose, with the cube overlapping the pad's left
edge while tethered, then stopped at `placement_reposition_budget` without
release; physical contact was not confirmed. This shows the memory handoff and the opt-in correction run,
not an aligned cube, reliable reacquisition across starts, or a placement
benefit. See
[`early_carry_correction_memory_resume_20261129.json`](reviews/early_carry_correction_memory_resume_20261129.json).
