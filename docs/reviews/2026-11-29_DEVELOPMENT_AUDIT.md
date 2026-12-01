# SHIONN Development Audit — 2026-11-29

**Scope:** read-only reconstruction of the Nov. 29 development session, based on repository artifacts, GitHub issues/project, current source and the available local conversation-history index. No implementation, training, gameplay, recording, or data collection was performed for this audit. The development goal remains paused at the user's request.

## Evidence labels and limits

- **Verified:** directly supported by a file, hash, log, video/review artifact, issue, or locally recorded user message.
- **Interpretation:** an assessment from the verified evidence.
- **Reported:** present in session notes/history but not independently reproducible from the preserved artifacts.
- **Unknown:** the relevant history or measurement is absent.

The checkout has no Nov. 29 commit. `git status` reports 330 changed paths; `git diff --stat` reports 146 tracked paths changed, +3,827/−14,034 lines. The tree therefore contains a substantial amount of uncommitted work from earlier dates as well as today. File mtimes and same-day experiment references identify today's work, but cannot prove authorship or exact start/end times for every change. The report attributes an item to today only where same-day artifact evidence supports that attribution. Times below are local Europe/Bratislava (UTC+1) unless marked UTC.

## 1. Executive summary

### Assessment

| Question | Finding |
|---|---|
| What was accomplished? | A repeatable BSP-pinned named start reached an approach-alignment state; the attempt cleanup returned to the menu. Shared cleanup was hardened and offline-tested. A paired live probe demonstrated one screenshot-based **button** reacquisition. Two new user demonstrations were approved for train-only use, a v2 development split was created, and several controlled offline imitation comparisons were completed. |
| What materially improved SHIONN? | Reproducibility, failure attribution, attempt cleanup, train-only data quantity (+2 clips), and evidence about sparse interaction labels improved. One bounded memory-aware visual behavior was demonstrated live. |
| What did not change? | No full-puzzle solve is documented today. No successful stable cube placement, sustained button activation, exit traversal, or end-to-end completion was achieved today. No learned component was placed in the live control loop. The frozen teacher's demonstrated full-solve record remains the earlier 4/6 historical result (and 1/2 on Nov. 28), not an improved Nov. 29 result. |
| Did actual gameplay capability improve? | **Narrowly:** the memory-aware controller reacquired a visually occluded pressure-button/pedestal candidate once and continued running. A safe named start gave the controller a new reproducible approach entry point. No reliable manipulation capability or full-puzzle success rate improved. |
| Is the learned agent closer to autonomous manipulation? | **Slightly closer in data and diagnosis, not in demonstrated behavior.** Two clips added training coverage and exposed a specific interaction-label gap. All learning remains offline, one-episode validation is reused, and no learned pickup/carry/place behavior has been shown. |
| Was ~12 hours justified? | **Partly.** Cleanup reliability, a reproducible start, user demonstrations, and one verified reacquisition are durable outputs. The high effort spent on repeated fixed-start placement/correction probes and repeated single-holdout ablations produced little actionable improvement. Research value is real but materially below the time spent; gameplay and learned-control progress were low. |

**Interpretation:** Today's engineering readiness improved more than SHIONN's puzzle-solving ability. The best concrete gameplay gain is one visual button reacquisition, not placement. The central March objective—meaningful learned manipulation across more than one fixed start—remains far away in demonstrated capability.

## 2. Chronological timeline

Times use artifact mtimes, UTC timestamps embedded in logs, and available conversation history. Where phase boundaries are inferred, they are estimates, not stopwatch records. “Effort” is approximate elapsed/active allocation, not a recoverable time tracker.

| Approx. local time | Objective and reason | Work / experiments | Result and decision | Limits / effort |
|---|---|---|---|---|
| 13:25–15:00 | Diagnose target loss and memory behavior on the pilot after prior Nov. 28 failures. | Interrupted baseline; logger error and stale-frame retry; matched CubeCarry vs MemoryAwareCubeCarry button-loss probe; additional induced cube-loss probes. | Matched pair: baseline stopped after button occlusion; memory controller reacquired a button/pedestal candidate after 7 updates (tick 242), then timed out. The two consensus cube “reacquisitions” were later found false positives; strict review did not verify cube recovery. | Useful one-off button reacquisition. No pickup/placement or full solve. About 1.5 h including troubleshooting/retries. Evidence: `docs/reviews/memory_aware_current_livepair_20261129.json`, `docs/reviews/cube_loss_probe_live_review_20261129.json`. |
| ~14:25–15:00 | User-provided demonstrations during session. | Two user-recorded full solves on `shionn_cube_layout_dev01` and `dev02`; approved exact recordings for development train-only use after approval request. | Captures are ordered and hash-pinned; both goal-reached. V2 split grew from 24 to 26 episodes, 23→25 train; validation remains one teacher episode. | Adds only two same-session clips; no new independent evaluation split. The four prior dev01–04 clips are Nov. 28 and remain train-only. About 0.5 h of operator recording, not agent effort. |
| ~15:00–16:50 | Test whether visual phase supervision and action reweighting improve behavior cloning on available puzzle demos. | Trained paired recurrent baseline/progress models on v1, then v2; reviewed/added visual phase boundaries; ran global and `use`-specific class-weight ablations; evaluated on the same held-out teacher clip. | Phase classification was ~99% on the clip, but action changes were mixed. `use=5` recovered one approach press as one contiguous event (2 frames early) but missed carry/place; 4 frame-level false positives were one contiguous event, not four distinct presses. The next-onset readout matched 0/2. All checkpoints retained as research-only. | Single reused validation episode; no gameplay. Approximately 2 h active training/review, exact GPU wall time not consistently recorded. Artifacts: `docs/reviews/puzzle_phase_*_20261129.json`, `docs/reviews/puzzle_use_onset_readout_20261129.json`. |
| ~16:50–18:10 | Establish named-start reset and recording repeatability. | Setup diagnostics v9–v16; query/stabilization changes; focused screenshots; repeated BSP-pinned pose across two fresh map loads. v13/v14 captured desktop terminal, not Portal 2, and are excluded. | `cube_floor_y697_yaw270_v7`, position `[320, 697.778564, 64.03125]`, matched across v15/v16 and visible cube/pad in focused ordered frames. | Reproducibility of a pose is demonstrated; collision clearance and interaction clearance are not. Approximately 1.3 h including failed setup diagnostics. See `docs/reviews/registered_start_candidate_v15_v16_20261129.json`. |
| ~18:10–19:20 | Test reaching and picking up the cube from named start / tune pickup evidence threshold. | v17 approach; 900 px² default gate; 800 px² pickup-only probe; 800 px² carry-enabled follow-up. | v17 reached `pickup_alignment_candidate` in 59 ticks, 16 forward updates, no pickup. 900 threshold stopped at observed 892 px². 800 pickup-only run reached screenshot pickup confirmation. Carry-enabled run lost the target before pickup. | Start has approach access but not verified interaction clearance. One pickup probe is not repeatability. Approximately 1 h. See `docs/reviews/named_start_approach_v17_20261129.json`, `docs/reviews/pickup_area_gate_live_review_20261129.json`. |
| ~19:00–21:35 | Diagnose close-carry/button occlusion and try placement corrections. | Local aim, memory-aware carry, edge-contact guard, early pad correction, memory resume, post-strafe offset trials. Multiple fixed-start runs. | Pickups occurred in several runs; visual button loss and transient activation/release while cube was held were logged. Some memory scan continued, including 174 updates over 44 intervals, but no stable placement or post-pickup `use` occurred in placement-enabled runs. Edge-contact guard did not activate. | Repeated attempts ended at occlusion/reposition/recovery limits. No placement result. Incremental conclusions: the view is ambiguous and candidate identity/occlusion remain weak; current evidence does not identify one successful correction. About 2.5 h. Reviews: `memory_aware_placement_followup_20261129.json`, `carry_edge_contact_guard_live_review_20261129.json`, `early_carry_correction_memory_resume_20261129.json`. |
| ~21:00–22:00 | Review button detector data needs; investigate a bounded heatmap dataset and readout alternative. | Reviewed candidate frames qualitatively; assembled a hash-pinned proposal of 15 clips / 150 sampled frames; trained/replayed a frozen-state use-onset readout. | No safe simple component filter emerged under split/merge/occlusion. Proposal remains pending user approval, not trainer-ready. Readout alerted broadly and matched 0/2 presses. | No detector training; no independent event timing validation. About 1 h. See `docs/proposals/button_heatmap_data_proposal_20261129.json` and `docs/reviews/puzzle_use_onset_readout_20261129.json`. |
| ~21:00–22:05 | Complete cleanup/runner fallback and update queue; user also requested document review/fixes. | Cleanup fallback changed to attempt menu return even when input release fails; tests/comment reported; adapter opt-in for bounded pickup added and tested. Maturita document fact-check/fix work occurred during this same broad period per conversation history. | Cleanup change has offline tests only for latest fallback; issue #37 closed based on previously verified menu-return run plus documentation/code evidence. Pickup adapter has no live verification. | Exact overlap/time spent on Maturita work is unknown; task is outside SHIONN and consumed some session capacity. Maturita change files are not identified here, and no audit claim about their correctness is made. |
| ~22:05–22:35 | Final work before user paused goal and requested audit. | Latest action plans/current-state docs changed; final use-onset review; registered-start runner/adapter safeguards. | Documentation states user-reported named-start recording is missing from expected output root; no repeat assignment should be issued until artifact is located. | User explicitly paused the active goal before requesting this audit. No development continued for this report. |

**Periods of waiting/external dependency:** user recording time; user approval for train-only cohort; availability/focus of Portal 2 and netconsole; desktop use for Maturita document. They are distinguishable from code or training time only approximately. Exact 12-hour work-time accounting is unavailable.

## 3. Implementation audit

No Nov. 29 commit exists; all following changes are uncommitted. Mtimes and review records support same-day activity. A full source diff is too broad to attribute every line confidently, so this table groups significant same-day changes.

| Area / files | Previous → new behavior | Evidence and verification | Active use / actual effect / risk |
|---|---|---|---|
| Cleanup and runner fallback: `gameplay_cleanup.py`, `calibrate_puzzle.py`, `run_imitation.py`, `tests/test_gameplay_cleanup.py`, related tests/docs | Cleanup now preserves per-command console and virtual-input release results; structured failures propagate to outer step status; batch fallback attempts Source `disconnect` even if replay-input release raises; cleanup keeps release/menu outcomes separately. | Focused suites reported 32 tests late day; prior live attempts v17 and matched-pair runs had verified cleanup. `#37` closed. The latest fallback itself was not live-tested. | Durable infrastructure; likely reduces unattended cleanup risk. Does not improve policy behavior. Added branching/status complexity but bounded and tested. Do not generalize the latest code path to live-verified status. |
| Registered starts and recorder: `registered_starts.py`, `record_dataset.py`, `configs/cube_approach_starts_v*.json`, `tests/test_registered_starts.py`, `tests/test_record_dataset.py` | Added query transcripts/stabilization controls, BSP fingerprint validation, ordered-frame requirement and setup-only recording isolation; added/used exact named start. | v15/v16 repeat restore and visible scene; v17 reached close approach. Focused tests reported 13 for adapter. | Setup/approach works for one BSP-pinned start. No evidence yet that a human/agent can interact reliably from it. v13/v14 desktop recordings are invalid for scene review. |
| Pickup gate / aim: `models/imitation/cube_pickup.py`, `tests/test_cube_pickup.py` | Area gate became configurable; 800 px² opt-in; small vertical aim deadband change also present. | 900 failed at 892; 800 pickup-only had one visual pickup confirmation; 800 carry-enabled lost target pre-pickup. Vertical deadband was not live-tested. | 800 remains experimental, not promoted. One positive and one failure are insufficient evidence. |
| Memory/placement/recovery: `models/imitation/memory_aware_carry.py`, `models/imitation/cube_carry.py`, `tests/test_memory_aware_carry.py`, `tests/test_cube_carry.py` | Deferred cube search through pickup confirmation; memory-aware button scan and return; edge-contact veto; early correction/resume changes; post-strafe offset behavior. | One live button reacquisition in the matched pair. Later trials show no cube reacquisition, stable release, or placement; edge veto did not trigger. Offline tests reported 56/84 etc. | Memory-aware button reacquisition is live-demonstrated once. Other branches are experimental or only offline-tested. No measured placement improvement; several flags/config branches increase controller complexity. |
| Phase-conditioned imitation: `models/imitation/recurrent.py`, `models/imitation/puzzle_progress.py`, `models/imitation/train_bc.py`, `tests/test_puzzle_progress_policy.py`, training/evaluation analysis scripts | Added a masked visual progress head and fit controls/metrics for phase labels and per-action positive weights. | Pilot/fullsplit/v2/weighted/reviewed results below. Tests were reported in experiment records but specific global suite is not attributable. | Offline experiment only; no live inference integration. Phase labels indicate broad visual stage, not a demonstrated action strategy. |
| Use-onset analysis: `scripts/analysis/train_use_onset_readout.py`, replay scoring and review JSON | Added low-capacity readout over frozen 256-D recurrent state and an elapsed-time baseline, with split hash checking and full-sequence replay. | 25 approved train episodes, 52 use onsets; full 710-frame validation replay; neither baseline nor readout matched event criterion. | Research tool, not controller functionality. Good negative result; no capability improvement. |
| Data split/reviews/queue: `data/splits/*v2.json`, phase annotations, `docs/proposals/*`, `docs/reviews/*`, `docs/NEXT_ACTIONS.md`, `docs/CURRENT_STATE.md`, `docs/DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`, `AGENTS.md` | Added exact train-only membership, reviewed phase boundaries, detector proposal and status/priority updates. | Hash pins and split membership verified in reports; user-approved exact two episodes. | Improves traceability. Conflicting queue text remains: next-actions says an assignment is prepared but user's reported named-start capture is absent; no source artifact was located. |

### Additional change attribution and repository hygiene

- There are 330 changed paths, including many script deletions/moves and older files. The large worktree delta is **not evidence that all of it happened today**. No Nov. 29 commit allows clean attribution.
- A sizable `docs/audit/` package was created at ~16:07 local; it is an engineering/documentation audit, not gameplay or ML progress. It is not the requested output of this audit.
- The root-level script organization/cleanup requested in an earlier conversation remains in the worktree but predates today; this report does not treat it as a Nov. 29 accomplishment.
- No today-specific abandoned model was integrated. Superseded use-onset experiment using label-selected recurrent reset is explicitly marked excluded in `report_superseded.json`. Two false-positive cube reacquisition interpretations were later disqualified by strict review.

## 4. Gameplay experiment audit

### Scope and counting

There are 24 Nov. 29 `attempt.jsonl` files matching same-day attempt metadata, plus setup-only diagnostics. Several runs are bounded skill probes, not full-puzzle trials; retries and matched arms are not independent full-solve evidence. A further runner attempt late in the session failed option validation before gameplay and is not a gameplay trial. The named-start setup diagnostics v9–v16 should be treated as setup/load checks; v13/v14 captured the desktop terminal and are excluded from visual/gameplay evidence.

The compact table groups closely related attempts; exact individual paths and traces remain under `model_attempts/<attempt>/attempt.jsonl`, videos and `cleanup.json`.

| UTC/local range | Attempt(s) / controller | Objective and changes | Outcome / highest supported stage | Interpretation |
|---|---|---|---|---|
| 12:25–12:37 UTC (13:25–13:37 local) | `memory_fix_verify_baseline`, `memory_fix_livepair_baseline`, `_retry`, `_baseline_cuda`; CubeCarry | Start matched target-loss test; interruption, logger fix, stale-frame retry, then baseline. | First interrupted; one logger error; one stale-frame stop; final reached pickup at tick 146 and lost button at tick 207, no memory reacquisition. Cleanup verified on retries; interrupted cleanup not verified. | Three are setup/runner failures, not valid comparison arms; final baseline is useful. |
| 12:37 UTC | `memory_fix_livepair_memory`; MemoryAwareCubeCarry | Matched memory variant, same map/spawn, target-loss probe. | Pickup tick 150; button candidate reacquired after 7 updates at tick 242; continued but timed out. No stable placement/full solve. Cleanup verified. | One verified live button reacquisition; no reliability inference. |
| 13:02–13:26 UTC | `cube_loss_memory*`, `cube_loss_baseline*` | Induce cube target loss and assess reacquisition. Consensus scorer initially accepted candidate returns. | Two consensus “reacquisitions” were false positives. Strict probes: memory controller did not reacquire cube; baseline stopped before induced loss. Some attempts stopped before valid intervention. | No verified cube reacquisition; not comparable evidence of memory advantage. |
| 17:24–18:34 UTC | setup v9–v17 and `named_start_approach_v17`; SustainedCubeApproach | Pose/query repeatability, then approach from `cube_floor_y697_yaw270_v7`. | v15/v16 repeated pose; v17 reached `pickup_alignment_candidate` after 59 policy ticks and 16 forward updates; no pickup. Cleanup and menu verified. | A reproducible approach start was achieved, not an interaction-ready start. |
| 17:45–18:49 UTC | `cube_full.early_floor.pPwSpN`, `pickup_area_800_live`, `pickup_area_800_carry_live`; CubeCarry/CubePickup | Compare threshold 900 vs 800 and pickup-only vs carry-enabled. | 900 stopped when cue area was 892; 800 pickup-only visually confirmed pickup; carry-enabled lost target before pickup. | One threshold-specific pickup success, not reliable improvement. Threshold 800 stays opt-in. |
| 18:01–18:33 UTC | `pickup_local_aim_800_carry_live`; CubeCarry | Local aim with 800 pickup gate and carry enabled. | Pickup tick 132, later stopped at `button_occluded_near_placement`; no release/placement. Local aim did not become an active correction. | Contact geometry and button visibility unresolved. |
| 18:11–18:33 UTC | `memory_aware_near_occlusion`, `memory_aware_place_trial`; MemoryAwareCubeCarry | Test memory tracking and placement-enabled trial. | Pickup ~145; transient activation/release events while cube held; placement-disabled run stopped at pose candidate, enabled run at reposition budget; no post-pickup use event. | The activation pulses are not proof of placement; no puzzle progress. |
| 18:16–18:20 UTC | `continuity_pad_tracking_live`; MemoryAwareCubeCarry | Pad continuity under occlusion. | Pickup tick 134; transient activation/release; ended `placement_visual_uncertain`. | No confirmed stable contact. |
| 18:20–18:27 UTC | `edge_contact_guard_live`; MemoryAwareCubeCarry | Guard against false contact before release. | Pickup tick 138; transient pulses, reposition budget; guard counter zero. | Experiment did not exercise the guard; cannot claim it prevented false release. |
| 18:27–18:30 UTC | `early_pad_correction_live`; MemoryAwareCubeCarry | Early directional correction. | Pickup tick 141; ended repeated carry occlusion. | No placement. |
| 18:29–18:48 UTC | `early_pad_correction_memory_resume_live`; MemoryAwareCubeCarry | Keep memory scan alive after repeated occlusion. | Pickup tick 134; 174 reacquisition updates across 44 intervals; timed out at 1080 ticks. No stable target confirmation/release/placement. | Useful persistence telemetry; no completion. |
| 18:33–18:41 UTC | `post_strafe_offset_live`; MemoryAwareCubeCarry | Preserve/correct pad offset after lateral movement. | Pickup tick 142; ended reposition budget, no post-pickup `use`. | No release or placement; no demonstrated improvement. |

### Quantitative outcome

- **Full puzzle completion today:** 0 documented full solves in these attempts.
- **Live pickup:** several screenshot-confirmed pickup events, including the single 800 px² pickup-only probe; not all runs reached pickup. No repeatable pickup success rate can be computed because the attempts had different controller settings and stopping rules.
- **Button reacquisition:** 1 verified candidate reacquisition in the matched memory pair after 7 updates; later memory scans yielded no stable placement. Not a reliability estimate.
- **Cube reacquisition:** 0 verified. Consensus false positives were rejected by stricter review.
- **Stable placement / sustained activation / exit traversal:** 0 verified today.
- **Preflight/setup failures:** interrupted run, sparse logger error, stale frame, invalid desktop captures v13/v14, and a late CLI validation failure must not be counted as gameplay failures.

### Comparison to beginning of day

The reference teacher started the day with historical full-route evidence of 4/6 across Nov. 24 batches and 1/2 on Nov. 28; the last documented full-puzzle teacher improvement predates today. No Nov. 29 experiment demonstrated a full route, so the full-puzzle success rate did not measurably improve. Capability-level evidence improved narrowly for button reacquisition and named-start approach access.

## 5. Machine-learning audit

### Models and experiments

| Experiment | Architecture / I/O | Data and fit | Result | Decision |
|---|---|---|---|---|
| `puzzle_phase_pilot` | Existing CNN/recurrent behavior-cloning model, four-frame RGB input with recurrent sequence context; 10 binary action outputs (`move_w/a/s/d`, `jump`, `use`, `fire_left/right`, `mouse_dx/dy`) plus optional 3-way visual progress head. | 12 full-solve train episodes, one held-out teacher clip; 6 epochs, batch 8, LR 2e-4, sequence length 8, burn-in 4, seed 20261129. | Phase accuracy ~99.4%; action loss was slightly worse with progress supervision in pilot (1.619 vs 1.611). | Established phase prediction is easy on one familiar trajectory; did not show better action behavior. Research-only. |
| `puzzle_phase_fullsplit` | Same recurrent v5 family, baseline vs masked progress head. | Approved v1: 23 train / 1 validation; 4 human + 20 teacher in cohort, `eval01` excluded; 6 epochs, CUDA, same initialization/seed. | Baseline action loss 1.32343; progress action-only 1.31237, phase accuracy 99.43% on 707 frames. Movement changed mixedly. Both missed both validation `use` positives. | Small offline loss change on a single reused teacher validation episode; no demonstrated manipulation. |
| `puzzle_phase_weighted` | Same progress model with global binary class weighting. | Same v1 split. | Recovered all 92 forward positives on replay but introduced 107 forward false positives. | Rejected; overactivation. |
| `puzzle_phase_human_v2` | Same model with added human reacquisition cohort. | Approved v2: 25 train / 1 validation; 2 new clips included, then phase labels null for that fit. | Baseline loss 1.312748 vs progress action-only 1.304045; phase ~99.29%. Both missed both `use` labels. | Slight loss gain not actionable. Research-only. |
| `puzzle_phase_useweight` | Same model, positive `use` weight=5; other binary actions unweighted except jump weight 3. | v2, 25 train, 52 train use onsets, 6 epochs, 1,194 optimizer steps. | On two `use` rows, TP 1, FP 4 frames, FN 1; five adjacent alert rows 130–134 form **one event** two frames early. Approach press found; carry/place press missed. | Best interaction event screen so far is only 1/2 on reused validation; retain research-only. |
| `puzzle_phase_reviewed_v2` | Same model with human reviewed visual stage boundaries for the two new clips. | v2; boundaries [380,464] and [368,471]; otherwise matched. | Phase accuracy 99.15%; use TP 0/2; movement changes mixed. | Phase labels did not solve sparse interaction timing. Research-only. |
| `puzzle_use_onset_readout` | Frozen recurrent state, linear sigmoid readout over 256-D state predicting a use onset in next 1–4 frames. | 25 train episodes, 52 press onsets / 208 positive upcoming-onset frames; 200 epochs; full 710-frame validation replay from frame 0. | Readout spans [125,139], [447,501], matches 0/2. Elapsed-time logistic baseline 0/2; unweighted head 0/2; `use=5` head 1/2. | Do not integrate; no event advantage. A label-trimmed recurrent reset run was superseded and excluded for leakage risk. |

### Interpretation of learned readiness

- No model was trained or evaluated in live gameplay today. No learned controller was integrated with the rule-based teacher.
- No checkpoint establishes pickup, carrying, release, placement, full solve, or generalization. All model artifacts remain research-only.
- Phase accuracy near 99% is dominated by long contiguous visual stages and one familiar clip; it is not a proxy for interaction success.
- Training episodes comprise mostly complete scripted/human traces, but the supervised targets still provide very few `use` rows and weak distributional coverage. The sole held-out teacher episode was reused for multiple comparisons and model selection; it is not independent validation.
- No strongest generally useful checkpoint can be selected. By the narrow event screen, `puzzle_phase_useweight` is strongest (1/2 press events, one early approach alert, missed carry/place). By action-only validation loss, v2 progress is slightly lowest (1.3040), but this is a single reused clip and is not evidence of behavior quality. Neither is deployable.

### Missed interaction evidence

The principal measured problem is **sparse and context-poor action supervision**, particularly carry/place. Unweighted fits emit no `use` on the two held-out rows. Positive weighting recovers only approach `use`; the carry/place press remains missed. Reviewed phase boundaries do not change this. A low-capacity timing readout produces broad phase-like alarms and matches no press. This supports a dataset/representation hypothesis: existing data and one reused view do not sufficiently teach when to interact while carrying or whether placement succeeded. It does not prove that perception alone is the cause.

## 6. Dataset audit

### Policy-learning data (not object-detection data)

| Dataset | Membership / status | Format and volume | Diversity / limitation |
|---|---|---|---|
| `puzzle-bc-dev-2026-11-v1` | User-approved development-only split. 24 episode rows: 23 train, 1 validation. Four Nov. 28 human full solves plus 20 indexed teacher demos. `eval01` excluded. | Cached RGB frames in `.npy` uint8, shape `(N,180,320,3)`; aligned action `.npy` float32 shape `(N,10)`; metadata JSON. Video source is 1920×1080 at 24 FPS. The 24 rows contain 12,789 cached frames in total, with episode lengths from 286 to 745 frames (median 524.5). | Four maps dev01–04, each one human solve, one session. One validation episode is teacher-generated on one pilot map. Many teacher records are placement-only, not full solves. |
| `puzzle-bc-dev-2026-11-v2` | v1 plus two exact hash-pinned Nov. 29 user clips, explicitly approved train-only. 26 rows: 25 train / 1 validation. v1 remains unchanged; `eval01` excluded. | Same cached frame/action representation. New raw/cache clips exist under `data/datasets/puzzle_bc_human_reacquisition_20261129/`; each has 515 or 523 rows (1,038 total). | Two additional clips on dev01/dev02; distinct video IDs/sessions in metadata, but user describes the earlier four as one session and these two are from today's recording session. They are not independent evaluation examples. |
| Full-solve phase annotations | 13 of 24 v1 episodes had reviewed broad visual boundaries; 11 placement-only/action-only episodes had no phase labels. In v2 two human clips gained visually reviewed phase boundaries. | JSON annotation files; boundaries denote visual transitions, not physical event timestamps. | Coarse three stages: approach/pickup, carry/place, reach exit. Not exact interaction labels. |
| Named-start human capture reported by user | **Not found** in expected `model_attempts/human_named_start_validation_v1/` or recent episode metadata during this audit. | No inspectable source recording/hash/action file in expected root. | Cannot count as data, validation, or training. It may exist outside the inspected repository/storage; exact location unknown. |

The policy cache in `data/datasets/puzzle_bc_dev_20261129/base` contains all 24 v1 episodes: 12,789 frames total, lengths 286–745 (median 524.5). The two supplemental clips add 1,038 frames, so v2 contains 13,827 frames across 26 episodes (lengths 286–745, median 523). `data/datasets/puzzle_bc_fullsolve_phase_20261129/base` is a 13-episode phase-training subset, not the full split. The policy loader uses four stacked RGB frames and predicts the newest-frame action. RGB caches are uint8; actions are ten-column float32 arrays. Mouse deltas are captured as raw per-row deltas, then the active binned head fits per-axis magnitude bins from training actions (default 15 classes); Gaussian mode standardizes deltas using training statistics. The same-day recurrent runs used binned mouse heads. Across all 13,827 v2 frames, binary positive rows are: forward 2,475, left 87, backward 2, right 69, jump 0, use 78, fire-left 0, fire-right 0. Mouse dx is nonzero on 7,360 rows and dy on 2,874; raw ranges are dx −517..385 and dy −136..108. These are overall frame totals, not per-source trust or independent-action counts. The v2 cohort is strongly imbalanced toward forward movement and has very few backward/jump/fire actions.

### Recording and alignment

`record_dataset.py`/`recorder.py` capture raw RGB video, record keyboard/button state and accumulated relative mouse delta, and emit episode metadata/action rows. Ordered-camera mode buffers successive frames and rejects camera gaps; each row includes observation/action timing details in the recorder trace. The Nov. 28 invalid human clips show this validator rejecting missing frame IDs (examples user supplied: 359→361 and 284→286). The six accepted full solves have matching cached frame/action row counts. Exact timestamp offset distribution for the entire cohort was not recomputed in this audit; no unsupported claim of perfect exposure-time alignment is made. The source timestamp is a complete raw frame receive time in Python, not camera exposure time.

### Data quantity and behavior coverage

- Approved policy cohort grew **24→26 episodes** (+8.3% episode count) and train roles **23→25**. New clips do not increase independent validation count.
- Four human episodes are goal-reached full solves; the third includes a deliberate failed placement followed by corrective pickup/re-alignment, per user's clarification. Two more are today's goal-reached full solves. Twenty indexed teacher episodes were approved for the prior development split.
- Dataset v1/v2 policy data are not the same as the button heatmap proposal. The latter is a **detector-only candidate set**: 15 source videos, 150 candidate review frames, 11 clips across five train groups and four holdout clips across two groups. Its proposed holdout is development-only, does not use `eval01`, and is not an approved or trainer-compatible detector dataset. Approval and precise annotations remain outstanding.
- Missing/weak classes: turns and initial off-screen target search are sparse; turning/action labels are the historic left/right problem. Pickup and `use` are severely sparse in the held-out replay (two positive `use` rows). Carry/place interaction is especially weak: the one carried-cube use event is missed by all but the weighted model's approach event; no reliable release/placement labels are established. Recovery and object reacquisition have little verified policy data. Spatial diversity has six human clips on four dev maps but one standard spawn/session per layout plus teacher episodes on the pilot map; it is not broad start/geometry coverage.
- Approved data improved in quantity and includes valuable corrective behavior, but not materially in independent quality/diversity for learned manipulation. Detector labels remain proposed, not approved.

## 7. Capability assessment

Classification is about verified behavior, not whether code or a unit test exists. “At start” means before Nov. 29 work based on the current state and prior records; uncertainty is noted.

| Capability | Reference hybrid teacher: start → current | Learned agent: start → current | Confidence / limitation |
|---|---|---|---|
| Cube detection | Demonstrated in gameplay → demonstrated in probes | Offline dataset perception only → offline verified | Teacher uses color/shape/heatmap rules; learned policy no live detection behavior. |
| Button detection | Demonstrated, occlusion-prone → demonstrated; one memory reacquisition | Offline visual features, no independent learned detector → unchanged | One visually reviewed candidate at tick 242; not repeated. |
| Movement control | Demonstrated in gameplay → demonstrated | Offline imitation only → offline verified | Learned action agreement is one held-out replay, not closed-loop action. |
| Camera control | Demonstrated in gameplay → demonstrated | Offline mouse labels/binning only → offline verified | No learned camera policy evaluated live today. |
| Approach visible cube | Demonstrated in gameplay historically → one named-start approach candidate, no pickup in v17 | Offline imitation → unchanged | Named-start run reached alignment candidate only. |
| Pickup | Demonstrated in earlier teacher trials → several pickup events and one threshold probe; not consistently repeatable | Not demonstrated → not demonstrated | Rule-based `use`; no learned pickup. |
| Carrying | Demonstrated as a teacher subskill → pickup and carry traces observed; no completion today | Offline imitation only → unchanged | No successful autonomous learned carry. |
| Locate pressure button | Demonstrated in teacher runs → one memory reacquisition after induced loss | Offline phase/vision replay only → unchanged | Button target sometimes lost/occluded; tracker can select unstable components. |
| Place cube | Historically uncertain/low reliability → no verified placement today | Not demonstrated → not demonstrated | No confirmed post-release placement / sustained activation. |
| Verify placement | Implemented screenshot/event cues → cues logged but ambiguous today | Not implemented as learned behavior → unchanged | Activation pulses occurred while cube was still held; do not count as success. |
| Locate exit / complete puzzle | Historical full solves 4/6 → no Nov. 29 full solve | Not demonstrated → not demonstrated | Historical 4/6 is on earlier fixed chamber and not reusable capability. |
| Environmental awareness | Partial screenshot-derived rules and short memory → one live button reacquisition; cube reacquisition still unverified | Phase head offline → no environment-conditioned learned decision | Narrow improvement, not general scene understanding. |
| Visual memory | Implemented rules/state → button memory search live-demonstrated once | GRU hidden state offline → no closed-loop memory proof | Memory state is internal; only one successful target reacquisition. |
| Object reacquisition | Mixed/failed → button reacquired once; cube not verified | Not demonstrated → unchanged | Consensus cube false positives rejected under strict scoring. |
| Error recovery | Rule-based fallbacks → longer scan/resume path; placement failure persists | Not demonstrated → unchanged | 174 updates without placement is continued execution, not successful recovery. |
| Generalization | Not established across diverse starts/rooms → unchanged | Not established → unchanged | One named start and single validation trajectory do not support generalization. |

No capability should be upgraded to “repeatedly demonstrated” or “independently evaluated” from today's evidence. The six human full solves are **human demonstrations**, not evidence of autonomous policy capability.

## 8. Software engineering and infrastructure

- **Execution and reproducibility:** BSP-pinned named start and repeat restore improved reproducibility. v15/v16 provide the strongest evidence. Full collision/interaction safety remains unproven. Console query logs and bounded stabilization helped diagnose setup timing.
- **Recording:** Ordered frames, setup isolation, source fingerprinting, and frame-gap rejection protect data integrity. Invalid captures were correctly excluded. The two supplemental human clips have matching ordered cache/action rows and verified cleanup per the approval proposal.
- **Input and cleanup:** Existing live pair and v17 show input release, virtual-device detach, artifact finalization, Source menu acknowledgement, and screenshot confirmation. Latest cleanup fallback changes are unit-tested but not themselves live-tested. Live verification of the routine path exists; exception-path coverage is mostly simulated.
- **Automated testing:** Session comments/reviews cite focused suite results: 89 tests for cleanup/start adapter at one point, 84+5 for a later run, then 32 for the last cleanup fallback; other focused suites report 56/87 tests. These are separate runs and should not be summed into a single suite total. Test outputs were not all retained as standalone logs, so they are verified as contemporaneous recorded claims, not independently replayed for this audit. No tests were run for this audit, as requested.
- **Diagnostics:** Structured logs, attempt videos, sidecars, review JSON, candidate overlays and hash-pinned configuration improved forensics. Some diagnostics (button-component thresholds, long fixed-start occlusion probes) generated repeated evidence without a resulting controller improvement.
- **Data validation:** Source hashes, split roles, approval metadata, action arrays and phase labels are explicit. Detector proposal currently lacks annotation approval/training manifest.
- **Remaining infrastructure blocker:** No fundamental blocker to offline training or to the already-used live pilot is supported by evidence. The unlocated named-start user recording is a data-location dependency. Adapter's bounded named-start pickup option remains live-unverified. No reliable detector-training dataset is prepared. These are specific readiness gaps, not general environment unavailability.

## 9. Development efficiency assessment

This is an estimate from the artifact timeline, not a precise time ledger. The proportions overlap because document, gameplay and review work occurred interleaved.

| Work category | Approximate share | Assessment |
|---|---:|---|
| Implementation/debugging, controller and cleanup | 20–25% | Cleanup, recorder and adapter changes were useful; placement branches were not shown to improve outcomes. |
| Teacher / live gameplay attempts | 25–30% | High diagnostic density, low success: no full solve or placement. Too much repeated work on one fixed geometry. |
| ML training and replay | 15–20% | Several matched experiments and useful negative results. Validation reuse and sparse event labels sharply limit conclusions. |
| Data review/preparation and human recording coordination | 10–15% | Added two approved clips and labels; valuable but no independent holdout added. |
| Tests and infrastructure verification | 10–15% | Necessary for safe automated execution; repeated suite runs and handoff/fallback refinements consumed time. |
| Documentation/project management and unrelated Maturita task | 10–15% | Traceability improved, but audit/review prose and a separate school-document correction consumed time without changing SHIONN capability. |

### Inefficiencies and critical review

1. **Repeated placement probes were not converted into an alternative controller comparison soon enough.** Several runs ended in similar occlusion/reposition states; early correction and edge guard did not produce a placement. Stop conditions and hypothesis distinctions could have been tighter.
2. **Too much tuning against one fixed chamber and the same target visibility failure.** This risks optimizing the route rather than reusable awareness. One verified named start is a step, but not spatial diversity.
3. **ML iteration outpaced data diversity.** Class weights, progress heads and onset readout were compared using the same one-episode validation. Useful ablations, but after repeated missing carried-cube `use`, the higher value was likely collecting an interaction-rich independent episode rather than another readout variant.
4. **Phase accuracy was an easy but low-value metric.** It achieved ~99% while interaction events remained missed. It should not drive readiness decisions.
5. **Human data action was good but incomplete.** Approval for two clips was resolved concretely and the clips entered the train-only split. The separate named-start recording reported by user remains missing from the expected path, so its status was not reconciled before plan text continued to refer to it.
6. **Infrastructure work was justified but extended.** Cleanup is safety-critical and the latest fallback is sensible; however, repeated offline suite reruns and issue comments should be time-boxed once the required paths are covered. New fallback behavior still needs future live verification.
7. **Work that could have been avoided or simplified:** the unproductive consensus cube-reacquisition scoring was corrected by strict review; the superseded onset run used a label-dependent reset and had to be excluded. A simple fixed event-level scoring criterion from the start would have avoided misleading frame counts.
8. **Document task opportunity cost:** the Maturita fact-check/fix work was user-requested and should be respected, but it is outside SHIONN. The available history records it during this session; exact duration is unknown.
9. **Parallelization:** repo instructions permit specialist delegation only when independent advantage exists. No parallel agent outputs are part of this audit; the most useful separable work would have been a bounded independent review of the event scorer or dataset audit, while keeping desktop control single-owner. It would not have fixed the central data scarcity.

**Net:** the day produced a handful of durable engineering improvements and informative negative results, but the active development balance skewed toward fixed-chamber diagnostics and infrastructure rather than diverse data and learned manipulation.

## 10. Repository and project management

### GitHub project / issues

Read-only `gh` access succeeded with explicit repository `SPSE-Zochova-2627-4c/Nevrela_Project-SHIONN`; the default checkout repository is not the correct issue host. Project **Project SHIONN Development** is organization project #5.

| Issue | Current status | Audit finding |
|---|---|---|
| #13 Validate spatially diverse cube-button curriculum and named starts | OPEN; Project status In Progress | Advanced today: v15/v16 repeated pinned pose, v17 reached approach candidate, pickup adapter added. Acceptance remains incomplete: no confirmed pickup from named start, user-reported capture is not in expected root, no varied-start assignment completed. Status is broadly correct. |
| #36 Validate memory-aware cube and button reacquisition | OPEN; In Review (not on current project item list) | One button reacquisition supports a narrow milestone; cube reacquisition and placement are not established. Keeping it open is correct. Latest comments document detector data proposal and pending approval. |
| #37 Return Portal 2 to main menu after every automated run | CLOSED | Live cleanup verified on prior/live attempts and v17; latest fallback has offline tests but no live test. Closure reflects implemented/verified routine path; exception-path wording should not imply the latest fallback was live-verified. |
| #24 proactive-turn collection | Retired / Superseded | Correctly not a current learned manipulation prerequisite. |
| #5 positive use/portal-fire demos | Retired / Superseded | Legacy issue; today's interaction gap is cube pickup/place, not portal fire. |

Other open issues include old PPO/RL/Gym and legacy V5 work; the active documents defer RL until imitation shows skill. This is not an immediate blocker, but the project should ensure stale backlog issues do not divert time from March requirements. No issue status or project card was changed for this audit.

### Planning alignment and technical debt

Current `MARCH_2027_DELIVERY.md` correctly states the learned manipulation minimum and rejects fixed-chamber teacher success as the final criterion. `NEXT_ACTIONS.md` now has separate workstreams and appropriately says teacher imperfection does not block learning. However, it also says the user-reported named-start recording is absent and should be located; the current project board issue #13 has the same unresolved dependency. A button heatmap proposal has been made but still requires user approval; do not treat it as training-ready. No contradictory instruction required stopping today's experiments; the final user pause is the controlling instruction now.

Technical debt introduced/resolved: some experimental branches and multiple configs were added without measurable gameplay benefit; attempt cleanup and provenance improved; no model promotion debt was created. Current-source manifest hash differs from historical reference by design; the reference remains unchanged. No source commit makes rollback/review harder.

## 11. Current system readiness — direct answers

1. **What can be demonstrated successfully in-game right now?** A human can complete the six recorded dev01–04 and Nov. 29 dev01/dev02 episodes; autonomously, the rule controller can approach/pick up in some probes, and MemoryAwareCubeCarry reacquired one button candidate after induced loss. No complete autonomous solve is evidenced today.
2. **What can the reference hybrid teacher reliably accomplish?** It has historical full-route success on 4/6 trials on the fixed pilot and 1/2 on Nov. 28. It can perform some approach/pickup/carry steps, but placement is not reliable; no defensible current repeatable success probability is available. “Reliably” should not be read as a high solve rate.
3. **What can the learned agent demonstrably accomplish?** It can produce offline action/phase predictions on recorded screens. No learned gameplay action or manipulation capability is demonstrated.
4. **Which models and datasets are usable?** The approved v1/v2 policy cohorts are usable for bounded research-only BC; `eval01` excluded. Existing V5 navigation checkpoints are separate from cube manipulation. Same-day phase/use checkpoints are research-only. Detector heatmap set is only a pending proposal, not train-ready.
5. **Can we immediately collect additional useful training data?** The recorder and approved dev maps work; the user can record. For autonomous registered-start collection, an exact start and bounded adapter exist but pickup mode is live-unverified. The user-reported completed named-start capture must first be located; do not issue duplicate assignment. No general environment block is evident.
6. **Can we immediately train a meaningful new model?** Yes, offline on approved v2 data, but a repeated experiment on the same cohort/holdout would have low evidentiary value. Detector training cannot start from the unapproved, incompletely annotated proposal. A genuinely new useful skill model needs interaction-rich independent examples and evaluation.
7. **Can we immediately evaluate learned manipulation in-game?** Technically the environment can run and the current permission during session authorized bounded gameplay, but there is no learned manipulation controller ready. Current user now requires the goal remain paused, so no live evaluation is authorized until resumed.
8. **What prevents learned cube pickup and placement?** Evidence-supported: no live learned controller integration; sparse `use` labels; repeated missed carry/place press; ambiguous/occluded pad/cube perception; no stable placement demonstration in today's autonomous runs; only one validation trajectory. Hypotheses: better temporal visual representation, detector, object identity memory, or end-to-end action objective may resolve it; no experiment has isolated the root cause.
9. **Which obstacles are evidence versus hypotheses?** Evidence: failed/ambiguous placement runs, no use action in carry/place, one holdout reuse, no independent learned evaluation, detector component split/merge. Hypotheses: component identity tracking is the principal perception bottleneck; human demonstration alone will fix the task; a learned detector necessarily outperforms color thresholding.
10. **What needs human intervention?** The user supplies diverse human demonstrations; approves detector dataset membership; locates the reported named-start recording if outside expected path; resolves dataset/validation membership decisions; and eventually reviews the March evaluation protocol. The user also operates desktop/Maturita work, so gameplay timing must account for desktop availability. No user approval is needed to use the already-approved two clips within train-only scope.

### Genuine blockers vs optional improvements

- **Genuine for claims of learned manipulation:** absence of a learned policy that controls pickup/carry/place; missing independent interaction-rich evaluation; sparse and poorly covered carry/place interactions.
- **Genuine for the specific detector-training route:** pending approval and annotation manifest for the button heatmap proposal.
- **Genuine for the user-reported named-start recording task:** artifact location/provenance cannot be verified because it is absent from expected path.
- **Not a general blocker:** imperfect teacher placement, old left-turn experiment, inability to fit another offline model, or live environment itself. No evidence supports a general input/netconsole blockage in the later session; successful runs and menu cleanups are logged.
- **Optional improvements:** broad threshold tuning, extra diagnostic logging, further phase-head tuning on current holdout, and RL/Gym implementation before imitation skill exists.

## 12. Recommendations (not executed)

| Priority | Action | Rationale / dependency | Deliverable | Effort |
|---:|---|---|---|---:|
| 1 | Reconcile the user-reported named-start recording by locating it or asking the user for its path. | Current plan says absent; do not duplicate collection. | Hash/integrity/cleanup review; if valid, reserve as independent validation, not training. | 30–90 min |
| 2 | Prepare a narrowly scoped recording assignment for interaction-rich carry/place from at least two starts/layouts. | Existing v2 adds quantity but not independent validation; use labels sparse. Depends on recording #1 and active goal/user availability. | Exact commands/maps/behavior counts and validation membership proposal. | 1–2 h prep; user recording time separate |
| 3 | Review/approve or reject the 15-video button heatmap proposal and annotate a small trainer-compatible sample. | Do not keep qualitative proposal in limbo; test whether temporal heatmap tracking helps split/merge issues. | Versioned detector train/eval manifest with independent session split. | 2–4 h |
| 4 | Run one compact detector-vs-current-color baseline offline comparison, then stop or proceed based on held-out localization metrics. | Environmental awareness is a priority; evidence suggests component heuristics fail under occlusion. | Candidate recall/precision and reacquisition latency with session-level split. | 2–3 h |
| 5 | Define one event-level learned interaction experiment on a fresh held-out demonstration, with explicit pickup and carry/place event scoring. | Avoid another reuse of `Js4HWF`; frame accuracy/loss is insufficient. | Frozen train/validation split, event table, checkpoint decision rule. | 1 h |
| 6 | Test a small bounded learned-action contribution in the simulator only after independent offline screen/interaction evaluation passes. | The action model is not yet ready; isolate meaningful action choice from scripted teacher. | A/B live attempts under resumed authorization, with pickup/placement/activation outcomes. | 2–4 h plus run time |
| 7 | Limit teacher continuation to a single named-start placement experiment with clearly different geometry/visibility. | More fixed-start variations have diminishing return; preserve teacher as fallback. | One controlled comparison with release and sustained activation measure. | 1–2 h |
| 8 | Keep issue #13 in progress and #36 in review until their stated evidence gates are met; update plan only after recording location/data decision. | Current status is mostly accurate; avoid additional redundant cards/comments. | Board and plan reflect demonstrated vs pending, not intended behavior. | 30 min |

Continue: diverse human data, environmental awareness, reproducible starts, carefully scoped learned action decisions. Pause: repetitive placement diagnostics and current-holdout tuning. Abandon: interpreting phase accuracy as manipulation readiness; consensus-only cube reacquisition result. Simplify: one event criterion, one independent validation episode, one live test per justified controller change. Human intervention: missing capture location, new demonstrations, detector dataset approval, and eventual goal resumption/live-test authorization.

## 13. Before / after and final answer

| Dimension | Start of Nov. 29 | End of Nov. 29 |
|---|---|---|
| Autonomous full-route gameplay | Historical 4/6 teacher on pilot; latest Nov. 28 result 1/2 | No Nov. 29 full solve; historical record unchanged |
| Teacher manipulation | Pickup/carry possible, placement uncertain | One more pickup threshold success and one button reacquisition; no placement success |
| Named starts | No verified safe/repeatable candidate | One BSP-pinned pose repeated on two loads; approach reaches alignment candidate |
| Learned manipulation | Offline recurrent BC; no live manipulation | Two more approved train episodes, phase/use ablations, no learned gameplay |
| Approved puzzle data | v1: 24 episodes (23 train / 1 validation) | v2: 26 (25 train / 1 validation); same single validation clip; no independent eval added |
| Environmental awareness | Visual rules and unverified reacquisition limits | One screenshot-verified button reacquisition; cube reacquisition still unverified |
| Execution safety | Cleanup code and prior live verification | Cleanup sidecars/fallback coverage strengthened; latest fallback offline-only |
| March readiness | Early teacher milestone, diverse learned objective pending | Engineering and data provenance improved; core learned manipulation outcome unchanged |

### What did approximately 12 hours actually achieve, and how much closer are we?

It achieved a reproducible named start, safer and more observable cleanup, two approved training demonstrations, stronger data provenance, one live button reacquisition, and a set of controlled negative learning results. These outputs reduce uncertainty and make the next experiments more reproducible.

It did **not** achieve an autonomous full solve, a reliable teacher placement behavior, learned pickup/carry/placement, independent learned evaluation, or broader demonstrated generalization. The teacher's solve capability is not measurably better than at the start of the day. The learned agent is only modestly closer through added data and clearer failure localization; its gameplay capability is unchanged.

**Overall judgment:** the work moved SHIONN modestly closer in engineering readiness, but only slightly closer to the primary research objective. The most expensive workstream—fixed-chamber teacher diagnostics—yielded one narrow awareness gain and no puzzle-stage gain. The next effort should shift toward interaction-rich independent demonstrations and a bounded learned manipulation experiment once data and evaluation are ready. The goal remains paused pending the user's review.

## Evidence index

Primary same-day evidence includes:

- `docs/CURRENT_STATE.md`, `docs/NEXT_ACTIONS.md`, `docs/MARCH_2027_DELIVERY.md`, `docs/DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md`
- `docs/reviews/memory_aware_current_livepair_20261129.json`
- `docs/reviews/cube_loss_probe_live_review_20261129.json`
- `docs/reviews/named_start_approach_v17_20261129.json`
- `docs/reviews/registered_start_candidate_v15_v16_20261129.json`
- `docs/reviews/pickup_area_gate_live_review_20261129.json`
- `docs/reviews/memory_aware_placement_followup_20261129.json`
- `docs/reviews/carry_edge_contact_guard_live_review_20261129.json`
- `docs/reviews/early_carry_correction_memory_resume_20261129.json`
- `docs/reviews/puzzle_phase_pilot_20261129.json`, `puzzle_phase_fullsplit_20261129.json`, `puzzle_phase_weighting_20261129.json`, `puzzle_phase_human_v2_20261129.json`, `puzzle_phase_useweight_20261129.json`, `puzzle_phase_reviewed_labels_v2_20261129.json`, `puzzle_use_onset_readout_20261129.json`
- `docs/proposals/puzzle_bc_human_reacquisition_addendum_20261129.json`
- `docs/proposals/button_heatmap_data_proposal_20261129.json`
- `data/splits/puzzle-bc-dev-2026-11-v1.json`, `data/splits/puzzle-bc-dev-2026-11-v2.json`
- GitHub issues #13, #36, #37 and Project SHIONN Development (#5)
