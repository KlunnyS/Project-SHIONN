# Completed timing calibration review — 2026-11-17

Session: `calibration_20261117_111522_703784`; episode:
`episodes/timeout/episode_20261117_111533_861420` under
`model_attempts/control_timing_20261117/`. Source files remain unchanged,
diagnostic_only, training_approved=false. A local30second timeout is expected.

## Results

Capture and event/reset ownership passed. All721 CSV rows matched recorded mouse
resets and keyboard snapshots;721 video frames decoded. The trace completed with
zero dropped events. There were no delivered-ID gaps, reuses or discard boundaries;
the diagnostic skip exception was not needed. Median image receipt-to-sampling age
was19.40ms, maximum26.87ms. Synchronized contact-sheet inspection shows forward
approach around W presses; the longer hold does not invalidate calibration.

Observed physical-handler W down/up durations: approximately0.996s,0.398s,0.101s.
The first two releases were followed by a snapshot with held=false, pressed=true,
emitted W=true: the held-or-latched contract retained a recent key-repeat press.
First zero-W snapshot followed the release handler by47.85ms,57.14ms and28.76ms.
These are handler-to-label delays, not engine-response measurements. No key label
or latch implementation was changed based on this recording.

For842 nonzero REL_X/Y handler events associated with the recorded reset windows,
421 were before the selected image's Python receipt and421 between receipt and
row sampling. None occurred after their own row sampling. Under the diagnostic
+1/+2 pairing, all842 fall after the corresponding earlier observation's sample.
This directly confirms that same-row aggregation can straddle image availability.
It supports +1 as a future-interval hypothesis, without proving it matches live
inference completion, human perception/reaction or render exposure.

On the fixed656-row isolated-mouse response cohort, input[t] versus incoming
horizontal flow[t+lag] correlations were .930/.974/.983/.938/.858 for lag0..4.
Response correlation peaks at two rows, consistent with earlier calibration.
This does not select a future training target. Same-image flow versus labels at
0/+1/+2 was .915/.844/.773 on a common718-row cohort; this is retrospective motion
association, not a causal predictive-action score.

**Decision:** no timing-calibration retry is needed. Keep offset0 for compatibility;
do not train, promote or shift labels. Next obtain one successful human oracle
source, then run raw replay before binned replay. The measured release-latch effect
is one reason control fidelity still needs testing; ownership consistency alone
does not prove that resubmitted labels reproduce the physical demonstration.

## Provenance and reproducibility

[Saved summary](../../reviews/timing_calibration_20261117.json) pins source video/actions,
metadata and trace hashes, alongside the complete ownership result summary,
common-cohort comparisons and handler-release evidence. Full local outputs:

- `/tmp/shionn-calibration-20261117-ownership.json`
- `/tmp/shionn-calibration-20261117-reviewed/report.json`
- `/tmp/shionn-calibration-20261117-reviewed/timeline.html`
- `/tmp/shionn-calibration-20261117-review.jpg`

Use `.venv/bin/python -m scripts.analysis.analyze_input_timing_trace` and `scripts/analysis/action_alignment_audit.py` with these pinned
source paths and fresh output filenames to reproduce the primary checks. Handler
classification uses only monotonic trace times between consecutive mouse_reset
records and CSV receive/sample times. W release diagnostics join each value0 W
event to the first subsequent snapshot emitting W0. Kernel event clock remains
unspecified; it is never subtracted from Python monotonic time.
