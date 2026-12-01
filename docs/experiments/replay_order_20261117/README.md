# Replay-order diagnostic artifacts

The source is the completed eight-run session
`model_attempts/expert_oracle_20261117/counterbalanced/counterbalanced_20261117_165853_488355`.
All outputs here are diagnostic-only; no training membership is implied.

- `review/report.json`: all8 startup/video summaries and28 pairwise comparisons
  under request/midpoint/reply camera-query timing. Source report/log/video hashes
  and analyzer identity are recorded. All frames decoded; contact sheets sample
  every16 ticks plus phase boundaries and terminal tick.
- `review/run_*_all_phases.jpg`: reviewed synchronized video/log tick samples.
- `reset_release_plan.json`: frozen four-run user-only ABBA release probe.
- `run_*_contact.jpg`: initial phase-focused10-frame review sheets, retained as
  supplementary derivatives; not separate source recordings.

Reproduce the review into a new directory:

```bash
.venv/bin/python -m scripts.analysis.analyze_replay_order \
  --session model_attempts/expert_oracle_20261117/counterbalanced/counterbalanced_20261117_165853_488355 \
  --output-dir /tmp/shionn-order-review-reproduction
```

Revalidate the probe offline (no `--execute`):

```bash
.venv/bin/python -m scripts.experiments.run_reset_release_probe \
  --plan docs/experiments/replay_order_20261117/reset_release_plan.json
```

The current report and decision criteria are in
[the reset review](../../archive/timing_and_input/REPLAY_ORDER_RESET_REVIEW_2026_11_17.md).
