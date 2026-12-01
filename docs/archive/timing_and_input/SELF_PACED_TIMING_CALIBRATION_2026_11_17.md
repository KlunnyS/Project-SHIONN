# Self-paced timing calibration — 2026-11-17

Completed: [the November17 calibration passed review](TIMING_CALIBRATION_REVIEW_2026_11_17.md).
No additional timing recording is currently requested.

Run at the desktop with Portal 2 already open:

```bash
.venv/bin/python -m scripts.diagnostics.record_timing_calibration
```

Focus the game, press P when prompted, then do this at your own pace:

1. Turn a little left, then stop.
2. Turn a little right, then stop.
3. Hold W briefly, then release.
4. Give W one quick tap, then relax until the recording ends.

Leave a comfortable pause between actions. No counting or precise schedule is
needed; event timestamps locate the actions. It ends automatically after30seconds.
Do not solve the chamber. Send the printed output directory/result afterwards.
Every run uses fresh filenames, so old attempts need not be deleted.

## Why the prior attempt failed

`episode_20261117_110702_241517` failed after four idle rows, before the human
sequence: selected IDs200,201,202,202, then204. IDs count delivered pipe frames;
latest-frame sampling can reuse one image and then skip a delivered image when
producer/consumer clocks differ. This does not by itself show corrupt CSV/video
row alignment. The user's instruction timing did not cause the failure.

The old failed recording is retained unchanged. Only trace-enabled, diagnostic-
only timing captures now allow one skipped ID per transition, up to eight total.
Every gap is recorded in metadata and the input trace and yields an analysis
warning. This provisional finite budget is an engineering diagnostic bound,
not a scientifically established validity threshold. Larger gaps or exceeding the
budget still abort. Stale/missing/backwards frames, input/device/camera errors and
writer failures retain their existing checks. Default demonstrations and expert
oracle recordings remain strict; no training membership or approval changes.

Motion comparisons exclude nonconsecutive delivered-image pairs. Response-lag
comparisons exclude the full window around any reuse/skip. All original rows stay
visible in the read-only timeline; no labels or images are repaired or shifted.

The wrapper prepares a map reload, timer suppression, manual P start,24Hz capture,
30second local bound and event trace. --output can change DP-1; --plan-only prints
its exact command without accessing the game, input devices or creating files.
No audio dependency or overlay is required. This supersedes the earlier timed
second-by-second calibration instructions; the expert-replay protocol is unchanged.

Offline validation:533 regression tests passed (23.388seconds), including the
normal strict gap test, tolerated diagnostic gap, large-gap rejection, cumulative
ninth-skip rejection, provenance guard, motion-cohort exclusion and fresh-path
runner tests. Plan-only ran without creating recordings or accessing the game.
Live behavior still requires the user-run retry.
