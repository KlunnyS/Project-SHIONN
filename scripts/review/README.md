# Review

Capture and episode review tools.

Run from the repository root with `python -m scripts.review.MODULE_NAME`.

For a cube-carry attempt, `overlay_carry_candidate` draws each logged pad-cue
center over the corresponding inference frame and writes a contact sheet. It
requires the MP4 to contain exactly one warmup frame plus one frame per tick;
ambiguous frame counts are rejected instead of guessed. The marker shows the
detector center only and does not confirm that the candidate is the pad. Newer
`CubeCarry` logs also include every accepted red component: the selected
largest-area center is red and alternatives are yellow. Older logs contain
only the selected center.

```bash
.venv/bin/python -m scripts.review.overlay_carry_candidate \
  model_attempts/ATTEMPT/attempt.jsonl \
  --output model_attempts/ATTEMPT/candidate_overlay.jpg \
  --start-tick 400 --stride 2
```
