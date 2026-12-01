# Weighted cube detection pilot

The detector uses the Portal 2 screenshot only. The annotated center represents
horizontal bearing. It carries no world position or metric distance.

## Footage and annotation

| Session | Role | Extracted frames | Coverage |
|---|---|---:|---|
| `puzzle_demo.qYSsnu` | Train | 15 | Three demonstrations with spawn, distant, approach, held and exit views |
| `puzzle_correction.Ti017Z` | Train | 10 | Two corrections with spawn, approach, closed door and one clipped cube |
| `puzzle_baseline.EUu5Wi` | Train, targeted follow-up | 4 | Closed-door negatives under the deployed policy |
| `puzzle_demo.BV2kYV` | Evaluation | 15 | Three demonstrations including spawn, distant, approach, held and exit |
| `puzzle_demo.P6T9Od` | Evaluation | 5 | One successful run at 960×540, including spawn through exit |
| `puzzle_live.phase_gru.5CmbD4` | Evaluation | 3 | Spawn and two closed-door frames |
| `puzzle_live.plain_gru.70Dm8i` | Evaluation | 3 | Spawn and two closed-door frames |

The original human pilot remains available for development. Failed capture artifacts were excluded. Boxes were unnecessary
for this bearing pilot. The manifest contains 55 hand-marked or verified
absent centers, with 29 training and 26 evaluation frames. It has one clipped
example in training and no independently annotated partial-occlusion case
in evaluation. Spawn frames repeat nearly the same camera pose. Door views
come from closely related failures. Some evaluation clips were previously
viewed during template diagnostics. This is a session-separated development
screen and an independent final benchmark will require more diverse evidence.

Review yellow center markers on per-session contact sheets:

```sh
.venv/bin/python -m scripts.diagnostics.review_cube_annotations \
    docs/experiments/cube_detection/annotations.json /tmp/cube-review
```

## Model and bounded run

A fully convolutional center heatmap operates at 640×360 with stride 4.
The maximum sigmoid score estimates visibility and the peak gives normalized
bearing. Scores have not been calibrated as probabilities. The model uses
local luminance, chroma contrast and high-pass detail. There are no coordinates
as model inputs, and convolution shares the detector across the frame.
This is a small learned alternative to the existing multiscale crop matcher,
which found 2/11 visible bearings in its own exploratory screen.

```sh
.venv/bin/python -m scripts.diagnostics.train_cube_heatmap \
    --steps 360 --output /tmp/cube-heatmap-repeat
```

The output path must be new. A batch has four images, the model has fewer than
17,000 weights, and the pilot uses two CPU threads. A run is expected to take
well under two minutes on this workstation. The model can be placed on CUDA
for inference through PyTorch, but GPU latency and memory are unmeasured.
There is no need to schedule a GPU run for this stage.

## Gate and isolated live test

Require at least 90% visible recall with a bearing error of at most 16 pixels
on the 640-wide image, correct bearing on every sampled spawn frame, and no
closed-door false positives in this small screen. For the next independent
test, add recoveries with the cube at different bearings and partial
occlusions. Target p95 inference below 25 ms, leaving time for capture and
control at 24 FPS.

Only after the perception gate passes, connect the detector to a
chamber-specific visual feedback controller. Turn toward persistent verified
detections, walk only while aligned, and release forward on lost confidence.
Use a bounded scan if confidence drops. Calibrate practical pickup range
from video and actual pickup eligibility. Apparent size is a cue that can
vary with view angle.

Run five approach attempts from spawn and five from a documented closed-door
pose. Place the player at the second start before releasing it to the agent.
The detector uses only screenshots during control. Record visibility and
initial turn direction, time to pickup range, target losses, stalls and
collisions. Require at least 4/5 approaches from each pose before adding cube
pickup. Then validate carry-to-button, release, visual activation and exit one
skill at a time before reconnecting the whole sequence.

## Results

An initial RGB-only run collapsed to an almost constant score. Adding
local chroma and contrast features yielded 17/18 correct visible bearings
and 4/4 false positives at the closed door. The targeted follow-up added
four negatives from the separate deployed-baseline run. It took 33.4
seconds wall time on two CPU threads.

| Evaluation session | Visible recall | Correct bearing within 16 px | False positives on absent frames |
|---|---:|---:|---:|
| BV2kYV | 12/12 | 10/12 | 1/3 |
| P6T9Od | 4/4 | 4/4 | 0/1 |
| Phase GRU live | 1/1 | 1/1 | 0/2 |
| Plain GRU live | 1/1 | 1/1 | 0/2 |
| Total | 18/18 | 16/18 | 1/8 |

Spawn was 6/6 and distant was 7/7 within 16 pixels. Approach was 3/4,
and the one held cube was outside tolerance. Median bearing error was
approximately 1.3 pixels. Closed-door false alarms fell to 0/4. A view
through the open exit from `121044_615537` at frame 240 still scored 0.513
at the fixed 0.50 threshold. An approach frame from `121030_817716` at
frame 110 was off by 22.7 pixels, and the held cube in `121012_109358`
at frame 205 was off by 24 pixels. The two close-range misses illustrate
why a heatmap peak on one face can differ from the center of the cube.
CPU latency was about 7 ms median, with each session below 8 ms at p95.

The follow-up used the same development evaluation sessions. Its results
show a useful spawn bearing and justify continued detector development.
They fall short of the 90% bearing gate and do not establish partial-occlusion
performance. Keep the controller disconnected. The next offline action is
to annotate close-range object extent and add a separate set of negative
views and partial occlusions from the remaining footage before retesting.

### Exposed development-layout start-frame screen — 2026-11-28

The existing extent checkpoint (`docs/local/puzzle-first-completion-k3mUjQ/pilot.pt`,
SHA-256 `e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46`)
was replayed offline on video frame 48 from each of the four human-validated
development layouts. This was one frame per map from the same capture cohort;
the approximate visible target centers were reviewed visually and are not a
new training annotation set.

| Layout | Confidence | Predicted cube x | Approx. visible cube x | Review |
|---|---:|---:|---:|---|
| `dev01` | 0.5743 | 0.4000 | 0.41 | Peak approximately on cube |
| `dev02` | 0.5622 | 0.5875 | 0.59 | Peak approximately on cube |
| `dev03` | 0.5621 | 0.3813 | 0.38 | Peak approximately on cube |
| `dev04` | 0.3247 | 0.3375 | 0.57 | Below 0.50 cutoff and peak is on the opposite side; about 150 px bearing error at width 640 |

This small exposed screen suggests the checkpoint can localize the visible
cube in three initial views but fails on the distant `dev04` placement. It is
not an independent generalization score, does not pass the existing detector
gate, and does not authorize training or controller promotion. Per-frame
outputs and capture references are preserved in the
[human capture audit](../../reviews/human_layout_validation_v1_audit.json).
Approximate frame-48 horizontal cube centers and selected cube-absent exit
frames are collected in
[`cube_extent_visual_review_20261128.json`](cube_extent_visual_review_20261128.json).

Selected-frame replay every 24 frames through the `dev04` episode narrows this
case: confidence is 0.32 at frames 48 and 72, rises above 0.50 at frame 96 and
stays above threshold through frame 216, then falls to 0.445 at frame 240 when
the cube is visibly yellow at the button. Frames 264 and 288 also remain below
threshold. Rough visual boxes put the grounded cube within about 16 px of the
detector peak at frames 96, 120 and 144. At frames 168, 192 and 216, the cube is
held and the peak remains on a face, but misses the estimated whole-object
center by about 24–33 px despite confidence above threshold. At frame 240 the
peak is unrelated to the yellow cube and confidence is below threshold. This
supports the known face-versus-object-center limitation and shows that
confidence alone does not establish localization. The boxes are estimates,
not precise annotations; adjacent frames were not reviewed. Frame 96 onward
reflects the human demonstration's camera/movement changes, not autonomous
reacquisition evidence.

### Full-timeline extent-cube detector replay — 2026-11-28

The utility `scripts/analysis/analyze_cube_detector_timeline.py` replayed the
existing extent checkpoint
(`docs/local/puzzle-first-completion-k3mUjQ/pilot.pt`, SHA-256
`e6f34e08025e4b06fd4f5a565bd030cb30c15e68e8ae895a1394e45cc3540b46`) across
all 1,198 frames in the four human development clips. The hash-pinned,
per-frame outputs are in
[`cube_extent_full_timeline_20261128.json`](cube_extent_full_timeline_20261128.json).

The checkpoint exceeded its existing 0.5 threshold on 700/1,198 frames
(58.4%). Counts by layout were `dev01` 172/286, `dev02` 195/302, `dev03`
194/306, and `dev04` 139/304. The first above-threshold frames were 43, 43,
45, and 91, respectively. Thus the `dev04` initial miss persists for longer
than in the other three clips, consistent with the earlier frame-48/selected
frame screen. These are detector score-coverage counts on human-controlled
trajectories, not labeled recall or autonomous reacquisition.

Visual review of each episode's last above-threshold frame found no visible
cube in any of the four; all show the exit corridor, and the predicted centers
fall near a frame edge. Scores remained about 0.55. These four correlated
examples confirm an open-exit/terminal-scene false-trigger concern already
seen in the earlier cube-detector pilot, but do not establish a general false
positive rate. The selected reviews are recorded in
[`cube_extent_visual_review_20261128.json`](cube_extent_visual_review_20261128.json).
Confidence is uncalibrated, target centers are not densely labeled, and the
replay does not simulate closed-loop movement. Keep the detector's control
gates unchanged until varied-view cube-positive and cube-absent labels support
a measured comparison.

### Screenshot review at puzzle transitions — 2026-11-28

Ten screenshots immediately at/after evaluator-reported pickup and button
activation transitions were compared with the full-timeline detector outputs.
The cube is visible in all ten. Rough horizontal centers place the prediction
within about 16 px on 6/10 screenshots; four sampled frames are farther away
(`dev01` frame 209, about 314 px; `dev03` frames 118, 228 and 234, about 34,
47 and 51 px). Several apparent passes are close to the 16 px boundary. This
is an approximate selected-frame screen, not a benchmark.

More importantly for action labels, the first pickup-receipt screenshot in
each layout still looks pre-lift: the cube is near the floor and there is no
visible carry beam. In the intentional `dev03` corrective pickup frame, the
cube is over the pad but held-versus-resting is visually uncertain. At the
activation-receipt frames, the cube is over a partly occluded pad and the carry
beam is visible, so a stable independent release is not established by those
stills. Evaluator event times help select frames but are not policy inputs and
do not provide exact input-to-render alignment. Per-frame labels and detector
outputs are in
[`cube_extent_visual_review_20261128.json`](cube_extent_visual_review_20261128.json).

### Floor-button cue candidate-density screen — 2026-11-28

The existing `observe_floor_button` cue missed the visible pad in all four
standard-spawn frames sampled from the human layout-validation cohort. A relaxed
red-component prototype recovered one candidate per initial frame, but selected
timeline review found reticle, exit-seam, and interaction ambiguities. The
offline utility `scripts/analysis/analyze_floor_button_timeline.py` now scans
every decoded frame of those four clips using the relaxed 640×360 mask and the
proposed 2:1 width-to-height shape filter. The result is in
[`button_timeline_full_20261128.json`](button_timeline_full_20261128.json).

Across 1,198 frames, the raw prototype had multiple candidates in 335 frames;
the shape filter reduced that count to 54. It left one or more candidates in
509 frames, compared with 772 for the raw prototype. These are candidate counts,
not target labels: absent detections may reflect occlusion or the pad being out
of view, and remaining candidates may still be false positives. The frames are
correlated and come from only four standard-spawn episodes. This screen does
not establish precision/recall, transfer, or readiness for controller use.
Contact sheets of all 54 multi-candidate frames show candidates on the
portal-gun area and cube surfaces alongside components on the button's red
pedestal during close interactions (for example `dev01` frame 101, `dev02`
frame 194, `dev03` frame 253, and `dev04` frame 216). The shape filter does not
identify which object produced a candidate, and a large red pedestal component
does not locate the pressure surface itself. These are qualitative examples,
not exhaustive per-component labels. Label candidate identity and pad
visibility on independently varied views before changing the deployed cue.

A frame-specific review of the seven reproduced sheets narrows these examples.
In `dev01` frames 101–105, the two distant boxes are fragments of one pad
assembly; frames 195–203 are too overlapped with the held cube and gun/beam to
assign reliably. In `dev02` frames 194–213, boxes overlap the red pad beneath
the cube and the gun/beam; frame 238 also flags a cube-top detail. In `dev03`
frames 253–265, one box consistently marks the cube's yellow top while the
other overlaps the occluded pad/foreground. In `dev04` frames 216 and 218, a
box covers the red pad beneath the cube, but another overlaps the foreground;
frames 219 and 233–235 include cube-top detections. This review confirms both
target fragments and obvious distractors, while leaving many components
ambiguous at contact-sheet scale. It is qualitative only: neighboring frames
are correlated, it is not a complete annotation set, and it supplies no
precision/recall or controller-readiness result. The cue remains experimental
and disconnected from control.

An additional component-level review sampled 11 candidate-rich interaction
frames across all four clips. Exact frame IDs, candidate boxes, qualitative
classes, bearing suitability, and source-video hashes are in
[`button_candidate_visual_review_20261128.json`](button_candidate_visual_review_20261128.json);
the numbered contact sheet is
[`button_candidate_visual_review_20261128.jpg`](button_candidate_visual_review_20261128.jpg).
It confirms that a visible pad may produce multiple separated fragments
(`dev01` frame 101), while close interactions often produce only biased or
mixed-content pad overlaps (`dev01` frame 201, `dev02` frames 194–205, and
`dev04` frames 216 and 234). Other candidates land on yellow cube detail
(`dev02` frame 238 and `dev03` frames 253, 261, and 271). None of the reviewed
close-interaction boxes provides a clean button-center bearing. This supports
the diagnosis that candidate identity and occlusion, rather than red-component
availability alone, limit the current cue. The review covers selected frames
from the same four human trajectories; it is not a benchmark, training set, or
evidence for control readiness.

### Deployed floor-button cue timeline replay — 2026-11-28

The utility `scripts/analysis/replay_floor_button_timeline.py` replayed the
existing `observe_floor_button` cue on all 1,198 frames from the same four
development clips. It checked both fixed crop variants (`include_high=False`
and `include_high=True`), pinned each source video hash to the human-capture
audit, and wrote per-frame detections and contiguous detection runs to
[`button_cue_full_timeline_20261128.json`](button_cue_full_timeline_20261128.json).

The cue returned a candidate on 231/1,198 frames (19.3%). The normal and
extended crop variants produced exactly the same frames and detections in this
cohort. Per-layout counts were `dev01` 27/286, `dev02` 89/302, `dev03` 41/306,
and `dev04` 74/304. First detections occurred at frames 179, 123, 229, and 106,
respectively, despite the button being visible in each frame-48 starting view.
These are outputs along a human-controlled action path, not autonomous target
discovery or reacquisition. No per-frame button-visibility labels exist, so the
231 detections cannot be called true positives and the misses cannot be called
false negatives. The result supports investigating weak/late cue coverage, but
does not quantify accuracy or justify changing thresholds or control behavior.

Visual inspection of the first detected frame in each clip found the returned
center on the red pad assembly: `dev01` frame 179 at x=0.327, y=0.942 on an
exposed but mostly cube-occluded pad; `dev02` frame 123 at x=0.048, y=0.582 on
a substantially clipped left-edge pad; `dev03` frame 229 at x=0.452, y=0.972
on a heavily occluded/cropped lower pad; and `dev04` frame 106 at x=0.096,
y=0.621 on a partly clipped left-edge pad. These four selected
locations support pad-assembly association for those frames only. They do not
show precise center localization, pressure-surface localization, or full-clip
precision/recall. Approximate assembly and red-top boxes, tied to source video
hashes and explicitly marked development-only, are in
[`button_start_frame_visual_labels_20261128.json`](button_start_frame_visual_labels_20261128.json).

Four cue-negative gap frames were also reviewed. In `dev01` frame 203 and
`dev03` frame 264, the pad is partly occluded and bottom-clipped but red pixels
remain visible (dim in `dev01`, more apparent in `dev03`). In `dev02` frame 150
and `dev04` frame 140, the pad is out of view. This small sample separates a
cue/perception challenge from a memory/reacquisition challenge, but does not
label the surrounding intervals or show that autonomous memory would solve
them. These observations share the same development-only JSON and source-hash
provenance.

At the last detected frame in each episode, `dev02` frame 256 (x=0.094,
y=0.904) and `dev03` frame 275 (x=0.965, y=0.967) overlap the visible pad rim,
but both are clipped and the latter is partly covered by the gun. `dev01` frame
231 (x=0.951, y=0.846) falls on a clipped yellow cube/ring region, while
`dev04` frame 241 (x=0.296, y=0.868) lies in the cube/inner-pad overlap and its
component identity is ambiguous. These four selected endpoint frames do not
provide full-clip labels or establish that the cue's returned centroid tracks
the pad surface.

Reproduce the `dev04` detector trace above with:

```bash
.venv/bin/python -m scripts.analysis.replay_cube_detector \
  model_attempts/human_layout_validation_v1/goal_reached/episode_20261128_122949_081027/video.mp4 \
  --checkpoint docs/local/puzzle-first-completion-k3mUjQ/pilot.pt \
  --frame 48 --frame 72 --frame 96 --frame 120 --frame 144 --frame 168 \
  --frame 192 --frame 216 --frame 240 --frame 264 --frame 288 \
  --output /tmp/shionn-dev04-cube-replay.json
```
