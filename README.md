# SHIONN — Self-learning Hybrid Independent Optical Neural Network

SHIONN is an experimental vision-based AI agent for *Portal 2*. It records
human demonstrations, learns a behavior-cloning policy from screen pixels, and
drives the live game through keyboard and mouse actions on Linux/Wayland.

The policy is vision-only. A separate training harness uses Source netconsole
events to detect chamber readiness and outcomes, but those events are never
provided to the model.

## March 2027 research submission

Demonstrate meaningful learned cube manipulation in a simple Portal 2
cube-button environment. The research objective is reusable visual behavior
across varied arrangements, not repeated completion of a single memorized
layout. The hybrid teacher remains independently runnable as an expert and
fallback. See the [delivery objective](docs/MARCH_2027_DELIVERY.md).

Start with the [documentation index](docs/README.md) for verified state,
delivery gates, and the next development action.

## Pipeline

```text
Portal 2 + chamber VScript
    ├── screen frames ────────────────┐
    ├── physical keyboard/mouse ──────┼── record_dataset.py
    └── netconsole outcome events ────┘          │
                                          episodes/<outcome>/
                                                  │
                                models.imitation.preprocess
                                                  │
                                   cached RGB/action arrays
                                                  │
                                  models.imitation.train_bc
                                                  │
                                         best.pt / last.pt
                                                  │
                     Portal 2 ← run_imitation.py ← inference.py
```

The current policy consumes four 320×180 RGB frames stacked as 12 channels. A
residual CNN produces eight independent binary controls (`W`, `A`, `S`, `D`,
jump, use, and both portal buttons) plus horizontal and vertical mouse actions.
The recorded crouch column is not part of the current ten-output policy.

## Technology

- Python, PyTorch, NumPy, and OpenCV
- `wf-recorder`/FFmpeg for Wayland screen capture and video
- `evdev` and Linux `uinput` for physical-input recording and virtual input
- Portal 2, Source netconsole, VScript, Puzzle Maker, and Hammer++
- Proton and Hyprland on the current workstation

## Quick start

Run commands from the repository root. The live recorder and runner require
Portal 2, a Wayland session, and access to `/dev/input` and `/dev/uinput`.

```bash
./install_dependencies.sh --all
./check_dependencies.sh
```

Record demonstrations and inspect the dataset:

```bash
.venv/bin/python record_dataset.py --map dataset_test1 --episodes 20
.venv/bin/python -m scripts.analysis.dataset_stats
```

Prepare successful expert demonstrations:

```bash
.venv/bin/python -m models.imitation.preprocess \
  --recordings-dir episodes/goal_reached
```

Train into a new run directory:

```bash
.venv/bin/python -m models.imitation.train_bc \
  --checkpoint-dir models/imitation/checkpoints/runs/candidate
```

Run or compare checkpoints:

```bash
./run_model.sh --checkpoint models/imitation/checkpoints/runs/candidate/best.pt

.venv/bin/python run_model_sequence.py \
  --checkpoint candidate=models/imitation/checkpoints/runs/candidate/best.pt \
  --map dataset_test1 --map evaluation1 --repeats 3 --keep-focused
```

Use the [CLI reference](docs/guides/CLI_REFERENCE.md) for all flags and defaults. Use
the [training runbook](docs/TRAINING_RUNBOOK.md), rather than the generic command
above, for the current workstation dataset and resource limits.

A local Plotly dashboard is available in [`dashboard`](dashboard/README.md).
It provides guarded controls for recording, benchmarking, and frozen-v3
training while continuing to call the same project CLIs.

## Data and generated artifacts

A finished recording contains:

```text
episodes/<outcome>/episode_<timestamp>/
├── video.mp4
├── actions.csv
└── metadata.json
```

Recordings, cached datasets, checkpoints, model-attempt videos, logs, and other
runtime artifacts are intentionally ignored by Git. On the current machine,
the large recording, cache, and checkpoint paths are symlinks into
`/mnt/extra/Project-SHIONN/`; mount that drive before any data or model work.

## Documentation

- [Start here](docs/README.md)
- [Puzzle operating guide](docs/guides/CUBE_BUTTON_PUZZLE.md)
- [CLI reference](docs/guides/CLI_REFERENCE.md)
- [Training runbook](docs/TRAINING_RUNBOOK.md)

## Repository map

```text
Project-SHIONN/
├── docs/                         maintained guides and runbooks
├── models/imitation/             dataset, network, training, and inference
├── portal_assets/scripts/        game-side VScript events
├── scripts/                      organized standalone commands
│   ├── analysis/                 offline analysis and audit utilities
│   ├── benchmarking/             benchmark commands
│   ├── diagnostics/              environment and puzzle tools
│   ├── experiments/              controlled experiment runners
│   ├── preparation/              data/run preparation
│   └── review/                   capture and episode review
├── tests/                        isolated Python tests
├── record_dataset.py             demonstration recorder
├── run_imitation.py              live policy runner
├── run_model_sequence.py         checkpoint/chamber comparison runner
├── benchmark_sequence.py         shared sequence summary module
├── wrapper.py                    netconsole and input control
└── recorder.py                   capture and episode primitives
```

## License and third-party notice

Original SHIONN source code and documentation are licensed under the
[GNU General Public License version 3 or later](LICENSE). You may redistribute
and modify them under GPL version 3 or, at your option, any later version.

Third-party dependencies retain their own licenses. *Portal 2*, Source, and
related trademarks and game assets belong to Valve Corporation and their
respective rights holders. This independent project is not affiliated with or
endorsed by Valve, and the SHIONN license does not grant rights to third-party
game assets or gameplay media.
