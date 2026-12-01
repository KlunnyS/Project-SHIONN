# Script organization

Stable runtime entry points and shared runtime modules remain at the repository root because training, dashboard jobs, launchers, and compatibility contracts import them directly. Standalone commands are grouped by purpose:

- `analysis/` — offline scoring, audits and plots
- `benchmarking/` — standalone benchmark commands
- `diagnostics/` — bounded environment, input, and puzzle-tooling commands
- `experiments/` — controlled experiment runners
- `preparation/` — data and run preparation
- `review/` — capture and episode review

Run package commands from the repository root with `python -m scripts.<group>.<module>`. Check each command's help and guide before use; some diagnostics and preparation tools access live input, train models, or write data.
