# SHIONN documentation

SHIONN is developing reusable visual puzzle-solving capabilities for simple,
spatially varied Portal 2 cube-button chambers. The March 2027 minimum is a
meaningful learned cube-manipulation demonstration; the existing hybrid
teacher remains an independent expert and fallback. See [delivery objectives](MARCH_2027_DELIVERY.md).

## Start here

1. [Current state](CURRENT_STATE.md)
2. [March 2027 delivery](MARCH_2027_DELIVERY.md)
3. [Next actions](NEXT_ACTIONS.md)
4. [Data requirements and human collection plan](DATA_REQUIREMENTS_AND_COLLECTION_PLAN.md)

Use these pages to orient a fresh session, then inspect the relevant code and
guides. The [documentation policy](DOCUMENTATION_POLICY.md) governs updates.

## Operational and technical references

- [Cube-button chamber and puzzle runs](guides/CUBE_BUTTON_PUZZLE.md)
- [CLI](guides/CLI_REFERENCE.md), [training runbook](TRAINING_RUNBOOK.md),
  [frozen data splits](guides/DATA_SPLIT.md), and [benchmarking](guides/BENCHMARKING.md)
- [Chamber authoring](guides/CHAMBER_AUTHORING.md), [registered starts](guides/REGISTERED_STARTS.md),
  and [Niri/Arch setup](guides/NIRI_ARCH_SETUP.md)
- [Program and data flow](architecture/PROGRAM_GUIDE.md), [recurrent policy](architecture/RECURRENT_IMITATION.md),
  [visual-goal contracts](architecture/VISUAL_GOAL_IMPLEMENTATION_2026_11_15.md), and
  [decision-rate contract](architecture/MODEL_DECISION_RATE.md)
- [Active cube perception pilot](experiments/cube_detection/README.md)
- [Button heatmap feasibility result, source-pixel labels](reviews/button_heatmap_feasibility_20261130_v2.json)
- [V9 coarse and fine behavior-cloning cycle](reviews/puzzle_bc_v9_coarse_training_cycle_20261207.md)
- [Offline analysis utilities](../scripts/analysis/README.md)
- [SHIONN Sandbox fallback](sandbox/README.md)

## Historical evidence

Consult the [archive and relocation inventory](archive/README.md) for specific
findings, reproductions, decisions, or constraints. Archived plans record past
proposals. The delivery and next-actions pages govern current work.

## Repository layout

- [Script organization](../scripts/README.md)
