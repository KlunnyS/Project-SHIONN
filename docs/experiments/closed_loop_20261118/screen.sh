#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../../.."
case "${1:-plan}" in
  plan) flags=(--plan-only) ;;
  live) flags=() ;;
  *) echo "Usage: bash screen.sh [plan|live]" >&2; exit 2 ;;
esac
root=models/imitation/checkpoints/runs
sha256sum -c docs/experiments/closed_loop_20261118/checkpoints.sha256
exec .venv/bin/python run_model_sequence.py "${flags[@]}" \
  --checkpoint "deployed=$root/v5_recovery_proactive_v3/best.pt" \
  --checkpoint "onset=$root/turn_onset_comparison_v1/onset_window/endpoint.pt" \
  --map dataset_test1 --map dataset_test11 --map dataset_test12 \
  --repeats 1 --fps 24 --model-fps 24 --max-seconds 60 --countdown 3 \
  --post-preflight-settle 3 --output DP-1 --persistent-mouse --keep-focused \
  --hyprland-confine-pointer --no-launch --verbose \
  --recording-root model_attempts/sequences/closed_loop_20261118
