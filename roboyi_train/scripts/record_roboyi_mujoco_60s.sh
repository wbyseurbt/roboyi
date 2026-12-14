#!/usr/bin/env bash
# MuJoCo recording with the same command sequence as the Isaac Lab demonstration.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
recording_dir="${1:-videos/mujoco_demo_60s}"
mkdir -p "$recording_dir"
MUJOCO_GL=egl ./scripts/python.sh robolab/scripts/mujoco/sim2sim_roboyi.py \
  --checkpoint "$project_dir/logs/rsl_rl/roboyi_flat/2026-11-11_15-40-39_roboyi_walk/model_5000.pt" \
  --headless --duration 60 --physics-dt 0.001 \
  --command-profile scripts/roboyi_demo_60s.json --velocity-arrows \
  --video "$recording_dir/rl-video-step-0.mp4" --output-dir "$recording_dir"
python3 scripts/annotate_roboyi_recording.py "$recording_dir"
