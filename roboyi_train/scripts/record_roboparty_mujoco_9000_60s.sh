#!/usr/bin/env bash
# RoboParty model_9000, matching the Roboyi Isaac Lab video's 60-second command sequence.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
recording_dir="${1:-videos/roboparty_mujoco_9000_60s}"
mkdir -p "$recording_dir"
MUJOCO_GL=egl ./scripts/python.sh robolab/scripts/mujoco/record_rpo_demo.py \
  --checkpoint "$project_dir/logs/rsl_rl/rpo_flat/2026-11-09_00-28-01/model_9000.pt" \
  --command-profile scripts/roboyi_demo_60s.json --duration 60 --video \
  --output-dir "$recording_dir"
python3 scripts/annotate_roboyi_recording.py "$recording_dir"
