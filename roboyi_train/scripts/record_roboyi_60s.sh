#!/usr/bin/env bash
# Record the selected Roboyi policy with forward-speed and left/right-turn commands.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
recording_dir="${1:-videos/roboyi_demo_60s}"
./scripts/python.sh robolab/scripts/rsl_rl/play.py \
  --task Roboyi-Flat --num_envs 1 --plane --headless \
  --checkpoint "$project_dir/logs/rsl_rl/roboyi_flat/2026-11-11_15-40-39_roboyi_walk/model_5000.pt" \
  --video --video_length 3000 \
  --command-profile scripts/roboyi_demo_60s.json \
  --follow-camera --video-output-dir "$recording_dir"

python3 scripts/annotate_roboyi_recording.py "$recording_dir"
