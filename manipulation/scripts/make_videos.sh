#!/bin/bash
# Both controllers on the same randomized hole: impedance control succeeds, position control hits the force limit.
set -euo pipefail
cd "$(dirname "$0")/.."
for controller in impedance position; do
    python scripts/run_episode.py --controller "$controller" --clearance-mm 0.2 --seed 139 \
        --video "results/videos/${controller}_0.2mm_seed139.mp4"
done
