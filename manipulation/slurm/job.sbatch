#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=peg_in_hole
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Run a command inside the container, CPU only. Submit from the project folder, e.g.
#   sbatch slurm/job.sbatch python -m pytest -q
#   sbatch slurm/job.sbatch python scripts/evaluate.py --workers 16
#   sbatch slurm/job.sbatch python scripts/run_episode.py --seed 3 --video results/videos/demo.mp4
set -euo pipefail
IMAGE="${IMAGE:-$(ls -t "$HOME"/containers/peg-in-hole-*.sqsh | head -1)}"
NAME="peg-in-hole-$SLURM_JOB_ID"
LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
trap 'enroot remove -f "$NAME" || true; rm -rf "$LOCAL"' EXIT

echo "job=$SLURM_JOB_ID host=$(hostname) image=$IMAGE command: $*"
enroot create -n "$NAME" "$IMAGE"
enroot start --rw -m "$PWD":/work -e MUJOCO_GL=osmesa -e MPLBACKEND=Agg -e PYTHONUNBUFFERED=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 "$NAME" \
    bash -c 'cd /work && export PATH=/opt/venv/bin:$PATH && exec "$@"' bash "$@"
