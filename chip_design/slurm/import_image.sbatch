#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=orfs_import
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Import the pinned OpenROAD-flow-scripts Docker image as an enroot image and check the tools.
# Submit from the chip_design folder: sbatch slurm/import_image.sbatch
set -euo pipefail
TAG="${TAG:-26Q4-797-g307a24571}"
OUT="$HOME/containers/orfs-$TAG.sqsh"
[ -f "$OUT" ] && { echo "exists: $OUT"; exit 0; }
mkdir -p "$HOME/containers"

LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
trap 'enroot remove -f orfs-check-$SLURM_JOB_ID 2>/dev/null || true; rm -rf "$LOCAL"' EXIT

enroot import -o "$LOCAL/orfs.sqsh" "docker://openroad/orfs:$TAG"
cp "$LOCAL/orfs.sqsh" "$OUT"
ls -la "$OUT"
echo "--- /etc/rc and /etc/environment of the image"
unsquashfs -cat "$OUT" etc/rc || true
unsquashfs -cat "$OUT" etc/environment || true
