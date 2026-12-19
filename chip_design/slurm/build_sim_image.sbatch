#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=sim_build
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Build a small simulation image (Ubuntu 24.04 + Icarus Verilog) from the Ubuntu base image.
# Submit from the chip_design folder: sbatch slurm/build_sim_image.sbatch
set -euo pipefail
OUT="$HOME/containers/iverilog-$(date +%Y%m%d).sqsh"
BASE="$HOME/containers/ubuntu-24.04.sqsh"
NAME="sim-build-$SLURM_JOB_ID"
[ -f "$OUT" ] && { echo "exists: $OUT"; exit 0; }
LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
trap 'enroot remove -f "$NAME" || true; rm -rf "$LOCAL"' EXIT
enroot create -n "$NAME" "$BASE"
enroot start --root --rw -e DEBIAN_FRONTEND=noninteractive "$NAME" bash -c '
  set -e; apt-get update; apt-get install -y --no-install-recommends iverilog; rm -rf /var/lib/apt/lists/*
  iverilog -V 2>&1 | head -1'
enroot export -o "$OUT" "$NAME"
ls -la "$OUT"
