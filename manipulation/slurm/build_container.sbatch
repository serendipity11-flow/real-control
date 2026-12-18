#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=peg_build
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/build_%j.out
#SBATCH --error=logs/build_%j.err
# Build the container image (CPU only). Submit from the project folder: sbatch slurm/build_container.sbatch
set -euo pipefail
TAG="${TAG:-$(date +%Y%m%d)}"
OUT="$HOME/containers/peg-in-hole-$TAG.sqsh"
BASE="$HOME/containers/ubuntu-24.04.sqsh"
NAME="peg-in-hole-build-$SLURM_JOB_ID"
[ -f "$OUT" ] && { echo "refusing to overwrite $OUT; set TAG=..." >&2; exit 1; }

LOCAL="/tmp/enroot-$(id -u)-peg-build"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
trap 'enroot remove -f "$NAME" || true' EXIT

enroot create -n "$NAME" "$BASE"
enroot start --root --rw -e DEBIAN_FRONTEND=noninteractive \
    -m "$PWD/slurm/requirements.lock.txt":/tmp/requirements.txt "$NAME" bash -s <<'INSIDE'
set -euo pipefail
apt-get update
apt-get install -y --no-install-recommends python3.12 python3.12-venv ca-certificates \
    libosmesa6 libegl1 libgl1 libglib2.0-0 fonts-dejavu-core
rm -rf /var/lib/apt/lists/*
python3.12 -m venv /opt/venv
/opt/venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt
MUJOCO_GL=osmesa /opt/venv/bin/python -c "
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=\".1\"/></worldbody></mujoco>')
d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m); r.update_scene(d); print('osmesa ok', r.render().shape, mujoco.__version__)"
INSIDE
enroot export -o "$OUT" "$NAME"
ls -la "$OUT"
