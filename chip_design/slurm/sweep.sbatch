#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=orfs_sweep
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Sweep clock period x core utilization for sky130hd/gcd inside the ORFS container.
# Submit from the chip_design folder:
#   sbatch slurm/sweep.sbatch                              # full 7 x 5 grid
#   CLOCKS="1.1" UTILS="38" sbatch slurm/sweep.sbatch      # stock settings only (smoke test)
#   LIB=libs/sky130_fd_sc_hd__ss_n40C_1v40.lib RUNS=runs/gcd_ss CSV=results/gcd_ss_sweep.csv \
#     CLOCKS="7 8 9 10 11 12 13" UTILS="50 60" sbatch slurm/sweep.sbatch   # optimize at the slow corner
# Finished runs (status.json present) are skipped, so resubmitting resumes.
set -euo pipefail
TAG="${TAG:-26Q4-797-g307a24571}"
IMAGE="$HOME/containers/orfs-$TAG.sqsh"
CLOCKS="${CLOCKS:-1.1 1.5 2.0 2.4 2.8 3.4 4.0}"
UTILS="${UTILS:-30 40 50 60 70}"
CORES_PER_RUN="${CORES_PER_RUN:-2}"
PARALLEL=$(( SLURM_CPUS_PER_TASK / CORES_PER_RUN ))
RUNS="${RUNS:-runs/gcd_sweep}"
CSV="${CSV:-results/gcd_sweep.csv}"
LIB="${LIB:-}"   # a Liberty file under this folder to use instead of the platform's typical corner
EXTRA=""; [ -z "$LIB" ] || { [ -f "$LIB" ] || { echo "no $LIB" >&2; exit 1; }; EXTRA="LIB_FILES=/work/$LIB"; }

NAME="orfs-$SLURM_JOB_ID"
LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$RUNS" results
trap 'enroot remove -f "$NAME" || true; rm -rf "$LOCAL"' EXIT

echo "job=$SLURM_JOB_ID host=$(hostname) image=$IMAGE clocks=[$CLOCKS] utils=[$UTILS] parallel=$PARALLEL x $CORES_PER_RUN cores lib=[${LIB:-platform tt}] runs=$RUNS"
enroot create -n "$NAME" "$IMAGE"
# enroot copies the image's multi-line OCI description label unescaped into /etc/rc, which breaks it; replace it.
cat > "$ENROOT_DATA_PATH/$NAME/etc/rc" <<'RC'
cd /OpenROAD-flow-scripts || exit 1
if [ $# -gt 0 ]; then exec "$@"; else exec /bin/bash; fi
RC
enroot start --rw -m "$PWD":/work -e CLOCKS="$CLOCKS" -e UTILS="$UTILS" -e CORES_PER_RUN="$CORES_PER_RUN" \
    -e PARALLEL="$PARALLEL" -e RUNS="/work/$RUNS" -e CSV="/work/$CSV" -e EXTRA_MAKE_ARGS="$EXTRA" "$NAME" bash -s <<'INSIDE'
set -euo pipefail
cd /OpenROAD-flow-scripts
set +u; [ -f env.sh ] && source env.sh >/dev/null; set -u
for d in /OpenROAD-flow-scripts/tools/install/*/bin; do [ -d "$d" ] && export PATH="$d:$PATH"; done
cd /work
echo "PATH=$PATH"; which openroad yosys
openroad -version; yosys -V
for c in $CLOCKS; do for u in $UTILS; do echo "$c $u"; done; done \
  | xargs -P "$PARALLEL" -L 1 bash -c 'bash scripts/run_one.sh "$0" "$1" "$RUNS"' || echo "some runs failed (see runs/*/flow.log)"
python3 scripts/collect.py "$RUNS" "$CSV"
INSIDE
