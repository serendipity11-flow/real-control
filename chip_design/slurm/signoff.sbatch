#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=orfs_signoff
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Sign-off checks for one setting of the sweep: reruns the flow with logic-equivalence checks on
# (LEC_CHECK=1, Kepler Formal), then KLayout DRC and LVS with the sky130hd Python decks.
# Submit from the chip_design folder:  CLK=2.8 UTIL=60 sbatch slurm/signoff.sbatch
# Optimized at the slow corner:  LIB=libs/sky130_fd_sc_hd__ss_n40C_1v40.lib RUNS=runs/signoff_ss \
#     CSV=results/signoff_ss.csv CLK=... UTIL=... sbatch slurm/signoff.sbatch
set -euo pipefail
TAG="${TAG:-26Q4-797-g307a24571}"
IMAGE="$HOME/containers/orfs-$TAG.sqsh"
CLK="${CLK:-2.8}"; UTIL="${UTIL:-60}"
RUNS="${RUNS:-runs/signoff}"; CSV="${CSV:-results/signoff.csv}"; LIB="${LIB:-}"
EXTRA="LEC_CHECK=1"; [ -z "$LIB" ] || { [ -f "$LIB" ] || { echo "no $LIB" >&2; exit 1; }; EXTRA="$EXTRA LIB_FILES=/work/$LIB"; }
NAME="orfs-$SLURM_JOB_ID"
LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH" "$RUNS"
trap 'enroot remove -f "$NAME" || true; rm -rf "$LOCAL"' EXIT

echo "job=$SLURM_JOB_ID host=$(hostname) image=$IMAGE clk=$CLK util=$UTIL lib=[${LIB:-platform tt}] runs=$RUNS"
enroot create -n "$NAME" "$IMAGE"
# enroot copies the image's multi-line OCI description label unescaped into /etc/rc, which breaks it; replace it.
cat > "$ENROOT_DATA_PATH/$NAME/etc/rc" <<'RC'
cd /OpenROAD-flow-scripts || exit 1
if [ $# -gt 0 ]; then exec "$@"; else exec /bin/bash; fi
RC
enroot start --rw -m "$PWD":/work -e CLK="$CLK" -e UTIL="$UTIL" -e RUNS="/work/$RUNS" -e CSV="/work/$CSV" \
    -e EXTRA="$EXTRA" "$NAME" bash -s <<'INSIDE'
set -uo pipefail
cd /OpenROAD-flow-scripts
set +u; [ -f env.sh ] && source env.sh >/dev/null; set -u
for d in /OpenROAD-flow-scripts/tools/install/*/bin; do [ -d "$d" ] && export PATH="$d:$PATH"; done
cd /work
CORES_PER_RUN=4 EXTRA_MAKE_ARGS="$EXTRA" bash scripts/run_one.sh "$CLK" "$UTIL" "$RUNS"
DIR="$RUNS/clk${CLK}_u${UTIL}"
cat "$DIR/status.json"
echo "=== LEC lines from the flow log"
grep -inE "lec|equivalen|kepler" "$DIR/flow.log" | grep -viE "^.*export|_lec\.v:" | tail -20
for t in drc lvs; do
  echo "=== make $t"
  ( time make -C /OpenROAD-flow-scripts/flow DESIGN_CONFIG="$DIR/config.mk" WORK_HOME="$DIR/work" ${EXTRA#LEC_CHECK=1} $t ) \
     > "$DIR/$t.log" 2>&1; echo "rc=$?"; tail -15 "$DIR/$t.log"
done
# The ORFS sky130hd deck ships with FEOL = False (transistor-level rules off). Run it once more with them on.
PD=/OpenROAD-flow-scripts/flow/platforms/sky130hd/drc
sed -E 's/^FEOL = False/FEOL = True/' "$PD/sky130hd_drc.py" > "$PD/sky130hd_drc_feol.py"
grep -q "^FEOL = True" "$PD/sky130hd_drc_feol.py" || echo "WARNING: FEOL switch not found"
echo "=== DRC with FEOL rules"
( time python3 /OpenROAD-flow-scripts/flow/util/klayout_drc.py --deck="$PD/sky130hd_drc_feol.py" \
    --in-gds="$DIR/work/results/sky130hd/gcd/base/6_final.gds" --report-file="$DIR/drc_feol.lyrdb" ) \
    > "$DIR/drc_feol.log" 2>&1; echo "rc=$?"; tail -12 "$DIR/drc_feol.log"
python3 - "$DIR/drc_feol.lyrdb" <<'PY'
import sys, re, collections
txt = open(sys.argv[1]).read()
cats = collections.Counter(re.findall(r"<item>\s*<tags/>\s*<category>'?([^<']+)'?</category>", txt))
print("violations by rule:", dict(cats.most_common(15)) or "none")
PY
python3 scripts/collect.py "$RUNS" "$CSV"
INSIDE
