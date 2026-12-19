#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=sdfsim
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Timing simulation of one sign-off run with SDF delays from OpenSTA.
#  1. ORFS image: write the SDF (final layout + SPEF parasitics, typical corner) and Verilog cell
#     models with timing paths generated from the same Liberty file (sim/lib2verilog.py).
#  2. Icarus image: RTL and zero-delay gates at the sign-off clock as references; the SDF-annotated
#     gates at the sign-off clock with the full test; then faster clocks, to find where the real
#     delays start to break the design. Zero-delay gates also run at the fastest clock: they never fail.
# Submit from the chip_design folder:  CLK=2.8 UTIL=60 sbatch slurm/sdfsim.sbatch
set -euo pipefail
ORFS_IMAGE="$HOME/containers/orfs-${TAG:-26Q4-797-g307a24571}.sqsh"
SIM_IMAGE="${SIM_IMAGE:-$(ls -t "$HOME"/containers/iverilog-*.sqsh | head -1)}"
CLK="${CLK:-2.8}"; UTIL="${UTIL:-60}"; N="${N:-2000}"; N_SWEEP="${N_SWEEP:-300}"
PERIODS="${PERIODS:-2.8 2.7 2.6 2.5 2.45 2.4 2.35 2.3 2.25 2.2 2.1 2.0 1.8 1.6}"
NET="runs/signoff/clk${CLK}_u${UTIL}/work/results/sky130hd/gcd/base"
OUT="runs/sdfsim/clk${CLK}_u${UTIL}"
[ -f "$NET/6_final.odb" ] || { echo "no $NET/6_final.odb: run slurm/signoff.sbatch first" >&2; exit 1; }
mkdir -p "$OUT"
LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
trap 'enroot remove -f orfs-$SLURM_JOB_ID sim-$SLURM_JOB_ID 2>/dev/null || true; rm -rf "$LOCAL"' EXIT
echo "job=$SLURM_JOB_ID clk=$CLK util=$UTIL n=$N n_sweep=$N_SWEEP periods=[$PERIODS]"

enroot create -n "orfs-$SLURM_JOB_ID" "$ORFS_IMAGE"
cat > "$ENROOT_DATA_PATH/orfs-$SLURM_JOB_ID/etc/rc" <<'RC'
cd /OpenROAD-flow-scripts || exit 1
if [ $# -gt 0 ]; then exec "$@"; else exec /bin/bash; fi
RC
enroot start -m "$PWD":/work -e NET="/work/$NET" -e OUT="/work/$OUT" "orfs-$SLURM_JOB_ID" bash -s <<'INSIDE'
set -euo pipefail
export PATH=/OpenROAD-flow-scripts/tools/install/OpenROAD/bin:$PATH
export LIB=/OpenROAD-flow-scripts/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
export ODB="$NET/6_final.odb" SDC="$NET/6_final.sdc" SPEF="$NET/6_final.spef"
export SDF="$OUT/gcd.sdf" REPORT="$OUT/sta_report.txt"
openroad -exit -no_init /work/sim/write_sdf.tcl > "$OUT/write_sdf.log" 2>&1 || { tail -20 "$OUT/write_sdf.log"; exit 1; }
head -4 "$REPORT"
echo "SDF: $(grep -c "(CELL" "$SDF") cells, $(grep -c IOPATH "$SDF") IOPATH, $(grep -c INTERCONNECT "$SDF") INTERCONNECT, $(grep -cE "SETUP|HOLD" "$SDF") timing checks"
cp "$NET/6_final.v" "$OUT/gl_final_net.v"
cp /OpenROAD-flow-scripts/flow/designs/src/gcd/gcd.v "$OUT/rtl_gcd.v"
/opt/orfs-python/bin/python3 /work/sim/lib2verilog.py "$LIB" "$OUT/gl_final_net.v" "$OUT/cells_timing.v"
/opt/orfs-python/bin/python3 /work/sim/prep_sdf.py "$OUT/gl_final_net.v" "$SDF" "$OUT/gl_final_icarus.v" "$OUT/gcd_icarus.sdf"
INSIDE

enroot create -n "sim-$SLURM_JOB_ID" "$SIM_IMAGE"
enroot start -m "$PWD":/work -e OUT="/work/$OUT" -e N="$N" -e N_SWEEP="$N_SWEEP" -e PERIODS="$PERIODS" \
    -e CLK="$CLK" "sim-$SLURM_JOB_ID" bash -s <<'INSIDE'
set -uo pipefail
cd "$OUT"
TB=/work/sim/tb_gcd.v
iverilog -V 2>&1 | head -1
iverilog -g2012 -o rtl.vvp "$TB" rtl_gcd.v
iverilog -g2012 -o gl_zero.vvp "$TB" gl_final_icarus.v cells_timing.v                 # specify ignored: zero delay
iverilog -g2012 -gspecify -DSDF_FILE='"gcd_icarus.sdf"' -o gl_sdf.vvp "$TB" gl_final_icarus.v cells_timing.v

echo "== references and the full SDF test at the sign-off clock, $CLK ns"
vvp -n rtl.vvp     +period=$CLK +n=$N +log=rtl_$CLK.log | grep -E "PASS|FAIL"
vvp -n gl_zero.vvp +period=$CLK +n=$N +log=zero_$CLK.log | grep -E "PASS|FAIL"
( time vvp -n gl_sdf.vvp -sdf-verbose +period=$CLK +n=$N +log=sdf_$CLK.log > sdf_$CLK.out 2>&1 ) 2> sdf_$CLK.time
grep -E "^(PASS|FAIL)|MISMATCH" sdf_$CLK.out | head -5; grep real sdf_$CLK.time
echo "SDF annotation warnings by kind (INTERCONNECT is expected; anything else means delays were lost):"
grep "SDF WARNING" sdf_$CLK.out | sed -E 's/^[^ ]*:[0-9]+: ?//; s/[0-9]+/N/g' | sort | uniq -c | sort -rn
OTHER=$(grep "SDF WARNING" sdf_$CLK.out | grep -vc "INTERCONNECT not supported")
echo "warnings other than INTERCONNECT: $OTHER"
for v in zero sdf; do cmp -s rtl_$CLK.log ${v}_$CLK.log && echo "$v at $CLK ns: log identical to RTL" || echo "$v at $CLK ns: log DIFFERS from RTL"; done

echo "== clock sweep, $N_SWEEP random tests each, stop after 10 errors"
for p in $PERIODS; do
  echo "$p"
done | xargs -P 8 -I{} sh -c 'vvp -n gl_sdf.vvp +period={} +n=$N_SWEEP +maxerr=10 +watchdog=70000 +log=sweep_sdf_{}.log > sweep_sdf_{}.out 2>&1'
for p in $PERIODS; do printf "SDF   %5s ns: " $p; grep -E "^(PASS|FAIL)" sweep_sdf_$p.out || echo "no result"; grep -m2 -E "MISMATCH|TIMEOUT" sweep_sdf_$p.out | sed 's/^/                 /'; done
FAST=$(echo $PERIODS | tr ' ' '\n' | sort -n | head -1)
printf "zero  %5s ns: " $FAST; vvp -n gl_zero.vvp +period=$FAST +n=$N_SWEEP +maxerr=10 +watchdog=70000 +log=sweep_zero_$FAST.log | grep -E "^(PASS|FAIL)"
INSIDE
