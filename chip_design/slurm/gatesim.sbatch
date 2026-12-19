#!/bin/bash
#SBATCH --account=mitarbeiter
#SBATCH --job-name=gatesim
#SBATCH --partition=l40s
#SBATCH --qos=l40s-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Gate-level simulation of one sign-off run: the same testbench on the RTL, the synthesized
# netlist and the final routed netlist, then a cycle-by-cycle comparison of the three logs.
# Needs a finished slurm/signoff.sbatch run and the image from slurm/build_sim_image.sbatch.
# Submit from the chip_design folder:  CLK=2.8 UTIL=60 N=2000 sbatch slurm/gatesim.sbatch
set -euo pipefail
ORFS_IMAGE="$HOME/containers/orfs-${TAG:-26Q4-797-g307a24571}.sqsh"
SIM_IMAGE="${SIM_IMAGE:-$(ls -t "$HOME"/containers/iverilog-*.sqsh | head -1)}"
CLK="${CLK:-2.8}"; UTIL="${UTIL:-60}"; N="${N:-2000}"; SEED="${SEED:-1}"
RUN="runs/signoff/clk${CLK}_u${UTIL}"
NET="$RUN/work/results/sky130hd/gcd/base"
OUT="runs/gatesim/clk${CLK}_u${UTIL}"
[ -f "$NET/6_final.v" ] || { echo "no $NET/6_final.v: run slurm/signoff.sbatch first" >&2; exit 1; }
mkdir -p "$OUT"
LOCAL="/tmp/enroot-$(id -u)-$SLURM_JOB_ID"
export ENROOT_RUNTIME_PATH="$LOCAL/run" ENROOT_DATA_PATH="$LOCAL/data"
export ENROOT_CACHE_PATH="$LOCAL/cache" ENROOT_TEMP_PATH="$LOCAL/tmp"
mkdir -p "$ENROOT_RUNTIME_PATH" "$ENROOT_DATA_PATH" "$ENROOT_CACHE_PATH" "$ENROOT_TEMP_PATH"
trap 'enroot remove -f orfs-$SLURM_JOB_ID sim-$SLURM_JOB_ID 2>/dev/null || true; rm -rf "$LOCAL"' EXIT
echo "job=$SLURM_JOB_ID host=$(hostname) run=$RUN n=$N seed=$SEED sim_image=$SIM_IMAGE"

# 1. In the ORFS image: copy the RTL out and turn both netlists into simulatable Verilog.
enroot create -n "orfs-$SLURM_JOB_ID" "$ORFS_IMAGE"
cat > "$ENROOT_DATA_PATH/orfs-$SLURM_JOB_ID/etc/rc" <<'RC'
cd /OpenROAD-flow-scripts || exit 1
if [ $# -gt 0 ]; then exec "$@"; else exec /bin/bash; fi
RC
enroot start -m "$PWD":/work -e NET="/work/$NET" -e OUT="/work/$OUT" "orfs-$SLURM_JOB_ID" bash -s <<'INSIDE'
set -euo pipefail
export PATH=/OpenROAD-flow-scripts/tools/install/yosys/bin:$PATH
LIB=/OpenROAD-flow-scripts/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
cp /OpenROAD-flow-scripts/flow/designs/src/gcd/gcd.v "$OUT/rtl_gcd.v"
for pair in "1_2_yosys.v:gl_synth.v" "6_final.v:gl_final.v"; do
  in="${pair%%:*}"; out="${pair##*:}"
  sed -e "s#@LIB@#$LIB#" -e "s#@NETLIST@#$NET/$in#" -e "s#@OUT@#$OUT/$out#" /work/sim/gl_model.ys > "$OUT/${out%.v}.ys"
  yosys -q -l "$OUT/${out%.v}_yosys.log" -s "$OUT/${out%.v}.ys"
  echo "== $in -> $out: cells in the netlist, and what is left after flatten"
  grep -c "sky130_fd_sc_hd__" "$NET/$in" || true
  echo "cells left without a logic model after flatten (deleted; should be physical-only cells or none):"
  grep -E "^[0-9]+ objects" "$OUT/${out%.v}_yosys.log" || true
  echo "primitive cells after flatten:"; grep -E "^ +[0-9]+ +cells$" "$OUT/${out%.v}_yosys.log" | tail -1 || true
done
INSIDE

# 2. In the Icarus image: run the testbench on all three and compare the logs.
enroot create -n "sim-$SLURM_JOB_ID" "$SIM_IMAGE"
enroot start -m "$PWD":/work -e OUT="/work/$OUT" -e N="$N" -e SEED="$SEED" "sim-$SLURM_JOB_ID" bash -s <<'INSIDE'
set -uo pipefail
cd "$OUT"
iverilog -V 2>&1 | head -1
for v in rtl_gcd gl_synth gl_final; do
  echo "== simulate $v"
  iverilog -g2012 -o "$v.vvp" /work/sim/tb_gcd.v "$v.v" 2>&1 | tail -5
  ( time vvp -n "$v.vvp" +n="$N" +seed="$SEED" +log="$v.log" ) 2>&1 | grep -vE "^$|^user|^sys"
done
echo "== compare logs (index a b result cycles)"
wc -l rtl_gcd.log gl_synth.log gl_final.log
for v in gl_synth gl_final; do
  if cmp -s rtl_gcd.log "$v.log"; then echo "$v: identical to RTL, cycle by cycle"; else echo "$v: DIFFERS from RTL"; diff rtl_gcd.log "$v.log" | head; fi
done
md5sum rtl_gcd.log gl_synth.log gl_final.log
INSIDE
