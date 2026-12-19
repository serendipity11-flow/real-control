#!/bin/bash
# One ORFS run of sky130hd/gcd, RTL to routed layout, inside the ORFS container.
#   run_one.sh <clock_period_ns> <core_utilization_pct> <runs_dir>
# Writes <runs_dir>/clk<P>_u<U>/{config.mk,constraint.sdc,status.json,flow.log,work/...}
set -uo pipefail
CLK="$1"; UTIL="$2"; RUNS="$3"
TIMEOUT_S="${RUN_TIMEOUT_S:-2400}"
NAME="clk${CLK}_u${UTIL}"
DIR="$RUNS/$NAME"
ORFS="${ORFS_HOME:-/OpenROAD-flow-scripts}"
FLOW="$ORFS/flow"

[ -f "$DIR/status.json" ] && { echo "skip $NAME (done)"; exit 0; }
rm -rf "$DIR"; mkdir -p "$DIR"

# Constraint: the stock gcd SDC with only the clock period changed.
sed -E "s/^set clk_period .*/set clk_period $CLK/" "$FLOW/designs/sky130hd/gcd/constraint.sdc" > "$DIR/constraint.sdc"
grep -q "^set clk_period $CLK\$" "$DIR/constraint.sdc" || { echo "SDC edit failed" >&2; exit 1; }

# Config: the stock gcd config.mk with SDC_FILE and CORE_UTILIZATION replaced.
sed -E -e "s#^export SDC_FILE .*#export SDC_FILE = $DIR/constraint.sdc#" \
       -e "s/^export CORE_UTILIZATION .*/export CORE_UTILIZATION = $UTIL/" \
       "$FLOW/designs/sky130hd/gcd/config.mk" > "$DIR/config.mk"
grep -q "CORE_UTILIZATION = $UTIL\$" "$DIR/config.mk" || { echo "config edit failed" >&2; exit 1; }

START=$(date +%s.%N)
timeout "$TIMEOUT_S" make -C "$FLOW" DESIGN_CONFIG="$DIR/config.mk" WORK_HOME="$DIR/work" \
    NUM_CORES="${CORES_PER_RUN:-2}" ${EXTRA_MAKE_ARGS:-} > "$DIR/flow.log" 2>&1
RC=$?
END=$(date +%s.%N)
# No `make metadata`: that target uploads the metrics to an external QoR dashboard.
# collect.py reads the per-stage JSON in work/logs instead.

python3 - "$DIR" "$CLK" "$UTIL" "$RC" "$START" "$END" <<'PY'
import json, sys
d, clk, util, rc, t0, t1 = sys.argv[1:]
json.dump({"name": d.rstrip("/").split("/")[-1], "clock_ns": float(clk), "core_util_pct": float(util),
           "exit_code": int(rc), "timed_out": int(rc) == 124, "wall_s": float(t1) - float(t0)},
          open(f"{d}/status.json", "w"), indent=1)
PY
echo "$NAME rc=$RC wall=$(python3 -c "print(round($END-$START,1))")s"
