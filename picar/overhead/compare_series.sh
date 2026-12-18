#!/bin/bash
# A series of runs from the same start, through the obstacles as placed (Git Bash).
#   compare_series.sh X Y HEADING_DEG model.pt flowcar.npz model.pt flowcar.npz ...
# Needs the SSH tunnel open; restarts the Pi daemon before every run.
# Each run: wait until the car stands on the start box, fresh Pi daemon, drive.py (operator arms with SPACE).
START_X=${1:-0.168}; START_Y=${2:-0.161}; START_DEG=${3:-20.4}; shift 3; MODELS="$@"; TOTAL=$#
OVERHEAD="$(cd "$(dirname "$0")" && pwd)"
SCRATCH="$OVERHEAD/data/series-logs"; mkdir -p "$SCRATCH"
PY="$OVERHEAD/../.venv-overhead/Scripts/python.exe"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o HostKeyAlias=192.168.178.23 -o StrictHostKeyChecking=yes yi@192.168.0.201"
cd "$OVERHEAD" || exit 1
stop_daemon() { $SSH 'pkill -INT -f overhead_daemon.py; sleep 1; pgrep -f overhead_daemon.py >/dev/null && pkill -KILL -f overhead_daemon.py; true' >/dev/null 2>&1; }
trap stop_daemon EXIT
n=0
for model in $MODELS; do
    n=$((n + 1))
    name=$([ "$model" = model.pt ] && echo "current controller" || echo "NormFlowSDE controller")
    "$PY" "$OVERHEAD/wait_for_start.py" "$START_X" "$START_Y" "$START_DEG" "run $n of $TOTAL: $name" 2>"$SCRATCH/wait-$n.log"
    code=$?
    if [ $code -ne 0 ]; then echo "series stopped before run $n (code $code: 1 = key or time limit, 2 = camera) $(grep -v WARN "$SCRATCH/wait-$n.log" | tail -2)"; exit 0; fi
    stop_daemon
    $SSH 'cd ~/picar_target && exec python3 -u python/overhead_daemon.py --hardware-ready --no-preview' >"$SCRATCH/daemon-compare-$n.log" 2>&1 &
    ready=0
    for _ in $(seq 1 15); do
      if $SSH 'test -S /tmp/picar-overhead-yi/control.sock && pgrep -f overhead_daemon.py >/dev/null && [ $(( $(date +%s) - $(stat -c %Y /tmp/picar-overhead-yi/control.sock) )) -lt 120 ]' 2>/dev/null; then ready=1; break; fi
      sleep 1
    done
    if [ "$ready" != 1 ]; then echo "run $n: daemon did not start"; exit 1; fi
    sleep 1
    out=$("$PY" -u drive.py --goto 0.72 0.48 --detect --clearance 0.04 --model "$model" --particles 4 --seconds 20 2>&1 | grep -v WARN)
    echo "run $n [$model]: $(echo "$out" | grep -E 'drive-.*csv|link:|distance from route|found|Traceback|Error|not driving' | tr '\n' ' ')"
    case "$out" in *Traceback*) echo "stopping on error"; exit 1;; esac
done
echo "series finished"
