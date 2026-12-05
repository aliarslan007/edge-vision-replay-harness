#!/usr/bin/env bash
# One lineage run on the Pi: starts the power logger and a memory poller, runs the harness
# command, stops both, then prints the numbers for the lineage table.
#
# Usage (from the repo folder):
#   ./pi_step.sh L1 python3 run_replay.py ... --out runs/L1 --tag L1
# The first argument is the step name; everything after it is the harness command.
# Results: runs/<step>/ (harness) plus runs/<step>_power.csv and runs/<step>_mem.txt
set -u
STEP="$1"; shift
mkdir -p runs
POWER="runs/${STEP}_power.csv"
MEM="runs/${STEP}_mem.txt"
PL="${POWER_LOGGER:-$HOME/a2/power_logger.py}"

[ -e "$POWER" ] && { echo "runs/${STEP}_power.csv already exists: pick a new step name"; exit 1; }

python3 "$PL" --out "$POWER" 2>/dev/null &
PPID_LOG=$!
( while true; do
    # RSS of llama-server in kB, plus system used memory in MB
    echo "$(date +%s) $(ps -o rss= -C llama-server | awk '{s+=$1} END {print s+0}') $(free -m | awk '/Mem:/ {print $3}')"
    sleep 1
  done ) > "$MEM" &
PMEM=$!
sleep 2

echo "[$STEP] started $(date '+%H:%M:%S')  throttled before: $(vcgencmd get_throttled)"
"$@"
RC=$?
sleep 2
kill -INT $PPID_LOG 2>/dev/null; kill $PMEM 2>/dev/null; wait $PPID_LOG 2>/dev/null
echo "[$STEP] finished $(date '+%H:%M:%S') (exit $RC)  throttled after: $(vcgencmd get_throttled)"

OUT=$(python3 - "$@" <<'EOF'
import sys
a = sys.argv[1:]
print(a[a.index("--out") + 1] if "--out" in a else "")
EOF
)
python3 "$(dirname "$0")/step_summary.py" --run "$OUT" --power "$POWER" --mem "$MEM" --step "$STEP"
