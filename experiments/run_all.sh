#!/usr/bin/env bash
# Run the simulator experiments back to back, unattended: E1 (24 runs), E2 (8), E3 (7, via the dashboard).
# Waits until the simulator and the dashboard are idle first. Log: experiments/results/run_all.log
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/usr/bin/python3
mkdir -p "$HERE/results"
exec > >(tee -a "$HERE/results/run_all.log") 2>&1
busy() {
  pgrep -f "sim_host.py|edge_agent.py" >/dev/null && return 0
  [ "$(curl -s http://127.0.0.1:8787/api/state | $PY -c 'import json,sys;print((json.load(sys.stdin).get("job") or {}).get("status"))')" = "running" ]
}
echo "$(date '+%F %T') waiting for an idle simulator"
while busy; do sleep 20; done
echo "$(date '+%F %T') start"
# Smoke check: the first run must be scored, else stop before burning hours on a broken setup.
$PY "$HERE/run_batch.py" --experiment E1 --seeds 1 --conditions vlm_live --screen-seeds 1
if [ ! -f "$HERE/results/E1/vlm_live/seed1/edge/metrics.json" ]; then
  echo "$(date '+%F %T') ABORT: the first run was not scored; see $HERE/results/E1/vlm_live/seed1/run.log"
  exit 1
fi
$PY "$HERE/run_batch.py" --experiment E1 --seeds 1-8 --screen-seeds 1
$PY "$HERE/run_batch.py" --experiment E2 --seeds 1-4 --screen-seeds 1
$PY "$HERE/run_recovery.py"
echo "$(date '+%F %T') all simulator experiments finished"
