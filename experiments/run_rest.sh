#!/usr/bin/env bash
# After run_all.sh: merge the near-centre arrival fix, run E1 vlm_live_fixed on the same 8 layouts, then
# E2 (parallel vs solo) on seeds 1-4 with the fix. The pre-fix E2 seed 1 runs are kept in results/E2_prefix
# (both timed out on "inspect apple", the bug the fix addresses). Log: experiments/results/run_all.log
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/usr/bin/python3
exec >> "$HERE/results/run_all.log" 2>&1
while pgrep -f "experiments/run_all.sh" >/dev/null; do sleep 20; done
echo "$(date '+%F %T') run_rest: merging fix/near-centre-arrival"
git -C "$HERE/.." merge --ff-only fix/near-centre-arrival || { echo "merge failed: stopping"; exit 1; }
$PY "$HERE/run_batch.py" --experiment E1 --seeds 1-8 --conditions vlm_live_fixed --screen-seeds 1
if [ -d "$HERE/results/E2" ] && [ ! -d "$HERE/results/E2_prefix" ]; then mv "$HERE/results/E2" "$HERE/results/E2_prefix"; fi
echo "$(date '+%F %T') run_rest: E2 with the fix"
$PY "$HERE/run_batch.py" --experiment E2 --seeds 1-4 --screen-seeds 1
echo "$(date '+%F %T') run_rest: finished"
