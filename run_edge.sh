#!/usr/bin/env bash
# Start the whole ROS 2 robot side for one mission and stop it when the edge agent finishes:
#   1. Isaac Sim host (sim/sim_host.py)        - the robot "hardware"
#   2. Nav2 (+ map server or slam_toolbox), RViz, rosbag   (ros/puppy_nav/launch/nav.launch.py)
#   3. the edge agent (edge_agent.py)          - runs the dispatch steps, writes results.json
#   4. the scorer (score_run.py)               - after the run: metrics.json from events + bag + world
#
#   ./run_edge.sh --dispatch missions/dispatch_one_room.json --world sim/worlds/one_room.json \
#                 --perceiver ground_truth --nav nav2 --map world [--headless] [--no-rviz] [--no-bag]
#
# Launcher options: --world FILE, --out DIR, --nav nav2|simple, --map world|slam, --headless,
# --no-rviz, --no-bag, --odom-noise SIGMA, --record (overview video <out>/demo.avi; or EDGE_RECORD=1). Every other option goes to edge_agent.py unchanged.
# Exit code: the edge agent's (0 SUCCEEDED, 2 HALTED/PENDING).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACSIM_PATH="${ISAACSIM_PATH:-$HERE/../isaacsim/_build/linux-x86_64/release}"

world="$HERE/sim/worlds/one_room.json"; out=""; nav="nav2"; map="world"
headless=""; rviz="true"; bag="true"; bench="false"; odom_noise="0"; agent_args=()
record="${EDGE_RECORD:-}"  # --record, or EDGE_RECORD=1 in the environment (e.g. for dashboard runs)
while (($#)); do
  case "$1" in
    --world) world="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --nav) nav="$2"; shift 2 ;;
    --map) map="$2"; shift 2 ;;
    --headless) headless="--headless"; rviz="false"; shift ;;
    --no-rviz) rviz="false"; shift ;;
    --no-bag) bag="false"; shift ;;
    --bench) bench="true"; shift ;;
    --odom-noise) odom_noise="$2"; shift 2 ;;
    --record) record="1"; shift ;;
    *) agent_args+=("$1"); shift ;;
  esac
done
out="${out:-$HERE/runs/$(date +%Y%m%d-%H%M%S)-edge-$nav}"
mkdir -p "$out"
world="$(realpath "$world")"

set +u; source /opt/ros/jazzy/setup.bash; set -u
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
namespace="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["robot"]["id"])' "$world")"

pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -INT -- "-$pid" 2>/dev/null; done
  # Give the process groups (the bag recorder in particular: it must finalise the file) up to 20 s to exit.
  for _ in $(seq 40); do
    alive=0
    for pid in "${pids[@]}"; do kill -0 -- "-$pid" 2>/dev/null && alive=1; done
    ((alive)) || break
    sleep 0.5
  done
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null; done
}
trap cleanup EXIT
trap 'exit 130' INT TERM

map_frame="none"; map_yaml=""
if [[ "$map" == "world" ]]; then
  map_frame="world"
  map_yaml="$(python3 "$HERE/sim/occupancy.py" "$world" "$out/map")" || exit 1
fi

echo "edge: starting sim host (/$namespace, map frame $map_frame) -> $out/sim_host.log"
setsid "$ISAACSIM_PATH/python.sh" "$HERE/sim/sim_host.py" --world "$world" --map-frame "$map_frame" \
  --odom-noise "$odom_noise" $headless ${record:+--record "$out/video_frames"} > "$out/sim_host.log" 2>&1 &
pids+=($!)

if [[ "$nav" == "nav2" ]]; then
  bag_dir=""; [[ "$bag" == "true" ]] && bag_dir="$out/bag"
  slam="false"; [[ "$map" == "slam" ]] && slam="true"
  echo "edge: starting Nav2 (slam=$slam, rviz=$rviz, bag=${bag_dir:-off}) -> $out/nav2.log"
  launch_args=(namespace:="$namespace" slam:="$slam" rviz:="$rviz")
  [[ -n "$map_yaml" ]] && launch_args+=(map:="$map_yaml")  # ros2 launch rejects empty values
  [[ -n "$bag_dir" ]] && launch_args+=(bag:="$bag_dir")
  setsid ros2 launch "$HERE/ros/puppy_nav/launch/nav.launch.py" "${launch_args[@]}" > "$out/nav2.log" 2>&1 &
  pids+=($!)
elif [[ "$bag" == "true" ]]; then
  setsid ros2 bag record -a --use-sim-time -o "$out/bag" > "$out/bag.log" 2>&1 &
  pids+=($!)
fi

if [[ "$bench" == "true" ]]; then
  echo "bench: scene readying; no mission dispatched. Stop from the dashboard when finished."
  while kill -0 "${pids[0]}" 2>/dev/null; do sleep 1; done
  exit 0
fi

python3 "$HERE/edge_agent.py" --world "$world" --out "$out" --nav "$nav" --map "$map" \
  --namespace "$namespace" "${agent_args[@]}"
code=$?
echo "edge: agent exited with $code"

# Stop the robot side first so the bag is closed, then score the run (scoring may read sim truth).
cleanup; pids=()
if [[ -n "$record" && -d "$out/video_frames" ]]; then
  "$ISAACSIM_PATH/python.sh" "$HERE/sim/assemble_video.py" --frames "$out/video_frames" --out "$out/demo.avi" \
    2>/dev/null | grep '^video:' && rm -rf "$out/video_frames" || echo "edge: video frames kept in $out/video_frames"
fi
if [[ -f "$out/events.jsonl" ]]; then
  python3 "$HERE/score_run.py" --run "$out" --world "$world" --namespace "$namespace" \
    || echo "edge: scoring failed (the run itself is unaffected)"
fi
exit $code
