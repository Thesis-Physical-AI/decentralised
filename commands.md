# Physical AI startup commands
# Copy the section you need into a terminal. Do not run this whole file as a script.
# Prerequisites: existing central/edge .venv environments, local model weights,
# built Isaac Sim, and GEMINI_API_KEY configured in centralized/.env.

# ============================================================================
# 1. DASHBOARD / UI SERVER — recommended entry point
# ============================================================================
cd "$HOME/Desktop/Projects/centralized"
.venv/bin/python mission_dashboard.py

# In another terminal, open the UI:
xdg-open http://127.0.0.1:8787

# Submit a natural-language mission in the UI. Choose Isaac Sim and leave
# "Continue validated recoveries automatically" checked (it is checked by default).
# Choose ground-truth perception for a baseline without the VLM, or VLM camera for
# the live visual controller. The dashboard runs central planning, opens Isaac Sim
# visibly, keeps that same simulator session alive, ingests feedback, and activates
# eligible validated replans after a halted mission.
# If clarification or a recovery review is required, answer/confirm in the UI;
# the robot remains paused until the replacement plan is approved.
# The UI and its HTTP server are the same process; there is no separate UI build.
# Results: centralized/outputs/dashboard/<run-id>/
# Use Stop run in the UI to stop a mission. Ctrl+C stops the dashboard server.
# Do not run a manual robot mission at the same time as a dashboard mission.

# ============================================================================
# 2. VLM SERVER — optional manual startup, in its own terminal
# ============================================================================
# Skip this if the server is already running; the dashboard can start it for you.
cd "$HOME/Desktop/Projects/decentralised"
.venv/bin/python vlm_server/smolvlm_server.py \
  --model models/SmolVLM-Instruct \
  --profile workstation_gpu_live

# In another terminal, view the VLM camera and answers:
xdg-open http://127.0.0.1:8765/view

# Check VLM server readiness:
curl --fail http://127.0.0.1:8765/health

# ============================================================================
# 3. MANUAL CENTRALIZED -> DECENTRALIZED -> FEEDBACK -> REPLANNING SEQUENCE
# ============================================================================
# Keep these commands in ONE terminal so the variables remain available.
# For VLM perception, leave the VLM server from section 2 running separately.
# Central components are CLI processes, not a separate persistent central server.

PHYSICAL_AI_ROOT="$HOME/Desktop/Projects"
PHYSICAL_AI_RUN="$(date +%Y%m%d-%H%M%S)"
PHYSICAL_AI_OUT="$PHYSICAL_AI_ROOT/centralized/outputs/manual-$PHYSICAL_AI_RUN"
mkdir -p "$PHYSICAL_AI_OUT"

# A. Centralized: natural-language request -> reasoning/interface/orchestrator.
# Edit natural_language in this request file to choose a different mission.
cd "$PHYSICAL_AI_ROOT/centralized"
.venv/bin/python reasoning-layer/run_mission.py \
  --input reasoning-layer/examples/replanning_one_room_request.json \
  --handoff-output "$PHYSICAL_AI_OUT/candidate.json" \
  --output "$PHYSICAL_AI_OUT/dispatch.json"

# Continue only if dispatch.json was produced successfully.
# B. Decentralized: execute the central dispatch with the visible Isaac Sim app.
# This manual CLI run is one-shot: it reports feedback but does not wait in the
# same simulator for a replacement plan. Use the dashboard section above for
# same-session recovery and continued execution.
cd "$PHYSICAL_AI_ROOT/decentralised"
"$PHYSICAL_AI_ROOT/isaacsim/_build/linux-x86_64/release/python.sh" run_prototype.py \
  --dispatch "$PHYSICAL_AI_OUT/dispatch.json" \
  --plan-revision 0 \
  --perceiver vlm --approach live \
  --out "$PHYSICAL_AI_OUT/simulation"

# Alternative baseline: replace --perceiver vlm --approach live above with
# --perceiver ground_truth (no VLM required). Add --headless to hide the window.
# A blocked mission can exit nonzero and still produce valid results.json.
# Continue only if simulation/results.json exists.

# C. Centralized: validate results and ingest the feedback/world snapshot.
cd "$PHYSICAL_AI_ROOT/centralized"
.venv/bin/python -m structured_mission_interface.feedback \
  --dispatch "$PHYSICAL_AI_OUT/dispatch.json" \
  --report "$PHYSICAL_AI_OUT/simulation/results.json" \
  --plan-revision 0 \
  --output "$PHYSICAL_AI_OUT/feedback.json"

# D. Centralized reasoning: request a replan ONLY if execution status is HALTED.
# This produces a proposal for review; it does not activate that plan or resume
# the already-finished simulator process.
.venv/bin/python reasoning-layer/replan_mission.py \
  --input reasoning-layer/examples/replanning_one_room_request.json \
  --dispatch "$PHYSICAL_AI_OUT/dispatch.json" \
  --report "$PHYSICAL_AI_OUT/simulation/results.json" \
  --plan-revision 0 \
  --output "$PHYSICAL_AI_OUT/replan.json"

# Add --dry-run to the replanning command to inspect the prompt without an API call.
# Replanning returns a proposal for review; it never activates a replacement plan.
# Output files must be new. Start again with a new PHYSICAL_AI_RUN for another run.

# ============================================================================
# 4. ROS 2 + NAV2 ROBOT SIDE (branch feat/ros2-nav2)
# ============================================================================
# Needs ROS 2 Jazzy with Nav2 and slam_toolbox:
#   sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox
# run_edge.sh starts the Isaac sim host, Nav2 (+ RViz, rosbag) and the edge agent,
# stops them when the mission ends, then scores the run into <out>/metrics.json.
# In the dashboard: Navigator "Nav2 · ROS 2", Map "World map · oracle" or "SLAM · autonomous".
cd "$PHYSICAL_AI_ROOT/decentralised"

# Oracle baseline: world-file map, approach poses, ground-truth perception.
./run_edge.sh --dispatch missions/dispatch_one_room.json --world sim/worlds/one_room.json \
  --perceiver ground_truth --nav nav2 --map world

# Autonomous: fresh SLAM map, no world coordinates, frontier exploration, live VLM,
# name-only queries ("a banana"), second-viewpoint confirmation, landmarks.
./run_edge.sh --dispatch missions/dispatch_kitchen.json --world sim/worlds/kitchen.json \
  --perceiver vlm --approach live --nav nav2 --map slam

# Straight-line baseline navigator over ROS 2: --nav simple (world map only).
# Options: --headless (also no RViz), --no-rviz, --no-bag, --odom-noise SIGMA, --out DIR.
# Scenes: one_room, kitchen, office, apartment (realistic YCB objects download once).

# Re-score a finished run (needs a sourced ROS 2 for the bag):
python3 score_run.py --run <out> --world sim/worlds/one_room.json

# Compare runs or run a batch (tables + plots; no Gemini, fixed dispatches):
cd "$PHYSICAL_AI_ROOT/centralized"
python3 analysis/compare_runs.py --batch --repeats 5 --nav nav2 simple \
  --scenario ../decentralised/missions/dispatch_one_room.json ../decentralised/sim/worlds/one_room.json \
  --out outputs/comparison/one_room
python3 analysis/compare_runs.py outputs/dashboard outputs/comparison --out outputs/comparison/all

# ============================================================================
# 5. Generic quadcopter + PuppyPi in the same scene (simulation baseline, no PX4)
# ============================================================================
cd "$PHYSICAL_AI_ROOT/decentralised"

# Visible flight test: takeoff, hover, waypoints, return, landing; PuppyPi walks too.
# A new output folder preserves the telemetry, results and hover screenshot.
"$PHYSICAL_AI_ROOT/isaacsim/_build/linux-x86_64/release/python.sh" run_drone_demo.py \
  --out "runs/quadcopter-$(date +%Y%m%d-%H%M%S)" --hold-open

# Alternative: ROS-controlled shared simulator. Close the demo above first.
source /opt/ros/jazzy/setup.bash
"$PHYSICAL_AI_ROOT/isaacsim/_build/linux-x86_64/release/python.sh" sim/sim_host.py \
  --world sim/worlds/puppy_drone.json --map-frame world

# In a second terminal, source ROS and send flight commands:
source /opt/ros/jazzy/setup.bash
ros2 service call /drone_1/takeoff std_srvs/srv/Trigger '{}'
# Wait for /drone_1/odom to show the drone hovering near z=1 before the waypoint.
ros2 topic pub --once /drone_1/cmd_pose geometry_msgs/msg/PoseStamped \
  '{header: {frame_id: world}, pose: {position: {x: 0.5, y: 0.9, z: 1.0}, orientation: {w: 1.0}}}'
# Land over a clear floor area after reaching the waypoint:
ros2 service call /drone_1/land std_srvs/srv/Trigger '{}'
ros2 topic echo /drone_1/flight_state
# Camera: /drone_1/camera/image_raw. PuppyPi retains /puppypi_1/cmd_vel and its sensors.
# Generic controller/airframe only. No central drone dispatch, PX4 or aerial obstacle planning yet.

# ============================================================================
# 6. Obstacle Lab: multi-room navigation, SLAM, VLM and pipeline validation
# ============================================================================
# Dashboard: select Obstacle Lab, Nav2, then World map (oracle) or SLAM (autonomous).
# Natural-language smoke mission: Find the banana in the kitchen.
# Route: Go to the banana in the kitchen, then go to the mug in the office and stop.
# Separate recovery mission: Find the teapot in the office. (Deliberately absent.)

cd "$PHYSICAL_AI_ROOT/decentralised"
# Known-map, oracle-perception navigation baseline:
./run_edge.sh --dispatch missions/dispatch_obstacle_lab_route.json \
  --world sim/worlds/obstacle_lab.json --nav nav2 --map world --perceiver ground_truth

# Fresh SLAM with oracle perception: isolate mapping/navigation; not a VLM result.
./run_edge.sh --dispatch missions/dispatch_obstacle_lab_smoke.json \
  --world sim/worlds/obstacle_lab.json --nav nav2 --map slam \
  --perceiver ground_truth --approach live

# Autonomous visual smoke / cross-room route (start the VLM server first):
./run_edge.sh --dispatch missions/dispatch_obstacle_lab_smoke.json \
  --world sim/worlds/obstacle_lab.json --nav nav2 --map slam --perceiver vlm --approach live
# Replace _smoke with _route for the longer test; _missing tests honest not-found feedback.
# Fixed dispatches skip Gemini; use the dashboard to test natural-language planning too.
# Runs retain results.json, events.jsonl, metrics.json and bag/. Review physical outcomes,
# pose error and map agreement/coverage, not just the reported SUCCEEDED status.
