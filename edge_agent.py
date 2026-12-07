"""ROS 2 edge agent: runs central dispatch steps on a robot reached over ROS 2 (sim host or real PuppyPi).

Same mission, session and reporting behaviour as run_prototype.py, but the robot is behind topics and,
with --nav nav2, every movement goes through Nav2 (NavigateToPose / Spin / BackUp). Start it with the
sim host and Nav2 through run_edge.sh, or by hand with a sourced ROS 2 Jazzy:

    source /opt/ros/jazzy/setup.bash
    python3 edge_agent.py --dispatch missions/dispatch_one_room.json --world sim/worlds/one_room.json \\
        --perceiver ground_truth --nav nav2 --map world
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

parser = argparse.ArgumentParser()
parser.add_argument("--world", default=os.path.join(HERE, "sim", "worlds", "one_room.json"))
parser.add_argument("--mission", default=os.path.join(HERE, "missions", "demo_one_room.json"))
parser.add_argument("--dispatch", help="validated central dispatch JSON; overrides --mission")
parser.add_argument("--plan-revision", type=int, default=0)
parser.add_argument("--step-timeout-s", type=float, default=None,
                    help="time budget per step (default 120 s; 300 s with --map slam, where steps explore)")
parser.add_argument("--namespace", default=None, help="robot namespace (default: the world's robot id)")
parser.add_argument("--nav", choices=["nav2", "simple"], default="nav2",
                    help="nav2: Nav2 actions; simple: the straight-line baseline navigator over cmd_vel")
parser.add_argument("--map", choices=["world", "slam"], default="world",
                    help="world: Nav2 plans on the world-file map (map = world frame); slam: fresh SLAM map")
parser.add_argument("--perceiver", choices=["vlm", "ground_truth"], default="vlm")
parser.add_argument("--query", choices=["name", "description"], default=None,
                    help="what the VLM is asked about: the entity's name ('a banana', default with --map slam) or "
                         "the scene's description ('a yellow box', default with --map world: the oracle baseline)")
parser.add_argument("--vlm-url", default="http://127.0.0.1:8765")
parser.add_argument("--vlm-threshold", type=float, default=None)
parser.add_argument("--vlm-thresholds", default=None)
parser.add_argument("--out", default=None, help="output directory (default: runs/<timestamp>-edge-<nav>)")
parser.add_argument("--save-images", action="store_true")
parser.add_argument("--approach", choices=["map", "visual", "live"], default="map")
parser.add_argument("--inference-mode", choices=["fixed","event"], default="fixed")
parser.add_argument("--feed-hz", type=float, default=None)
parser.add_argument("--feed-mode", choices=["async", "lockstep"], default="async")
parser.add_argument("--open-tokens", type=int, default=32)
parser.add_argument("--near-source", choices=["vlm", "map"], default="vlm")
parser.add_argument("--session-dir", help="Local revision mailbox; keep this session alive between revisions")
parser.add_argument("--session-idle-timeout", type=float, default=3600)
parser.add_argument("--second-view-m", type=float, default=None,
                    help="sideways move for second-viewpoint confirmation of VLM sightings "
                         "(default 0.35 with --nav nav2 and the VLM, else off)")
parser.add_argument("--ready-timeout", type=float, default=180.0, help="seconds to wait for the robot and Nav2")
args = parser.parse_args()
if args.step_timeout_s is None:
    args.step_timeout_s = 300.0 if args.map == "slam" else 120.0
if args.session_dir and not args.dispatch:
    parser.error("--session-dir requires --dispatch")
if args.feed_hz is None:
    args.feed_hz = 5.0 if args.inference_mode == "event" else 2.0
if args.feed_hz < 1.0:
    parser.error("--feed-hz must be at least 1")
if args.map == "slam":
    # Autonomous mode: the agent knows entity names and kinds only (no coordinates), so world-file
    # approach poses and map distances cannot be used. Ground-truth perception stays possible as a
    # labelled oracle ablation (meta.oracle_perception) for testing navigation separately from the VLM.
    if args.approach == "map":
        parser.error("--map slam has no world-file approach poses: use --approach live (or visual)")
    if args.near_source == "map":
        parser.error("--map slam has no world-file positions: use --near-source vlm")

import rclpy  # noqa: E402

from puppy_agent.execution import ExecutionManager  # noqa: E402
from puppy_agent.executor import ExecutorConfig, StepExecutor  # noqa: E402
from puppy_agent.navigation import SimpleNavigator  # noqa: E402
from puppy_agent.perception import GroundTruthPerceiver  # noqa: E402
from puppy_agent.ros_io import Nav2Actions, RosRobot, make_node  # noqa: E402
from puppy_agent.runner import EventLog, MissionRunner, run_session, vlm_perceiver  # noqa: E402
from puppy_agent.semantic_map import SemanticMap, names_only, without_positions  # noqa: E402

CAMERA_HFOV = 2 * math.atan(20.955 / (2 * 12.0))  # sim/puppy_sim.py CAMERA_HFOV (12 mm lens, 20.955 mm aperture)


def locate_in(world):
    """Ground-truth (x, y) of an entity present in the sim, in the world frame (scoring/ground truth only)."""
    def locate(name):
        spec = world["entities"].get(name)
        if not spec or "position" not in spec or not spec.get("present_in_sim", True):
            return None
        return tuple(spec["position"][:2])
    return locate


class SimControl:
    """Pause/resume the simulator's physics through its sim/pause service (session checkpoints)."""

    def __init__(self, node):
        from std_srvs.srv import SetBool
        self.node, self.SetBool = node, SetBool
        self.client = node.create_client(SetBool, "sim/pause")

    def _call(self, paused):
        if not self.client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError("sim/pause service not available")
        future = self.client.call_async(self.SetBool.Request(data=paused))
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10.0)
        if not future.done() or not future.result().success:
            raise RuntimeError(f"sim/pause({paused}) failed")

    def pause(self):
        self._call(True)

    def resume(self):
        self._call(False)


def main():
    with open(args.world, encoding="utf-8") as f:
        world = json.load(f)
    with open(args.dispatch or args.mission, encoding="utf-8") as f:
        mission = json.load(f)
    manager = (ExecutionManager(mission, plan_revision=args.plan_revision, timeout_s=args.step_timeout_s)
               if args.dispatch else None)
    if manager:
        mission = manager.mission
    robot_id = world["robot"]["id"]
    out = args.out or os.path.join(HERE, "runs", datetime.now().strftime("%Y%m%d-%H%M%S") + f"-edge-{args.nav}")
    os.makedirs(out, exist_ok=True)

    rclpy.init()
    node = make_node("edge_agent", args.namespace or robot_id)
    robot = RosRobot(node)
    print(f"waiting for the robot on /{node.get_namespace().strip('/')} ...", flush=True)
    robot.wait_ready(args.ready_timeout)
    if args.nav == "nav2":
        actions = Nav2Actions(node, server_timeout_s=args.ready_timeout)
        actions.wait_ready()
        from puppy_agent.nav2 import Nav2Navigator
        navigator = Nav2Navigator(actions, robot)
    else:
        navigator = SimpleNavigator(robot)
    print(f"robot ready at t={robot.now():.2f} s, navigator {args.nav}, map {args.map}", flush=True)

    if args.perceiver == "vlm":
        perceiver = vlm_perceiver(args.vlm_url, args.vlm_threshold, args.vlm_thresholds)
    else:
        perceiver = GroundTruthPerceiver(locate_in(world), robot.true_camera_pose, hfov_rad=CAMERA_HFOV)

    image_count = [0]

    def save_image(step_id, entity, image, answer):
        if args.save_images:
            from PIL import Image
            label = getattr(answer, "label", None) or getattr(answer, "action", None) or ("yes" if answer.visible else "no")
            Image.fromarray(image).save(os.path.join(out, f"{image_count[0]:03d}_{step_id}_{entity}_{label}.png"))
            image_count[0] += 1

    events = EventLog(out, robot.now)
    events.revision = args.plan_revision
    config = ExecutorConfig(approach=args.approach, near_source=args.near_source, camera_hfov_rad=CAMERA_HFOV,
                            max_queries={"map": 12, "visual": 60, "live": 1000}[args.approach],
                            feed_hz=args.feed_hz, inference_mode=args.inference_mode, feed_mode=args.feed_mode, open_tokens=args.open_tokens,
                            second_view_m=(args.second_view_m if args.second_view_m is not None
                                           else 0.35 if args.nav == "nav2" and args.perceiver == "vlm" else 0.0))
    def on_event(event):
        events(event)
        if event["event"] == "landmark":
            robot.publish_landmarks(executor.landmarks.all())

    known = without_positions(world) if args.map == "slam" else world  # what the agent may know of the world
    query = args.query or ("name" if args.map == "slam" else "description")
    if query == "name":
        known = names_only(known)
    executor = StepExecutor(robot, navigator, perceiver, SemanticMap.from_world(known),
                            camera=robot.capture, safety_check=robot.safety, config=config,
                            on_query=save_image, on_event=on_event,
                            occupancy=robot.occupancy if args.map == "slam" else None)
    peers, drone_link = {}, None
    meta = {"perceiver": args.perceiver, "approach": args.approach, "nav": args.nav,
            "map": args.map, "inference_mode": args.inference_mode, "world": os.path.basename(args.world),
            "oracle_perception": args.perceiver == "ground_truth", "query": query,
            "oracle_map": args.map == "world"}
    if world.get("drone") and manager:
        # The simulated quadcopter executes its own dispatch steps, in parallel with PuppyPi. It flies on the
        # world-file map and judges visibility from simulator truth in every mode (an oracle, labelled so).
        from puppy_agent.drone_executor import DroneExecutor, DroneLink
        drone_id = world["drone"].get("id", "drone_1")
        drone_link = DroneLink(drone_id)
        print(f"waiting for {drone_id} ...", flush=True)
        drone_link.wait_ready(args.ready_timeout)
        def drone_event(event):  # stamped with the drone's clock: PuppyPi's node may not be spinning
            events({**event, "sim_t": round(drone_link.now(), 2)})

        drone_vlm = None
        if args.perceiver == "vlm":  # the drone's control comes from the VLM, with PuppyPi's phrasing
            drone_vlm = vlm_perceiver(args.vlm_url, args.vlm_threshold, args.vlm_thresholds)

        def describe(name):
            entity = executor.map.get(name)
            return entity.description if entity is not None and entity.description else name.replace("_", " ")

        drone = DroneExecutor(drone_link, world, on_event=drone_event, out=out, perceiver=drone_vlm, describe=describe)
        peers[drone_id] = (drone, drone, drone_event)
        meta["peers"] = {drone_id: {
            "control": "vlm" if drone_vlm else "map viewpoint + simulator-truth check",
            "map": "area waypoints only (rooms, furniture)" if drone_vlm else "world",
            "perception": "vlm" if drone_vlm else "ground_truth", "flight": "generic, no PX4"}}
        print(f"{drone_id} ready: parallel execution with {robot_id}", flush=True)
    runner = MissionRunner(robot, executor, robot_id, out, meta=meta, peers=peers)
    try:
        if args.session_dir:
            sim = SimControl(node)

            def checkpoint():
                pose = robot.odom()
                return {"pose": [pose.x, pose.y, pose.yaw], "sim_time": robot.now(), "safety": robot.safety()}

            def set_revision(revision):
                events.revision = revision

            summary = run_session(runner, manager, mission, args.session_dir, revision=args.plan_revision,
                                  timeout_s=args.step_timeout_s, idle_timeout_s=args.session_idle_timeout,
                                  checkpoint=checkpoint, pause=sim.pause, resume=sim.resume,
                                  keep_alive=robot.spin_once, alive=rclpy.ok, on_revision=set_revision)
        else:
            summary = runner.run_once(manager, mission)
    finally:
        events.close()
        robot.set_cmd_vel(0.0, 0.0)
        if drone_link is not None:
            drone_link.close()
        node.destroy_node()
        rclpy.try_shutdown()
    execution_report = summary.get("execution") if summary else None
    return 2 if summary is None or (execution_report and execution_report["status"] != "SUCCEEDED") else 0


if __name__ == "__main__":
    raise SystemExit(main())
