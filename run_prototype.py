"""Run a PuppyPi mission (contract v0.1 steps) in Isaac Sim with the step executor.

    # 1. optional, for --perceiver vlm: start the SmolVLM server in the VLM venv
    .venv/bin/python vlm_server/smolvlm_server.py --model models/SmolVLM-Instruct
    # 2. run with Isaac Sim's Python
    $ISAACSIM_PATH/python.sh run_prototype.py --perceiver vlm --headless
    $ISAACSIM_PATH/python.sh run_prototype.py --perceiver ground_truth --headless   # no model needed
    # the VLM picks each navigation goal (left / center / right / near) instead of the map's approach pose
    $ISAACSIM_PATH/python.sh run_prototype.py --perceiver vlm --approach visual --headless
    # live: camera frames stream to the VLM (--feed-hz, >= 1); for each frame it analyses it answers a set of
    # questions (open ones in words, closed ones scored) and picks each command while the robot moves.
    # Watch it at http://127.0.0.1:8765/view
    $ISAACSIM_PATH/python.sh run_prototype.py --perceiver vlm --approach live --headless
    # central dispatch: global dependency tracking, local executor registered for PuppyPi
    $ISAACSIM_PATH/python.sh run_prototype.py --dispatch missions/dispatch_one_room.json --perceiver ground_truth --headless

Steps run in order; a step is dispatched only if all its depends_on steps SUCCEEDED (a stand-in for
the centralized Execution Manager). Writes runs/<timestamp>/results.json and, with --save-images,
the camera image of every perception query. Every navigation goal and model answer is printed as it
happens and appended to runs/<timestamp>/events.jsonl.
With --dispatch, the execution manager preserves the fleet graph and halts new
steps after any unsuccessful result. Missing peer executors leave steps pending.
Managed runs exit 2 for HALTED/PENDING, 0 for SUCCEEDED; legacy demo behavior is retained.
"""
import argparse
import json
import os
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--world", default=os.path.join(HERE, "sim", "worlds", "one_room.json"))
parser.add_argument("--mission", default=os.path.join(HERE, "missions", "demo_one_room.json"))
parser.add_argument("--dispatch", help="validated central dispatch JSON; overrides --mission")
parser.add_argument("--plan-revision", type=int, default=0)
parser.add_argument("--step-timeout-s", type=float, default=120.0)
parser.add_argument("--usd", default=os.path.join(HERE, "puppy_isaac", "puppy_isaac.usda"))
parser.add_argument("--perceiver", choices=["vlm", "ground_truth"], default="vlm")
parser.add_argument("--vlm-url", default="http://127.0.0.1:8765")
parser.add_argument("--vlm-threshold", type=float, default=None,
                    help="p_yes needed for 'yes' (overrides --vlm-thresholds; default 0.5 if neither applies)")
parser.add_argument("--vlm-thresholds", default=None,
                    help="optional JSON file of thresholds per model, to use instead of THRESHOLDS")
parser.add_argument("--out", default=None, help="output directory (default: runs/<timestamp>-<perceiver>)")
parser.add_argument("--save-images", action="store_true")
parser.add_argument("--approach", choices=["map", "visual", "live"], default="map",
                    help="movetowards: drive to the map's approach pose, let the VLM pick each goal from closed "
                         "questions (visual), or let it reason and choose each command while moving (live)")
parser.add_argument("--inference-mode", choices=["fixed","event"], default="fixed")
parser.add_argument("--feed-hz", type=float, default=None,
                    help="live: camera frames per second of robot time streamed to the VLM (at least 1)")
parser.add_argument("--feed-mode", choices=["async", "lockstep"], default="async",
                    help="live: async = the sim keeps running while the VLM thinks (live in wall-clock time too); "
                         "lockstep = the sim waits for each answer (exact robot-time timing)")
parser.add_argument("--open-tokens", type=int, default=32, help="live: max tokens of each open (worded) answer")
parser.add_argument("--near-source", choices=["vlm", "map"], default="vlm",
                    help="visual approach: stop when the VLM says the target is close, or by map distance")
parser.add_argument("--session-dir", help="Local revision mailbox; keep this simulator session alive")
parser.add_argument("--session-idle-timeout", type=float, default=3600)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--keep-open", action="store_true",
                    help="after the mission, keep the Isaac Sim window open until it is closed")
args = parser.parse_args()
if args.keep_open and args.headless:
    parser.error("--keep-open needs the window; drop --headless")
if args.session_dir and not args.dispatch:
    parser.error("--session-dir requires --dispatch")
if args.session_idle_timeout <= 0:
    parser.error("--session-idle-timeout must be positive")
if args.feed_hz is None:
    args.feed_hz = 5.0 if args.inference_mode == "event" else 2.0
if args.feed_hz < 1.0:
    parser.error("--feed-hz must be at least 1")

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

from puppy_agent.execution import ExecutionManager  # noqa: E402
from puppy_agent.executor import ExecutorConfig, StepExecutor  # noqa: E402
from puppy_agent.navigation import SimpleNavigator  # noqa: E402
from puppy_agent.perception import GroundTruthPerceiver  # noqa: E402
from puppy_agent.runner import EventLog, MissionRunner, run_session, vlm_perceiver  # noqa: E402
from puppy_agent.semantic_map import SemanticMap  # noqa: E402
from sim.puppy_sim import CAMERA_HFOV, PuppySim  # noqa: E402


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
    out = args.out or os.path.join(HERE, "runs", datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + args.perceiver
                                   + ("" if args.approach == "map" else "-" + args.approach))
    os.makedirs(out, exist_ok=True)

    sim = PuppySim(simulation_app, world, args.usd)
    if args.perceiver == "vlm":
        perceiver = vlm_perceiver(args.vlm_url, args.vlm_threshold, args.vlm_thresholds)
    else:
        perceiver = GroundTruthPerceiver(sim.locate, sim.camera_pose, hfov_rad=CAMERA_HFOV)

    image_count = [0]

    def save_image(step_id, entity, image, answer):
        if args.save_images:
            from PIL import Image
            label = getattr(answer, "label", None) or getattr(answer, "action", None) or ("yes" if answer.visible else "no")
            Image.fromarray(image).save(os.path.join(out, f"{image_count[0]:03d}_{step_id}_{entity}_{label}.png"))
            image_count[0] += 1

    events = EventLog(out, sim.now)
    events.revision = args.plan_revision
    config = ExecutorConfig(approach=args.approach, near_source=args.near_source, camera_hfov_rad=CAMERA_HFOV,
                            max_queries={"map": 12, "visual": 60, "live": 1000}[args.approach],
                            feed_hz=args.feed_hz, inference_mode=args.inference_mode, feed_mode=args.feed_mode, open_tokens=args.open_tokens)
    executor = StepExecutor(sim, SimpleNavigator(sim), perceiver, SemanticMap.from_world(world),
                            camera=sim.capture, safety_check=sim.safety, config=config,
                            on_query=save_image, on_event=events)
    runner = MissionRunner(sim, executor, robot_id, out,
                           meta={"perceiver": args.perceiver, "approach": args.approach,
                                 "world": os.path.basename(args.world), "inference_mode":args.inference_mode})

    if args.session_dir:
        import omni.timeline
        timeline = omni.timeline.get_timeline_interface()

        def checkpoint():
            pose = sim.odom()
            return {"pose": [pose.x, pose.y, pose.yaw], "sim_time": sim.now(), "safety": sim.safety()}

        def set_revision(revision):
            events.revision = revision

        summary = run_session(runner, manager, mission, args.session_dir, revision=args.plan_revision,
                              timeout_s=args.step_timeout_s, idle_timeout_s=args.session_idle_timeout,
                              checkpoint=checkpoint, pause=timeline.pause, resume=timeline.play,
                              keep_alive=simulation_app.update, alive=simulation_app.is_running,
                              on_revision=set_revision)
    else:
        summary = runner.run_once(manager, mission)
    events.close()
    execution_report = summary.get("execution") if summary else None

    if args.keep_open:
        print("mission finished; Isaac Sim stays open until you close its window", flush=True)
        while simulation_app.is_running():
            simulation_app.update()
    sim.close()
    return 2 if summary is None or (execution_report and execution_report["status"] != "SUCCEEDED") else 0


exit_code = 1
try:
    exit_code = main()
finally:
    simulation_app.close(exit_code=exit_code)
raise SystemExit(exit_code)
