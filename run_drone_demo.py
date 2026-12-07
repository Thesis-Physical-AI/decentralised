"""Visible shared-scene quadcopter smoke test. Run using Isaac Sim's python.sh.

Generic simulation airframe/controller only: no PX4 firmware or FMUK66 hardware emulation.
Uses an intentionally clear flight route; this is not an obstacle-avoiding aerial planner.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--out", type=Path, default=ROOT / "runs/drone-demo")
parser.add_argument("--hold-open", action="store_true", help="Keep the visible scene open after landing")
parser.add_argument("--record", action="store_true",
                    help="Write the overview camera to <out>/demo.avi (30 fps of sim time, real-time playback)")
parser.add_argument("--record-size", default="1280x720", help="Video resolution WIDTHxHEIGHT")
args = parser.parse_args()
if args.out.exists():
    parser.error("Choose a new output directory to preserve previous test evidence")
args.out.mkdir(parents=True)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": args.headless})
from sim.puppy_sim import PHYSICS_DT, PuppySim  # noqa: E402
import numpy as np  # noqa: E402


def main():
    world = json.loads((ROOT / "sim/worlds/puppy_drone.json").read_text())
    (args.out / "world.json").write_text(json.dumps(world, indent=2))
    sim = PuppySim(app, world, str(ROOT / "puppy_isaac/puppy_isaac.usda"))
    drone = sim.drone
    try:
        from isaacsim.core.utils.viewports import set_camera_view
        set_camera_view(eye=[4.0, 4.0, 3.5], target=[0.0, 0.0, 0.5])
    except ImportError:
        pass
    video = None
    if args.record:
        import cv2
        import omni.replicator.core as rep
        width, height = (int(n) for n in args.record_size.lower().split("x"))
        overview = rep.AnnotatorRegistry.get_annotator("rgb")
        overview.attach([rep.create.render_product("/OmniverseKit_Persp", (width, height))])
        # Isaac's OpenCV is built without FFmpeg: Motion-JPEG AVI is the format it can write.
        video = cv2.VideoWriter(str(args.out / "demo.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
        if not video.isOpened():
            raise RuntimeError("could not open the video writer")

    def record_frame():
        frame = np.asarray(overview.get_data())
        if frame.ndim == 3 and frame.shape[0] == height and frame.shape[1] == width:
            video.write(cv2.cvtColor(frame[:, :, :3], cv2.COLOR_RGB2BGR))
    start = sim.now()
    render_due = log_due = start
    phases = []
    wall0 = time.monotonic()
    log = (args.out / "flight.jsonl").open("w")

    def tick():
        nonlocal render_due, log_due
        if not app.is_running():
            raise RuntimeError("simulator window closed during flight test")
        sim.set_cmd_vel(0.04 if sim.now()-start < 8 else 0.0, 0.0)
        sim.advance(PHYSICS_DT, render=False)
        if sim.now() >= render_due:
            app.update()
            render_due = sim.now() + 1/30
            if video is not None:
                record_frame()
        if sim.now() >= log_due:
            p, q, v, w = drone.state()
            pose = sim.odom()
            log.write(json.dumps({"t": round(sim.now(), 3), "position": p.tolist(),
                                  "velocity": v.tolist(), "quaternion": q.tolist(),
                                  "armed": drone.control.armed,
                                  "puppy_pose": [pose.x, pose.y, pose.yaw]}) + "\n")
            log.flush()
            log_due = sim.now() + 0.1
        reason = drone.safety() or sim.safety()
        if reason:
            raise RuntimeError(reason)
        if not args.headless:
            ahead = sim.now()-start - (time.monotonic()-wall0)
            if ahead > 0:
                time.sleep(min(ahead, 0.02))

    def phase(name, goal, command, landed=False):
        print(f"DRONE {name}: {goal}", flush=True)
        command()
        deadline, stable = sim.now()+35, 0.0
        while sim.now() < deadline:
            tick()
            p, _, v, _ = drone.state()
            arrived = np.linalg.norm(p-goal) < 0.08 and np.linalg.norm(v) < 0.12
            if landed:
                arrived = arrived and not drone.control.armed
            stable = stable+PHYSICS_DT if arrived else 0.0
            if stable >= 0.7:
                phases.append({"name": name, "status": "SUCCEEDED", "t": sim.now(),
                               "position": p.tolist(), "error_m": float(np.linalg.norm(p-goal))})
                return
        raise RuntimeError(f"{name} timed out; measured position {drone.state()[0].tolist()}")

    status, reason = "SUCCEEDED", ""
    try:
        phase("takeoff", [-0.8, 0.9, 1.0], lambda: drone.takeoff(1.0))
        until = sim.now()+2
        hover_errors = []
        while sim.now() < until:
            tick()
            hover_errors.append(float(np.linalg.norm(drone.state()[0]-[-0.8, 0.9, 1.0])))
        phases.append({"name": "hover", "status": "SUCCEEDED", "max_error_m": max(hover_errors)})
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        viewport = get_active_viewport()
        if viewport is not None:
            capture_viewport_to_file(viewport, str(args.out / "hover.png"))
        phase("waypoint_1", [0.5, 0.9, 1.0], lambda: drone.goto([0.5, 0.9, 1.0]))
        phase("waypoint_2", [0.5, -0.6, 1.0], lambda: drone.goto([0.5, -0.6, 1.0]))
        phase("return", [-0.8, 0.9, 1.0], lambda: drone.goto([-0.8, 0.9, 1.0]))
        p = drone.state()[0]
        phase("land", [p[0], p[1], drone.airframe.ground_z_m], drone.land, landed=True)
    except Exception as error:
        status, reason = "FAILED", str(error)
    finally:
        sim.set_cmd_vel(0.0, 0.0)
        log.close()
        if video is not None:
            video.release()
            print(f"video: {args.out / 'demo.avi'}", flush=True)
        pose = sim.odom()
        summary = {"status": status, "reason": reason, "controller": "generic_simulation",
                   "hardware_fidelity": "unidentified quadrotor; provisional parameters, no PX4",
                   "phases": phases, "sim_seconds": sim.now()-start,
                   "puppy_end_pose": [pose.x, pose.y, pose.yaw],
                   "puppy_displacement_m": math.hypot(pose.x, pose.y),
                   "drone_armed": drone.control.armed}
        (args.out / "results.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)
    if status == "SUCCEEDED" and args.hold_open and not args.headless:
        while app.is_running():
            sim.advance(PHYSICS_DT, render=False)
            app.update()
            time.sleep(0.01)
    sim.close()
    return 0 if status == "SUCCEEDED" else 2


code = 1
try:
    code = main()
except BaseException:
    # app.close() ends the process before Python would print the traceback.
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
finally:
    app.close(exit_code=code)  # fast shutdown exits here, so the code must be passed in
sys.exit(code)
