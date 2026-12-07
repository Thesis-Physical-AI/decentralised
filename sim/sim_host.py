"""Isaac Sim "robot hardware" for the ROS 2 edge agent.

Runs the PuppyPi scene continuously and offers the topics a real PuppyPi would, in the robot's
namespace (default /puppypi_1), plus simulator-only extras for scoring:

    in   cmd_vel             geometry_msgs/Twist   -> trot gait (stops after 0.5 s without commands)
    out  /clock              rosgraph_msgs/Clock   sim time, every physics step
    out  odom                nav_msgs/Odometry     odom frame = the spawn pose (as real odometry), optional drift
    out  tf                  odom -> base_link     (+ map -> odom = spawn pose with --map-frame world)
    out  tf_static           base_link -> laser, base_link -> camera
    out  scan                sensor_msgs/LaserScan 360 deg 2D lidar from PhysX raycasts
    out  camera/image_raw    sensor_msgs/Image     front camera, rgb8
    out  safety              std_msgs/String       "" while safe, else the fall reason
    out  ground_truth/pose   PoseStamped (world)   simulator truth, for scoring only
    srv  sim/pause           std_srvs/SetBool      true = freeze physics (session checkpoints), false = run

Run with Isaac Sim's Python and a sourced ROS 2 Jazzy (see run_edge.sh):
    source /opt/ros/jazzy/setup.bash
    $ISAACSIM_PATH/python.sh sim/sim_host.py --world sim/worlds/one_room.json --map-frame world
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

parser = argparse.ArgumentParser()
parser.add_argument("--world", default=os.path.join(HERE, "worlds", "one_room.json"))
parser.add_argument("--usd", default=os.path.join(os.path.dirname(HERE), "puppy_isaac", "puppy_isaac.usda"))
parser.add_argument("--namespace", default=None, help="ROS namespace (default: the world's robot id)")
parser.add_argument("--map-frame", choices=["world", "none"], default="none",
                    help="world: publish map -> odom = the spawn pose (map = world frame, for a world-file map); "
                         "none: leave map -> odom to SLAM (unanchored map)")
parser.add_argument("--odom-noise", type=float, default=0.0,
                    help="odometry drift: std of the random-walk error per metre (and per radian) moved")
parser.add_argument("--camera-hz", type=float, default=5.0)
parser.add_argument("--scan-hz", type=float, default=10.0)
parser.add_argument("--odom-hz", type=float, default=50.0)
parser.add_argument("--render-hz", type=float, default=30.0,
                    help="viewport/app updates per sim second (camera frames render on their own)")
parser.add_argument("--rtf", type=float, default=1.0, help="cap on the real-time factor (0 = as fast as possible)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--headless", action="store_true")
parser.add_argument("--record", default=None,
                    help="write overview-camera JPEG frames into this folder (sim-time 15 fps, skips paused time); "
                         "sim/assemble_video.py turns them into a video. Frames survive a hard shutdown.")
parser.add_argument("--record-size", default="960x540", help="video resolution WIDTHxHEIGHT")
args = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": args.headless})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension("isaacsim.ros2.bridge")
simulation_app.update()

import rclpy  # noqa: E402
from geometry_msgs.msg import PoseStamped, TransformStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from omni.physx import get_physx_scene_query_interface  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import Image, LaserScan  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from sim.puppy_sim import CAMERA_OFFSET, PHYSICS_DT, ROBOT_PATH, PuppySim  # noqa: E402

LIDAR_OFFSET = (-0.02, 0.0, 0.05)  # on the robot's back, relative to base_link
LIDAR_RANGE = (0.12, 12.0)
LIDAR_RAYS = 360
CMD_TIMEOUT_S = 0.5


def stamp(t):
    from builtin_interfaces.msg import Time
    return Time(sec=int(t), nanosec=int((t % 1) * 1e9))


def quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def transform(parent, child, t, x, y, z, yaw):
    msg = TransformStamped()
    msg.header.stamp, msg.header.frame_id, msg.child_frame_id = stamp(t), parent, child
    msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = x, y, z
    r = msg.transform.rotation
    r.x, r.y, r.z, r.w = quat(yaw)
    return msg


class Recorder:
    """Overview video of the whole scene (both robots), written on the host's render ticks."""

    FPS = 15

    def __init__(self, folder, size, room):
        import cv2
        import numpy as np
        import omni.replicator.core as rep
        from isaacsim.core.utils.viewports import set_camera_view
        sx, sy = room.get("size", [4.0, 4.0])
        span = max(sx, sy)
        set_camera_view(eye=[span * 0.75, sy * 0.5 + span * 0.55, span * 0.75], target=[0.0, 0.0, 0.2])
        self.cv2, self.np = cv2, np
        self.width, self.height = (int(n) for n in size.lower().split("x"))
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach([rep.create.render_product("/OmniverseKit_Persp", (self.width, self.height))])
        # Isaac's shutdown can end this process before a video file is finalised, so every frame is its own JPEG.
        os.makedirs(folder, exist_ok=True)
        self.folder, self.frames, self.due = folder, 0, 0.0

    def tick(self, t):
        if t < self.due:
            return
        self.due = t + 1 / self.FPS
        frame = self.np.asarray(self.rgb.get_data())
        if frame.ndim == 3 and frame.shape[0] == self.height and frame.shape[1] == self.width:
            path = os.path.join(self.folder, f"{self.frames:06d}.jpg")
            self.cv2.imwrite(path, self.cv2.cvtColor(frame[:, :, :3], self.cv2.COLOR_RGB2BGR),
                             [self.cv2.IMWRITE_JPEG_QUALITY, 85])
            self.frames += 1

    def close(self):
        print(f"video frames: {self.folder} ({self.frames} frames, {self.frames / self.FPS:.0f} s)", flush=True)


class SimHost:
    def __init__(self, world):
        self.sim = PuppySim(simulation_app, world, args.usd)
        sx, sy, start_deg = world["robot"]["start"]
        self.start = (float(sx), float(sy), math.radians(start_deg))
        self.rng = random.Random(args.seed)
        namespace = args.namespace or world["robot"]["id"]
        rclpy.init()
        self.node = rclpy.create_node("sim_host", namespace=namespace)
        self.drone_ros = None
        self.recorder = None  # set by main() with --record
        self.executor = None
        if self.sim.drone is not None:
            from sim.drone_ros import DroneRos
            from rclpy.executors import SingleThreadedExecutor
            self.drone_ros = DroneRos(self.sim.drone, self.sim.now, stamp, world.get("room"))
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            self.executor.add_node(self.drone_ros.node)
        n = self.node
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.clock = n.create_publisher(Clock, "/clock", 10)
        self.odom_pub = n.create_publisher(Odometry, "odom", 10)
        self.tf_pub = n.create_publisher(TFMessage, "tf", 50)
        self.tf_static = n.create_publisher(TFMessage, "tf_static", latched)
        self.scan_pub = n.create_publisher(LaserScan, "scan", 5)
        self.image_pub = n.create_publisher(Image, "camera/image_raw", 2)
        self.safety_pub = n.create_publisher(String, "safety", 10)
        self.truth_pub = n.create_publisher(PoseStamped, "ground_truth/pose", 10)
        from geometry_msgs.msg import Twist
        n.create_subscription(Twist, "cmd_vel", self.on_cmd_vel, 10)
        n.create_service(SetBool, "sim/pause", self.on_pause)
        self.paused = False
        self.last_cmd_t = -math.inf
        self.query = get_physx_scene_query_interface()
        # odometry state: the drifting estimate, integrated from true motion between updates
        self.true_prev = self.rel_true()
        self.est = list(self.true_prev)
        self.publish_static()

    # -- callbacks -------------------------------------------------------------------------------------
    def on_cmd_vel(self, msg):
        self.sim.set_cmd_vel(msg.linear.x, msg.angular.z)
        self.last_cmd_t = self.sim.now()

    def on_pause(self, request, response):
        self.paused = bool(request.data)
        if self.paused:
            self.sim.set_cmd_vel(0.0, 0.0)
        response.success, response.message = True, "paused" if self.paused else "running"
        return response

    # -- frames ------------------------------------------------------------------------------------------
    def rel_true(self):
        """True pose relative to the spawn pose (what perfect odometry would report)."""
        pose = self.sim.odom()
        x0, y0, yaw0 = self.start
        dx, dy = pose.x - x0, pose.y - y0
        c, s = math.cos(-yaw0), math.sin(-yaw0)
        return (c * dx - s * dy, s * dx + c * dy, wrap(pose.yaw - yaw0))

    def update_odometry(self):
        x, y, yaw = self.rel_true()
        px, py, pyaw = self.true_prev
        dist, dyaw = math.hypot(x - px, y - py), wrap(yaw - pyaw)
        # replay the true body-frame motion on the estimate, with random-walk error proportional to it
        c, s = math.cos(-pyaw), math.sin(-pyaw)
        bx, by = c * (x - px) - s * (y - py), s * (x - px) + c * (y - py)
        sigma = args.odom_noise
        if sigma:
            bx += self.rng.gauss(0, sigma * dist)
            by += self.rng.gauss(0, sigma * dist)
            dyaw += self.rng.gauss(0, sigma * abs(dyaw))
        ex, ey, eyaw = self.est
        self.est = [ex + math.cos(eyaw) * bx - math.sin(eyaw) * by,
                    ey + math.sin(eyaw) * bx + math.cos(eyaw) * by, wrap(eyaw + dyaw)]
        self.true_prev = (x, y, yaw)

    def publish_static(self):
        t = self.sim.now()
        static = [transform("base_link", "laser", t, *LIDAR_OFFSET, 0.0),
                  transform("base_link", "camera", t, *CAMERA_OFFSET, 0.0)]
        if args.map_frame == "world":
            static.append(transform("map", "odom", t, self.start[0], self.start[1], 0.0, self.start[2]))
        self.tf_static.publish(TFMessage(transforms=static))

    def publish_odometry(self):
        t = self.sim.now()
        self.update_odometry()
        x, y, yaw = self.est
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp(t), "odom", "base_link"
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        o = odom.pose.pose.orientation
        o.x, o.y, o.z, o.w = quat(yaw)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = self.sim.vx, self.sim.wz
        self.odom_pub.publish(odom)
        self.tf_pub.publish(TFMessage(transforms=[transform("odom", "base_link", t, x, y, 0.0, yaw)]))
        truth = self.sim.odom()
        msg = PoseStamped()
        msg.header.stamp, msg.header.frame_id = stamp(t), "world"
        msg.pose.position.x, msg.pose.position.y = truth.x, truth.y
        o = msg.pose.orientation
        o.x, o.y, o.z, o.w = quat(truth.yaw)
        self.truth_pub.publish(msg)

    # -- sensors -----------------------------------------------------------------------------------------
    def publish_scan(self):
        t = self.sim.now()
        bx, by, bz, yaw = self.sim._base_state()[:4]
        ox = bx + math.cos(yaw) * LIDAR_OFFSET[0] - math.sin(yaw) * LIDAR_OFFSET[1]
        oy = by + math.sin(yaw) * LIDAR_OFFSET[0] + math.cos(yaw) * LIDAR_OFFSET[1]
        oz = bz + LIDAR_OFFSET[2]
        lo, hi = LIDAR_RANGE
        ranges = []
        for i in range(LIDAR_RAYS):
            a = yaw - math.pi + i * 2 * math.pi / LIDAR_RAYS
            d = (math.cos(a), math.sin(a), 0.0)
            ranges.append(self.cast((ox, oy, oz), d, lo, hi))
        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp(t), "laser"
        scan.angle_min, scan.angle_max = -math.pi, math.pi - 2 * math.pi / LIDAR_RAYS
        scan.angle_increment = 2 * math.pi / LIDAR_RAYS
        scan.scan_time = 1.0 / args.scan_hz
        scan.range_min, scan.range_max = lo, hi
        scan.ranges = ranges
        self.scan_pub.publish(scan)

    def cast(self, origin, d, lo, hi):
        """Distance to the nearest obstacle along d, skipping the robot's own body."""
        start = lo
        for _ in range(3):
            o = tuple(origin[k] + d[k] * start for k in range(3))
            hit = self.query.raycast_closest(o, d, hi - start)
            if not hit["hit"]:
                return math.inf
            if not str(hit.get("collision", "")).startswith(ROBOT_PATH):
                return start + hit["distance"]
            start += hit["distance"] + 0.01
        return math.inf

    def publish_image(self):
        frame = self.sim.capture()
        msg = Image()
        msg.header.stamp, msg.header.frame_id = stamp(self.sim.now()), "camera"
        msg.height, msg.width = frame.shape[:2]
        msg.encoding, msg.is_bigendian, msg.step = "rgb8", 0, frame.shape[1] * 3
        msg.data = frame.tobytes()
        self.image_pub.publish(msg)

    # -- loop --------------------------------------------------------------------------------------------
    def run(self):
        periods = {"odom": 1 / args.odom_hz, "scan": 1 / args.scan_hz, "camera": 1 / args.camera_hz,
                   "render": 1 / args.render_hz}
        due = dict.fromkeys(periods, self.sim.now())
        wall0, sim0 = time.monotonic(), self.sim.now()
        print(f"sim host ready: namespace /{self.node.get_namespace().strip('/')}, map frame {args.map_frame}",
              flush=True)
        while simulation_app.is_running() and rclpy.ok():
            if self.executor is not None:
                self.executor.spin_once(timeout_sec=0.0)
            else:
                rclpy.spin_once(self.node, timeout_sec=0.0)
            if self.paused:
                simulation_app.update()
                time.sleep(0.01)
                wall0, sim0 = time.monotonic(), self.sim.now()  # do not catch up after a pause
                continue
            if self.sim.now() - self.last_cmd_t > CMD_TIMEOUT_S:
                self.sim.set_cmd_vel(0.0, 0.0)
            self.sim.advance(PHYSICS_DT, render=False)
            t = self.sim.now()
            self.clock.publish(Clock(clock=stamp(t)))
            if t >= due["odom"]:
                self.publish_odometry()
                if self.drone_ros is not None:
                    self.drone_ros.publish()
                due["odom"] += periods["odom"]
            if t >= due["scan"]:
                self.publish_scan()
                self.safety_pub.publish(String(data=self.sim.safety()))
                due["scan"] += periods["scan"]
            if t >= due["camera"]:
                self.publish_image()
                if self.drone_ros is not None:
                    self.drone_ros.publish_image()
                due["camera"] += periods["camera"]
            if t >= due["render"]:
                simulation_app.update()
                due["render"] += periods["render"]
                if self.recorder is not None:
                    self.recorder.tick(t)
            if args.rtf > 0:  # never run faster than rtf x real time
                ahead = (t - sim0) / args.rtf - (time.monotonic() - wall0)
                if ahead > 0:
                    time.sleep(ahead)

    def close(self):
        if self.recorder is not None:
            self.recorder.close()
        if self.executor is not None:
            self.executor.shutdown()
        if self.drone_ros is not None:
            self.drone_ros.close()
        self.node.destroy_node()
        rclpy.try_shutdown()
        self.sim.close()


def main():
    with open(args.world, encoding="utf-8") as f:
        world = json.load(f)
    host = SimHost(world)
    host.recorder = Recorder(args.record, args.record_size, world.get("room", {})) if args.record else None
    signal.signal(signal.SIGTERM, lambda *_: rclpy.try_shutdown())
    try:
        host.run()
    finally:
        host.close()


try:
    main()
finally:
    simulation_app.close()
