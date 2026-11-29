"""ROS 2 side of the edge agent: the robot behind topics, and Nav2 behind actions.

RosRobot implements the executor's Robot interface (navigation.py) over the topics the sim host (or a
real PuppyPi) offers, all relative to the robot's namespace (e.g. /puppypi_1):

    cmd_vel             geometry_msgs/Twist       out (used only by the --nav simple baseline)
    odom                nav_msgs/Odometry         in  (odometry frame, starts at the robot's spawn pose)
    tf / tf_static      map -> odom -> base_link  in  (namespaced TF, as Nav2 expects)
    camera/image_raw    sensor_msgs/Image (rgb8)  in
    safety              std_msgs/String           in  ("" while safe, else the problem)
    ground_truth/pose   geometry_msgs/PoseStamped in  (simulator only: world-frame truth for scoring)
    map                 nav_msgs/OccupancyGrid    in  (the robot's own map: slam_toolbox, or the oracle world map)
    landmarks           visualization_msgs/MarkerArray out (entities the robot confirmed, for RViz)
    /clock              sim time; every node runs with use_sim_time

Nav2Actions turns Nav2's NavigateToPose / Spin / BackUp action clients into the goal handles that
Nav2Navigator (nav2.py) expects. Needs a sourced ROS 2 Jazzy with Nav2 installed.
"""
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.parameter import Parameter
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .navigation import ABORTED, CANCELED, SUCCEEDED, Pose2D

CAMERA_OFFSET_X = 0.10  # front camera ahead of base_link (sim/puppy_sim.py CAMERA_OFFSET)
CLOCK_STALL_S = 30.0  # wall seconds without sim-time progress before advance() gives up


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def make_node(name, namespace):
    """A sim-time node whose TF topics are namespaced like Nav2's (/<ns>/tf)."""
    return rclpy.create_node(name, namespace=namespace,
                             cli_args=["--ros-args", "-r", "/tf:=tf", "-r", "/tf_static:=tf_static"],
                             parameter_overrides=[Parameter("use_sim_time", value=True)])


def image_to_array(msg):
    channels = {"rgb8": 3, "rgba8": 4, "bgr8": 3, "bgra8": 4}[msg.encoding]
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * channels]
    image = data.reshape(msg.height, msg.width, channels)[:, :, :3]
    return image[:, :, ::-1].copy() if msg.encoding.startswith("bgr") else image.copy()


class RosRobot:
    def __init__(self, node, map_frame="map", base_frame="base_link"):
        import tf2_ros
        self.node, self.map_frame, self.base_frame = node, map_frame, base_frame
        self._cmd = node.create_publisher(Twist, "cmd_vel", 10)
        self._odom = self._image = self._truth = None
        self._safety = ""
        node.create_subscription(Odometry, "odom", self._on_odom, 10)
        node.create_subscription(Image, "camera/image_raw", self._on_image, 2)
        node.create_subscription(String, "safety", self._on_safety, 10)
        node.create_subscription(PoseStamped, "ground_truth/pose", self._on_truth, 10)
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._map = None
        node.create_subscription(OccupancyGrid, "map", self._on_map, latched)
        from visualization_msgs.msg import MarkerArray
        self._landmarks = node.create_publisher(MarkerArray, "landmarks", latched)
        self._tf = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(self._tf, node)

    # -- subscriptions --------------------------------------------------------------------------------
    def _on_odom(self, msg):
        self._odom = msg

    def _on_image(self, msg):
        self._image = msg

    def _on_safety(self, msg):
        self._safety = msg.data

    def _on_truth(self, msg):
        self._truth = msg

    def _on_map(self, msg):
        self._map = msg

    # -- Robot interface ------------------------------------------------------------------------------
    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def set_cmd_vel(self, vx, wz):
        msg = Twist()
        msg.linear.x, msg.angular.z = float(vx), float(wz)
        self._cmd.publish(msg)

    def odom(self):
        """Pose in the map frame (map -> base_link); falls back to raw odometry before map exists."""
        try:
            t = self._tf.lookup_transform(self.map_frame, self.base_frame, Time())
            r = t.transform.rotation
            return Pose2D(t.transform.translation.x, t.transform.translation.y, yaw_of(r))
        except Exception:  # noqa: BLE001 - TF not available yet (tf2 raises several types)
            if self._odom is None:
                raise RuntimeError("no odometry received from the robot") from None
            p = self._odom.pose.pose
            return Pose2D(p.position.x, p.position.y, yaw_of(p.orientation))

    def advance(self, seconds):
        """Let sim time pass while processing ROS callbacks."""
        target = self.now() + seconds
        last, last_wall = self.now(), time.monotonic()
        while self.now() < target - 1e-9:
            rclpy.spin_once(self.node, timeout_sec=0.005)
            now = self.now()
            if now > last:
                last, last_wall = now, time.monotonic()
            elif time.monotonic() - last_wall > CLOCK_STALL_S:
                raise RuntimeError(f"simulator clock stopped at t={now:.2f} s")

    def spin_once(self):
        rclpy.spin_once(self.node, timeout_sec=0.0)

    # -- sensors and safety ---------------------------------------------------------------------------
    def wait_ready(self, timeout_s=120.0):
        """Block until the clock runs and odometry and a camera frame have arrived."""
        deadline = time.monotonic() + timeout_s
        while self.now() <= 0 or self._odom is None or self._image is None:
            if time.monotonic() > deadline:
                missing = [n for n, v in (("clock", self.now() > 0), ("odom", self._odom), ("camera", self._image)) if not v]
                raise RuntimeError(f"robot not ready after {timeout_s:.0f} s: no {', '.join(missing)}")
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def capture(self):
        """The newest camera frame (RGB uint8)."""
        if self._image is None:
            self.wait_ready()
        return image_to_array(self._image)

    def camera_pose(self):
        pose = self.odom()
        return Pose2D(pose.x + CAMERA_OFFSET_X * math.cos(pose.yaw),
                      pose.y + CAMERA_OFFSET_X * math.sin(pose.yaw), pose.yaw)

    def safety(self):
        return self._safety

    def publish_landmarks(self, marks):
        """RViz markers: a sphere and label at each landmark (or an arrow from where a sighting was made)."""
        from visualization_msgs.msg import Marker, MarkerArray
        array, stamp = MarkerArray(), self.node.get_clock().now().to_msg()
        for i, mark in enumerate(marks):
            x, y, yaw = mark.seen_from
            for j, kind in enumerate(("shape", "text")):
                m = Marker()
                m.header.frame_id, m.header.stamp = self.map_frame, stamp
                m.ns, m.id, m.action = "landmarks", 2 * i + j, Marker.ADD
                px, py = mark.position if mark.position else (x, y)
                m.pose.position.x, m.pose.position.y = float(px), float(py)
                if kind == "text":
                    m.type, m.text = Marker.TEXT_VIEW_FACING, f"{mark.name} ({mark.kind})"
                    m.pose.position.z, m.scale.z = 0.35, 0.12
                    m.color.r = m.color.g = m.color.b = m.color.a = 1.0
                elif mark.position:
                    m.type, m.pose.position.z = Marker.SPHERE, 0.1
                    m.scale.x = m.scale.y = m.scale.z = 0.15
                    m.color.r, m.color.g, m.color.b, m.color.a = 0.15, 0.8, 0.35, 0.9
                else:
                    m.type = Marker.ARROW  # sighting: where it was seen from, pointing where it was seen
                    m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                    m.scale.x, m.scale.y, m.scale.z = 0.5, 0.05, 0.05
                    m.color.r, m.color.g, m.color.b, m.color.a = 0.95, 0.65, 0.1, 0.9
                array.markers.append(m)
        self._landmarks.publish(array)

    def occupancy(self):
        """The newest occupancy grid of the robot's map (explorer.Grid), or None before the first one."""
        from .explorer import Grid
        return Grid.from_msg(self._map) if self._map is not None else None

    def true_camera_pose(self):
        """World-frame camera pose from the simulator (scoring and ground-truth perception only)."""
        if self._truth is None:
            raise RuntimeError("no ground_truth/pose received (only the simulator publishes it)")
        p = self._truth.pose
        yaw = yaw_of(p.orientation)
        return Pose2D(p.position.x + CAMERA_OFFSET_X * math.cos(yaw),
                      p.position.y + CAMERA_OFFSET_X * math.sin(yaw), yaw)


# -- Nav2 actions ---------------------------------------------------------------------------------------
_STATUS = {4: SUCCEEDED, 5: CANCELED, 6: ABORTED}  # action_msgs/GoalStatus codes


class _Goal:
    def __init__(self, client, msg, describe):
        self._feedback = {}
        self._describe = describe
        self._send = client.send_goal_async(msg, feedback_callback=self._on_feedback)
        self._handle = self._result = self._status = None
        self._cancel = False

    def _on_feedback(self, msg):
        self._feedback = self._describe(msg.feedback)

    def status(self):
        if self._status is None and self._handle is None and self._send.done():
            self._handle = self._send.result()
            if not self._handle.accepted:
                self._status = ABORTED
                return self._status
            if self._cancel:
                self._handle.cancel_goal_async()
            self._result = self._handle.get_result_async()
        if self._status is None and self._result is not None and self._result.done():
            self._status = _STATUS.get(self._result.result().status, ABORTED)
        return self._status

    def feedback(self):
        return dict(self._feedback)

    def cancel(self):
        self._cancel = True
        if self._handle is not None and self._status is None:
            self._handle.cancel_goal_async()


class Nav2Actions:
    def __init__(self, node, map_frame="map", back_up_speed=0.05, spin_allowance_s=20.0,
                 back_up_allowance_s=20.0, server_timeout_s=60.0):
        from nav2_msgs.action import BackUp, NavigateToPose, Spin
        from rclpy.action import ActionClient
        self.node, self.map_frame = node, map_frame
        self._types = {"navigate": NavigateToPose, "spin": Spin, "back_up": BackUp}
        self._clients = {"navigate": ActionClient(node, NavigateToPose, "navigate_to_pose"),
                         "spin": ActionClient(node, Spin, "spin"),
                         "back_up": ActionClient(node, BackUp, "backup")}
        self.back_up_speed = back_up_speed
        self.spin_allowance_s, self.back_up_allowance_s = spin_allowance_s, back_up_allowance_s
        self.server_timeout_s = server_timeout_s

    def wait_ready(self, lifecycle_manager="lifecycle_manager_navigation"):
        """Block until Nav2 is active: its action servers exist once configured but accept goals only when active."""
        from std_srvs.srv import Trigger
        deadline = time.monotonic() + self.server_timeout_s
        for name, client in self._clients.items():
            if not client.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
                raise RuntimeError(f"Nav2 action server '{client._action_name}' ({name}) not available")
        is_active = self.node.create_client(Trigger, f"{lifecycle_manager}/is_active")
        while time.monotonic() < deadline:
            if is_active.wait_for_service(timeout_sec=1.0):
                future = is_active.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(self.node, future, timeout_sec=5.0)
                if future.done() and future.result().success:
                    self.node.destroy_client(is_active)
                    return
            rclpy.spin_once(self.node, timeout_sec=0.5)
        raise RuntimeError(f"Nav2 did not become active within {self.server_timeout_s:.0f} s")

    @staticmethod
    def _duration(seconds):
        from builtin_interfaces.msg import Duration
        return Duration(sec=int(seconds), nanosec=int((seconds % 1) * 1e9))

    def navigate_to_pose(self, goal):
        msg = self._types["navigate"].Goal()
        msg.pose.header.frame_id = self.map_frame
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(goal.x), float(goal.y)
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(goal.yaw / 2), math.cos(goal.yaw / 2)
        return _Goal(self._clients["navigate"], msg,
                     lambda f: {"distance_remaining": round(f.distance_remaining, 3),
                                "recoveries": f.number_of_recoveries})

    def spin(self, angle):
        msg = self._types["spin"].Goal()
        msg.target_yaw = float(angle)
        msg.time_allowance = self._duration(self.spin_allowance_s)
        return _Goal(self._clients["spin"], msg, lambda f: {"angular_distance_traveled": round(f.angular_distance_traveled, 3)})

    def back_up(self, distance):
        msg = self._types["back_up"].Goal()
        msg.target.x = float(distance)
        msg.speed = float(self.back_up_speed)
        msg.time_allowance = self._duration(self.back_up_allowance_s)
        return _Goal(self._clients["back_up"], msg, lambda f: {"distance_traveled": round(f.distance_traveled, 3)})

    def spin_once(self, timeout_s=0.01):
        rclpy.spin_once(self.node, timeout_sec=timeout_s)
