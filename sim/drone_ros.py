"""ROS 2 controls/sensors for the optional quadcopter in the shared simulator.

Uses the host's /clock and physics loop. Flight setpoints are world-frame poses;
Nav2 remains the ground robot's navigator. This bridge is not a PX4 interface.
"""
import math

class DroneRos:
    def __init__(self, drone, now, stamp, room):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        from std_srvs.srv import Trigger

        self.drone, self.now, self.stamp = drone, now, stamp
        self.room = room
        self.node = rclpy.create_node("sim_drone", namespace="drone_1")
        self.Odometry, self.Image, self.String = Odometry, Image, String
        self.odom = self.node.create_publisher(Odometry, "odom", 10)
        self.image = self.node.create_publisher(Image, "camera/image_raw", 2)
        self.safety = self.node.create_publisher(String, "safety", 10)
        self.status = self.node.create_publisher(String, "flight_state", 10)
        self.node.create_subscription(PoseStamped, "cmd_pose", self.command_pose, 10)
        self.node.create_service(Trigger, "takeoff", self.takeoff)
        self.node.create_service(Trigger, "land", self.land)

    def command_pose(self, msg):
        if msg.header.frame_id != "world":
            self.node.get_logger().warning("Rejected drone setpoint: frame_id must be world")
            return
        p, q = msg.pose.position, msg.pose.orientation
        try:
            from puppy_agent.flight import rotation
            r = rotation([q.w, q.x, q.y, q.z])
            if self.room:
                margin = self.drone.airframe.arm_m + self.drone.airframe.rotor_radius_m
                sx, sy = self.room["size"]
                if abs(p.x) > sx/2-margin or abs(p.y) > sy/2-margin:
                    raise ValueError("setpoint would put rotors outside the arena")
            self.drone.goto([p.x, p.y, p.z], math.atan2(r[1, 0], r[0, 0]))
        except ValueError as error:
            self.node.get_logger().warning(f"Rejected drone setpoint: {error}")

    def takeoff(self, request, response):
        try:
            self.drone.takeoff(min(1.0, self.drone.airframe.max_altitude_m))
            response.success, response.message = True, "Takeoff started; monitor flight_state and odom"
        except ValueError as error:
            response.success, response.message = False, str(error)
        return response

    def land(self, request, response):
        try:
            self.drone.land()
            response.success, response.message = True, "Landing started; monitor flight_state and odom"
        except ValueError as error:
            response.success, response.message = False, str(error)
        return response

    def publish(self):
        p, q, v, w = self.drone.state()
        msg = self.Odometry()
        msg.header.stamp, msg.header.frame_id = self.stamp(self.now()), "world"
        msg.child_frame_id = "drone_1/base_link"
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = p.tolist()
        quat = msg.pose.pose.orientation
        quat.w, quat.x, quat.y, quat.z = q.tolist()
        from puppy_agent.flight import rotation
        local_v, local_w = rotation(q).T @ v, rotation(q).T @ w
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = local_v.tolist()
        msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = local_w.tolist()
        self.odom.publish(msg)
        self.safety.publish(self.String(data=self.drone.safety()))
        state = "LANDED" if not self.drone.control.armed else "LANDING" if self.drone.landing else "FLYING"
        self.status.publish(self.String(data=state))

    def publish_image(self):
        frame = self.drone.capture()
        if frame.ndim != 3 or frame.shape[2] != 3:
            return
        msg = self.Image()
        msg.header.stamp, msg.header.frame_id = self.stamp(self.now()), "drone_1/camera"
        msg.height, msg.width, msg.encoding = frame.shape[0], frame.shape[1], "rgb8"
        msg.is_bigendian, msg.step, msg.data = 0, frame.shape[1]*3, frame.tobytes()
        self.image.publish(msg)

    def close(self):
        self.node.destroy_node()
