from types import SimpleNamespace as NS

import pytest

from puppy_agent.flight import Airframe, FlightController
from sim.drone_ros import DroneRos


class Drone:
    airframe = Airframe()

    def __init__(self):
        self.control = FlightController()

    def goto(self, position, yaw):
        self.control.set_target(position, yaw)


def bridge():
    b = DroneRos.__new__(DroneRos)  # exercise input validation without requiring a ROS runtime
    b.drone, b.room, b.messages = Drone(), {"size": [4, 4]}, []
    b.node = NS(get_logger=lambda: NS(warning=b.messages.append))
    return b


def pose(frame="world", x=0.5, y=0.8, z=1, qw=1):
    return NS(header=NS(frame_id=frame), pose=NS(position=NS(x=x, y=y, z=z),
                                               orientation=NS(w=qw, x=0, y=0, z=0)))


def test_world_frame_drone_setpoint_is_accepted():
    b = bridge()
    b.command_pose(pose())
    assert b.drone.control.target == pytest.approx([0.5, 0.8, 1])
    assert b.messages == []


@pytest.mark.parametrize("msg", [pose(frame="odom"), pose(x=1.9), pose(y=-1.9),
                                  pose(qw=0), pose(z=3), pose(x=float("nan"))])
def test_invalid_drone_setpoint_is_rejected_without_changing_target(msg):
    b = bridge()
    b.command_pose(msg)
    assert b.drone.control.target is None and b.messages
