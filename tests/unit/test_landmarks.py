import math

import pytest

from puppy_agent import contracts as c
from puppy_agent.landmarks import ARRIVAL_AHEAD_M, Landmarks
from puppy_agent.navigation import Pose2D

from .fakes import KinematicRobot
from .test_executor import step
from .test_exploration import SeesBeyond, explorer, mapped_up_to


def test_arrival_estimates_a_position_ahead_and_sightings_do_not():
    marks = Landmarks()
    arrival = marks.record("mug", Pose2D(1.0, 2.0, math.pi / 2), "arrival", "S1", 0, 3.0)
    assert arrival.position == pytest.approx((1.0, 2.0 + ARRIVAL_AHEAD_M))
    sighting = marks.record("banana", Pose2D(0.0, 0.0, 0.0), "sighting", "S2", 0, 4.0)
    assert sighting.position is None and marks.revisit_pose("banana") == Pose2D(0.0, 0.0, 0.0)


def test_a_distant_sighting_never_replaces_a_confirmed_arrival():
    marks = Landmarks()
    marks.record("mug", Pose2D(1.0, 0.0, 0.0), "arrival", "S1", 0, 1.0)
    marks.record("mug", Pose2D(-3.0, 0.0, 0.0), "sighting", "S2", 1, 2.0)
    assert marks.get("mug").kind == "arrival" and marks.revisit_pose("mug").x == 1.0


def test_observation_carries_the_map_frame_pose_for_review():
    marks = Landmarks()
    mark = marks.record("mug", Pose2D(1.0, 0.0, 0.0), "arrival", "S1", 0, 1.0)
    value = marks.observation_value(mark)
    assert value == {"frame": "map", "seen_from": [1.0, 0.0, 0.0], "landmark": "arrival", "pose": [1.5, 0.0]}
    assert "in" not in value  # the centre treats it as review-needed evidence, not a containment fact


def test_later_steps_drive_back_to_a_landmark_instead_of_searching():
    robot, events = KinematicRobot(), []
    executor = explorer(robot, SeesBeyond(robot, 0.6), mapped_up_to(3.0), events)
    robot.pose = Pose2D(0.9, 0.0, 0.0)  # the table is in view from here
    first = executor.execute(step("movetowards", {"target": "table"}), "puppypi_1")
    assert first.status == c.SUCCEEDED, first.reason
    assert first.observations[0]["kind"] == "entity_located" and first.observations[0]["value"]["landmark"] == "arrival"
    robot.pose = Pose2D(-0.5, 0.0, math.pi)  # elsewhere, facing away: the target is out of view
    events.clear()
    second = executor.execute(step("movetowards", {"target": "table"}, step_id="S2"), "puppypi_1")
    assert second.status == c.SUCCEEDED, second.reason
    kinds = [e["event"] for e in events]
    assert kinds.index("revisit") < kinds.index("navigate")
    assert "explore" not in kinds  # it knew where to go
    assert robot.odom().x > 0.6
