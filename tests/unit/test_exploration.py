"""Autonomous mode: live steps explore frontiers of the robot's own map instead of giving up."""
import numpy as np

from puppy_agent import contracts as c
from puppy_agent.executor import ExecutorConfig, StepExecutor
from puppy_agent.explorer import Grid
from puppy_agent.live_feed import FrameAnalysis
from puppy_agent.navigation import SimpleNavigator
from puppy_agent.semantic_map import SemanticMap, without_positions

from .fakes import KinematicRobot
from .test_executor import WORLD, step
from .test_visual_approach import HFOV


def mapped_up_to(x_known, size=4.0, res=0.05):
    """A map around the origin, known (free, walled) for x < x_known and unknown beyond."""
    n = int(size / res)
    cells = np.full((n, n), -1, dtype=np.int16)
    origin = -size / 2
    known_cols = int((x_known - origin) / res)
    cells[:, :known_cols] = 0
    cells[0, :known_cols] = cells[-1, :known_cols] = 100
    cells[:, 0] = 100
    return Grid(cells, res, origin, origin)


class SeesBeyond:
    """The target is visible only once the robot has driven past x = beyond (behind an unmapped corner)."""

    def __init__(self, robot, beyond):
        self.robot, self.beyond = robot, beyond

    def analyze(self, image, questions, entity):
        visible = self.robot.odom().x > self.beyond
        return FrameAnalysis("vlm", 0.0, {}, visible=visible, visible_p=float(visible),
                             action="arrived" if visible else "search", near=visible,
                             where="center" if visible else "none")


def explorer(robot, perceiver, grid, events):
    cfg = ExecutorConfig(approach="live", max_queries=2000, camera_hfov_rad=HFOV, feed_mode="lockstep")
    return StepExecutor(robot, SimpleNavigator(robot), perceiver, SemanticMap.from_world(without_positions(WORLD)),
                        camera=robot.camera, safety_check=robot.safety, config=cfg, on_event=events.append,
                        occupancy=lambda: grid)


def test_search_explores_to_a_frontier_and_finds_the_target_beyond_it():
    robot, events = KinematicRobot(), []
    executor = explorer(robot, SeesBeyond(robot, 0.6), mapped_up_to(1.0), events)
    result = executor.execute(step("search", {"object": "apple", "area": "living_room"}), "puppypi_1")
    assert result.status == c.SUCCEEDED, result.reason
    assert "exploring" in result.reason
    assert any(e["event"] == "explore" for e in events)
    assert result.observations[0]["kind"] == "entity_located"


def test_search_fails_only_when_nothing_is_left_to_explore():
    robot, events = KinematicRobot(), []
    executor = explorer(robot, SeesBeyond(robot, 99.0), mapped_up_to(99.0), events)  # fully mapped, never seen
    result = executor.execute(step("search", {"object": "apple", "area": "living_room"}), "puppypi_1")
    assert result.status == c.BLOCKED and result.reason_code == "OBJECT_NOT_FOUND"
    assert "nothing left to explore" in result.reason and "m2 free space mapped" in result.reason
    assert result.observations[0]["kind"] == "entity_absent"


def test_movetowards_explores_then_approaches_live():
    robot, events = KinematicRobot(), []
    executor = explorer(robot, SeesBeyond(robot, 0.6), mapped_up_to(1.0), events)
    result = executor.execute(step("movetowards", {"target": "table"}), "puppypi_1")
    assert result.status == c.SUCCEEDED, result.reason
    assert any(e["event"] == "explore" for e in events)
