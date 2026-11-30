"""Decision 27: a VLM sighting counts only when a second viewpoint agrees."""
from puppy_agent import contracts as c
from puppy_agent.live_feed import FrameAnalysis

from .fakes import KinematicRobot
from .test_executor import step
from .test_exploration import explorer, mapped_up_to


class SeenWhere:
    """Visible while the robot is within `band` of where it first saw the target (one spot only when small)."""

    def __init__(self, robot, band):
        self.robot, self.band, self.first = robot, band, None

    def analyze(self, image, questions, entity):
        pose = self.robot.odom()
        visible = self.first is None or abs(pose.x - self.first[0]) + abs(pose.y - self.first[1]) <= self.band
        if visible and self.first is None:
            self.first = (pose.x, pose.y)
        return FrameAnalysis("vlm", 0.0, {}, visible=visible, visible_p=0.9 if visible else 0.0,
                             action="arrived" if visible else "search")


def run_search(perceiver_band, known=99.0):
    robot, events = KinematicRobot(), []
    executor = explorer(robot, SeenWhere(robot, perceiver_band), mapped_up_to(known), events)
    executor.config.second_view_m = 0.35
    result = executor.execute(step("search", {"object": "apple", "area": "living_room"}), "puppypi_1")
    return result, events


def test_sighting_confirmed_from_a_second_viewpoint():
    result, events = run_search(perceiver_band=1.0)
    assert result.status == c.SUCCEEDED, result.reason
    views = [e for e in events if e["event"] == "second_view"]
    assert views and views[0]["visible"] and views[0]["side"] == "forward"


def test_a_sighting_the_second_view_contradicts_does_not_count():
    result, events = run_search(perceiver_band=0.1)  # only visible from the original line of sight
    assert result.status == c.BLOCKED and result.reason_code == "OBJECT_NOT_FOUND"
    assert any(e["event"] == "second_view" and not e["visible"] for e in events)
    assert any(e["event"] == "rejected" and "second viewpoint" in e["reason"] for e in events)


class NeverArrives:
    """A navigator wrapper whose sideways goals never finish (the trot-gait wobble at a short goal)."""

    def __init__(self, nav):
        self.nav, self.pending = nav, False

    def go_to(self, goal):
        self.pending = True

    def back_up(self, distance):
        self.pending = False
        return self.nav.back_up(distance)

    def result(self):
        return None if self.pending else self.nav.result()

    def cancel(self):
        self.pending = False
        self.nav.cancel()

    def __getattr__(self, name):
        return getattr(self.nav, name)


def test_a_viewpoint_that_is_never_reached_times_out_instead_of_hanging():
    robot, events = KinematicRobot(), []
    executor = explorer(robot, SeenWhere(robot, 1.0), mapped_up_to(99.0), events)
    executor.config.second_view_m = 0.35
    executor.config.second_view_timeout_s = 5.0
    executor.nav = NeverArrives(executor.nav)
    executor.nav.back_up = lambda distance: setattr(executor.nav, "pending", True)  # backing up is blocked too
    result = executor.execute(step("search", {"object": "apple", "area": "living_room"}), "puppypi_1")
    reasons = [e["reason"] for e in events if e["event"] == "rejected"]
    assert any("not reached in 5 s" in r for r in reasons)
    # every move gives up after 5 s and the search carries on turning (it re-sights the target each turn
    # and never confirms it, so here the step ends at its own deadline instead of hanging in one move)
    assert sum("not reached" in r for r in reasons) >= 3
    assert result.status != c.SUCCEEDED
