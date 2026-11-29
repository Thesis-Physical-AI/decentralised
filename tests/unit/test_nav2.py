import math

import pytest

from puppy_agent.nav2 import Nav2Navigator
from puppy_agent.navigation import ABORTED, CANCELED, SUCCEEDED, Pose2D

from .fakes import KinematicRobot


class FakeHandle:
    def __init__(self, kind, arg, finish_after, outcome):
        self.kind, self.arg, self.left, self.outcome = kind, arg, finish_after, outcome
        self.canceled = False

    def tick(self):
        self.left -= 1

    def status(self):
        if self.canceled:
            return CANCELED
        return self.outcome if self.left <= 0 else None

    def feedback(self):
        return {"steps_left": self.left}

    def cancel(self):
        self.canceled = True


class FakeActions:
    """Nav2 action adapter double: every goal finishes with `outcome` after `finish_after` spins."""

    def __init__(self, finish_after=3, outcome=SUCCEEDED):
        self.finish_after, self.outcome = finish_after, outcome
        self.sent = []

    def _send(self, kind, arg):
        handle = FakeHandle(kind, arg, self.finish_after, self.outcome)
        self.sent.append(handle)
        return handle

    def navigate_to_pose(self, goal):
        return self._send("navigate_to_pose", goal)

    def spin(self, angle):
        return self._send("spin", angle)

    def back_up(self, distance):
        return self._send("back_up", distance)

    def spin_once(self):
        for handle in self.sent:
            handle.tick()


def run(nav, limit=50):
    for _ in range(limit):
        if nav.result() is not None:
            break
        nav.spin_once()
    return nav.result()


def test_go_to_sends_navigate_to_pose_and_reports_success():
    actions = FakeActions()
    nav = Nav2Navigator(actions, KinematicRobot())
    nav.go_to(Pose2D(1.0, 2.0, 0.5))
    assert nav.result() is None
    assert run(nav) == SUCCEEDED
    assert actions.sent[0].kind == "navigate_to_pose"
    assert actions.sent[0].arg == Pose2D(1.0, 2.0, 0.5)


def test_goal_without_heading_faces_direction_of_travel():
    actions = FakeActions()
    nav = Nav2Navigator(actions, KinematicRobot())  # robot at the origin
    nav.go_to(Pose2D(0.0, 1.0, None))
    assert actions.sent[0].arg.yaw == pytest.approx(math.pi / 2)


@pytest.mark.parametrize("outcome", [ABORTED, CANCELED])
def test_failures_are_reported_as_nav2_results(outcome):
    nav = Nav2Navigator(FakeActions(outcome=outcome), KinematicRobot())
    nav.spin(math.pi / 4)
    assert run(nav) == outcome


def test_back_up_distance_is_positive():
    actions = FakeActions()
    nav = Nav2Navigator(actions, KinematicRobot())
    nav.back_up(-0.2)
    assert actions.sent[0].kind == "back_up" and actions.sent[0].arg == 0.2


def test_new_command_cancels_the_one_in_progress():
    actions = FakeActions(finish_after=10)
    nav = Nav2Navigator(actions, KinematicRobot())
    nav.go_to(Pose2D(1.0, 0.0, 0.0))
    nav.spin(1.0)
    assert actions.sent[0].canceled  # the navigation goal is stopped before the behaviour runs
    assert not actions.sent[1].canceled
    assert run(nav) == SUCCEEDED


def test_navigation_goal_preempts_the_previous_one_without_cancelling_it():
    actions = FakeActions(finish_after=10)
    nav = Nav2Navigator(actions, KinematicRobot())
    nav.go_to(Pose2D(1.0, 0.0, 0.0))
    nav.go_to(Pose2D(2.0, 0.0, 0.0))
    assert not actions.sent[0].canceled  # a cancel could also abort the pending new goal in bt_navigator
    assert run(nav) == SUCCEEDED and actions.sent[1].arg.x == 2.0


def test_replacing_a_behaviour_waits_for_its_cancel_but_navigation_does_not():
    class SlowCancel(FakeHandle):
        def __init__(self, *a):
            super().__init__(*a)
            self.cancel_spins = None

        def cancel(self):
            self.cancel_spins = 3  # the server needs a few spins to process the cancel

        def tick(self):
            super().tick()
            if self.cancel_spins is not None:
                self.cancel_spins -= 1
                self.canceled = self.cancel_spins <= 0

    class Actions(FakeActions):
        def _send(self, kind, arg):
            handle = SlowCancel(kind, arg, self.finish_after, self.outcome)
            self.sent.append(handle)
            return handle

    actions = Actions(finish_after=50)
    nav = Nav2Navigator(actions, KinematicRobot())
    nav.spin(1.0)
    nav.go_to(Pose2D(1.0, 0.0, 0.0))
    assert actions.sent[0].status() == CANCELED  # spin cancel landed before the new goal was sent
    nav.go_to(Pose2D(2.0, 0.0, 0.0))
    assert actions.sent[1].cancel_spins is None  # navigation goals preempt natively, no cancel
    assert len(actions.sent) == 3


def test_cancel_ends_the_goal_as_canceled():
    actions = FakeActions(finish_after=10)
    nav = Nav2Navigator(actions, KinematicRobot())
    nav.go_to(Pose2D(1.0, 0.0, 0.0))
    nav.cancel()
    assert actions.sent[0].canceled
    assert nav.result() == CANCELED


def test_cancel_when_idle_does_nothing():
    nav = Nav2Navigator(FakeActions(), KinematicRobot())
    nav.cancel()
    assert nav.result() is None


def test_unknown_result_is_an_error():
    nav = Nav2Navigator(FakeActions(outcome="EXPLODED"), KinematicRobot())
    nav.spin(0.1)
    with pytest.raises(ValueError):
        run(nav)
