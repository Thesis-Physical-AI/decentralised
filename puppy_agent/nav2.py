"""Nav2Navigator: the executor's Navigator interface (navigation.py) backed by Nav2 actions.

The navigation interface was shaped after Nav2 from the start, so this is a thin mapping:

    go_to(pose)        -> NavigateToPose (map frame)
    spin(angle)        -> Spin   (relative yaw)
    back_up(distance)  -> BackUp (straight back)
    cancel()           -> cancel the goal in flight
    result()           -> SUCCEEDED / ABORTED / CANCELED once the action ends, else None

Nothing here imports ROS: the action calls go through an `actions` adapter (ros_io.Nav2Actions in
the edge agent, a fake in the unit tests). An adapter returns a goal handle with
`status()` (None while running, else one of the three results), `feedback()` and `cancel()`.
"""
import math
from typing import Optional, Protocol

from .navigation import ABORTED, CANCELED, SUCCEEDED, Pose2D

RESULTS = (SUCCEEDED, ABORTED, CANCELED)


class GoalHandle(Protocol):
    def status(self) -> Optional[str]: ...
    def feedback(self) -> dict: ...
    def cancel(self) -> None: ...


class Nav2Actions(Protocol):
    def navigate_to_pose(self, goal: Pose2D) -> GoalHandle: ...
    def spin(self, angle: float) -> GoalHandle: ...
    def back_up(self, distance: float) -> GoalHandle: ...
    def spin_once(self) -> None: ...


class Nav2Navigator:
    def __init__(self, actions, robot, cancel_wait_spins=100):
        self.actions, self.robot = actions, robot
        self.cancel_wait_spins = cancel_wait_spins
        self._handle = self._kind = None
        self._result = None

    # -- goals ---------------------------------------------------------------------------------------
    def go_to(self, goal):
        if goal.yaw is None:  # "any final heading": arrive facing the direction of travel
            pose = self.robot.odom()
            goal = Pose2D(goal.x, goal.y, math.atan2(goal.y - pose.y, goal.x - pose.x))
        self._start("navigate", lambda: self.actions.navigate_to_pose(goal))

    def spin(self, angle):
        self._start("spin", lambda: self.actions.spin(angle))

    def back_up(self, distance):
        self._start("back_up", lambda: self.actions.back_up(abs(distance)))

    def cancel(self):
        if self._handle is not None:
            self._handle.cancel()
            self._handle, self._kind, self._result = None, None, CANCELED

    # -- progress ------------------------------------------------------------------------------------
    def spin_once(self):
        self.actions.spin_once()
        self._poll()

    def result(self):
        self._poll()
        return self._result

    def feedback(self):
        return self._handle.feedback() if self._handle is not None else {}

    def _start(self, kind, send):
        old = self._handle
        if old is not None:  # a new command replaces the one in progress, like SimpleNavigator
            if self._kind == kind == "navigate":
                # NavigateToPose preempts natively. Cancelling first is a race: if the cancel is processed
                # while the new goal is still pending, bt_navigator terminates both ("Aborting handle").
                pass
            else:
                # Nav2 behaviours (Spin, BackUp) cannot be preempted, and a navigation goal must stop before
                # a behaviour drives the robot: cancel and wait until the cancel has landed.
                old.cancel()
                for _ in range(self.cancel_wait_spins):
                    if old.status() is not None:
                        break
                    self.actions.spin_once()
        self._handle, self._kind, self._result = send(), kind, None

    def _poll(self):
        if self._handle is None:
            return
        status = self._handle.status()
        if status is not None:
            if status not in RESULTS:
                raise ValueError(f"unknown Nav2 result {status!r}")
            self._handle, self._kind, self._result = None, None, status
