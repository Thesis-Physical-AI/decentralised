import copy
import threading

import pytest

from puppy_agent import contracts as c
from puppy_agent.execution import ExecutionManager

from .test_dispatch import dispatch


def two_robot_plan(drone_depends_on=()):
    plan = dispatch()
    plan["steps"] = [s for s in plan["steps"] if s["action"] != "grab"]
    scout = copy.deepcopy(plan["steps"][0])
    scout.update(id="D1", robot="drone_1", action="inspect", args={"target": "crate"},
                 instruction="[inspect] crate", depends_on=list(drone_depends_on))
    plan["steps"].append(scout)
    return plan


def result(step, status=c.SUCCEEDED, code=""):
    return c.StepResult(**{k: getattr(step, k) for k in ("mission_id", "plan_revision", "step_id", "robot_id", "attempt")},
                        status=status, reason_code=code)


def test_independent_robots_run_at_the_same_time():
    both_running = threading.Barrier(2, timeout=5)

    def executor(step):
        both_running.wait()  # deadlocks (BrokenBarrierError) unless both robots are in flight together
        return result(step)

    run = ExecutionManager(two_robot_plan(), plan_revision=0, timeout_s=60)
    calls = []
    report = run.run_parallel({"puppypi_1": lambda s: calls.append(s.step_id) or executor(s),
                               "drone_1": lambda s: calls.append(s.step_id) or executor(s)})
    assert report["status"] == "SUCCEEDED"
    assert "D1" in calls[:2]


def test_cross_robot_dependency_waits():
    order = []
    plan = two_robot_plan(drone_depends_on=["S1"])
    report = ExecutionManager(plan, plan_revision=0, timeout_s=60).run_parallel(
        {"puppypi_1": lambda s: order.append(s.step_id) or result(s),
         "drone_1": lambda s: order.append(s.step_id) or result(s)})
    assert report["status"] == "SUCCEEDED"
    assert order == ["S1", "D1"]


def test_failure_stops_new_work_but_lets_the_peer_finish():
    started = threading.Event()

    def puppy(step):
        started.wait(5)
        return result(step, c.BLOCKED, "OBJECT_NOT_FOUND")

    def drone(step):
        started.set()
        return result(step)

    report = ExecutionManager(two_robot_plan(), plan_revision=0, timeout_s=60).run_parallel(
        {"puppypi_1": puppy, "drone_1": drone})
    statuses = {s["step_id"]: s["status"] for s in report["steps"]}
    assert report["status"] == "HALTED"
    assert statuses["D1"] == c.SUCCEEDED  # already in flight when the puppy failed
    assert statuses["S1"] == c.BLOCKED
    assert all(v == "NOT_DISPATCHED" for k, v in statuses.items() if k not in {"S1", "D1"})


def test_executor_exception_is_raised_after_peers_stop():
    def drone(step):
        raise RuntimeError("link lost")

    with pytest.raises(RuntimeError, match="link lost"):
        ExecutionManager(two_robot_plan(), plan_revision=0, timeout_s=60).run_parallel(
            {"puppypi_1": result, "drone_1": drone})


def test_missing_peer_leaves_its_work_pending():
    report = ExecutionManager(two_robot_plan(), plan_revision=0, timeout_s=60).run_parallel({"puppypi_1": result})
    assert report["status"] == "PENDING"
    assert next(s for s in report["steps"] if s["step_id"] == "D1")["reason"] == "executor unavailable"
