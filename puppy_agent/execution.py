"""Fleet dispatch and result correlation; no ROS or model calls.

run() serializes every step, even of independent robots. run_parallel() gives each robot its own
worker so independent robots execute at the same time. Dependencies remain global in both.
Any failure stops new dispatches (steps already in flight on other robots finish and are reported);
unregistered executors leave work pending.
"""
import copy
import threading

from . import contracts as c
from .dispatch import adapt_dispatch

TERMINAL = {c.SUCCEEDED, c.FAILED, c.BLOCKED, c.TIMED_OUT, c.CANCELED, c.REJECTED}
IDENTITY = ("mission_id", "plan_revision", "step_id", "robot_id", "attempt")


class ExecutionManager:
    def __init__(self, plan, *, plan_revision, timeout_s):
        self.mission = adapt_dispatch(plan, plan_revision=plan_revision, timeout_s=timeout_s)
        self.assignments = [c.StepAssignment.from_dict(s) for s in self.mission["steps"]]
        self.results = {}
        self.active = {}  # robot_id -> the step that robot is executing
        self.halted = False

    @property
    def in_flight(self):
        """The in-flight step when exactly one is running (serial use), else None."""
        return next(iter(self.active.values())) if len(self.active) == 1 else None

    def _ready(self, robot_id=None):
        if self.halted:
            return []
        running = {s.step_id for s in self.active.values()}
        return [copy.deepcopy(s) for s in self.assignments
                if s.step_id not in self.results and s.step_id not in running
                and s.robot_id not in self.active and (robot_id is None or s.robot_id == robot_id)
                and all(self.results.get(d, {}).get("status") == c.SUCCEEDED for d in s.depends_on)]

    def ready(self):
        """Steps that may start now in serial mode (none while any step is in flight)."""
        return [] if self.active else self._ready()

    def start(self, step_id, *, parallel=False):
        candidates = self._ready() if parallel else self.ready()
        step = next((s for s in candidates if s.step_id == step_id), None)
        if step is None:
            raise c.ContractError(f"step {step_id} is not ready")
        self.active[step.robot_id] = copy.deepcopy(step)
        return step

    def accept(self, result):
        raw = result.to_dict() if isinstance(result, c.StepResult) else copy.deepcopy(result)
        step = self.active.get(raw.get("robot_id"))
        if step is None or any(raw.get(k) != getattr(step, k) for k in IDENTITY):
            raise c.ContractError("result does not match the in-flight assignment")
        if raw.get("status") not in TERMINAL:
            raise c.ContractError("result must have a terminal executor status")
        # Apply existing status/reason invariants before recording feedback.
        checked = c.StepResult(**raw)
        self.results[step.step_id] = checked.to_dict()
        del self.active[step.robot_id]
        self.halted = self.halted or checked.status != c.SUCCEEDED

    def run(self, executors):
        """executors maps robot IDs to synchronous callables: assignment -> StepResult.

        Exceptions and invalid feedback halt this run visibly; they are never
        retried or converted into successful results. The assignment remains in flight.
        """
        while True:
            step = next((s for s in self.ready() if s.robot_id in executors), None)
            if step is None:
                return self.report(executors)
            self.accept(executors[step.robot_id](self.start(step.step_id)))

    def run_parallel(self, executors):
        """Like run(), but each robot executes its ready steps in its own thread, concurrently.

        A robot waits while its next step depends on another robot's unfinished work. The first
        exception (from an executor or invalid feedback) stops new dispatches; the other robots
        finish their current step, then the exception is raised here.
        """
        changed = threading.Condition()
        errors = []

        def worker(robot_id):
            while True:
                with changed:
                    while True:
                        if errors:
                            return
                        step = next(iter(self._ready(robot_id)), None)
                        if step is not None:
                            self.start(step.step_id, parallel=True)
                            break
                        if not self.active:  # nothing running anywhere: no step can become ready
                            changed.notify_all()
                            return
                        changed.wait()
                try:
                    result = executors[robot_id](step)
                except BaseException as error:  # noqa: BLE001 - re-raised by the caller below
                    with changed:
                        errors.append(error)
                        changed.notify_all()
                    return
                with changed:
                    try:
                        self.accept(result)
                    except Exception as error:  # noqa: BLE001
                        errors.append(error)
                    changed.notify_all()

        threads = [threading.Thread(target=worker, args=(robot_id,), name=f"exec-{robot_id}", daemon=True)
                   for robot_id in executors]
        for thread in threads:
            thread.start()
        for thread in threads:
            while thread.is_alive():
                thread.join(timeout=0.2)  # short joins keep Ctrl+C responsive in the main thread
        if errors:
            raise errors[0]
        return self.report(executors)

    def report(self, executors=()):
        steps = []
        for step in self.assignments:
            if step.step_id in self.results:
                steps.append(copy.deepcopy(self.results[step.step_id]))
                continue
            waiting = [d for d in step.depends_on if self.results.get(d, {}).get("status") != c.SUCCEEDED]
            reason = ("mission halted after unsuccessful step" if self.halted else
                      f"dependencies not succeeded: {waiting}" if waiting else
                      "executor unavailable" if step.robot_id not in executors else "pending")
            steps.append({"step_id": step.step_id, "robot_id": step.robot_id,
                          "status": "NOT_DISPATCHED", "reason": reason})
        return {"mission_id": self.mission["mission_id"],
                "plan_revision": self.mission["plan_revision"],
                "status": "HALTED" if self.halted else
                          "SUCCEEDED" if len(self.results) == len(self.assignments) else "PENDING",
                "steps": steps}
