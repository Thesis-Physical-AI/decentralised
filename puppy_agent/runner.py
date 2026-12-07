"""Mission running shared by the single-process prototype (run_prototype.py) and the ROS 2 edge agent.

Everything here is simulator-independent: the caller passes the robot, the executor and a few hooks
(pause/resume the world, keep the host responsive) so the same mission, session and reporting logic
runs whether Isaac Sim is in this process or behind ROS 2 topics.
"""
import json
import os
import threading
import time
from pathlib import Path

from .contracts import SUCCEEDED, StepAssignment
from .session import ExecutionSession, Mailbox, write_json

# p_yes thresholds per model and image-splitting setting, calibrated on the 120-image benchmark set
# (docs/ONBOARD_VLM.md): small models put most probability on "no", so 0.5 is the wrong cut-off.
# Picked by the server's model; models not listed fall back to 0.5.
THRESHOLDS = {
    "SmolVLM-256M-Instruct-int8__split0": {"visible": 0.1715, "near": 0.5451},
    "SmolVLM-256M-Instruct__split0": {"visible": 0.0102, "near": 0.0353},
    "SmolVLM-256M-Instruct__split1": {"visible": 0.0108, "near": 0.2969},
    "SmolVLM-500M-Instruct-int8__split0": {"visible": 0.151, "near": 0.2632},
    "SmolVLM-500M-Instruct__split0": {"visible": 0.0151, "near": 0.3203},
    "SmolVLM-500M-Instruct__split1": {"visible": 0.0031, "near": 0.0943},
    "SmolVLM-Instruct__split0": {"visible": 0.4217, "near": 0.4183},
    "SmolVLM-Instruct__split1": {"visible": 0.7071, "near": 0.5255},
    "SmolVLM2-256M-Video-Instruct__split0": {"visible": 0.0664, "near": 0.0656},
    "SmolVLM2-500M-Video-Instruct__split0": {"visible": 0.6478, "near": 0.5831},
}


def vlm_perceiver(url, threshold=None, thresholds_file=None):
    """A VlmPerceiver with the calibrated thresholds for the model the server is running."""
    from .perception import VlmPerceiver
    server = VlmPerceiver(url).health()
    key = f"{server['model']}{'-int8' if server.get('quantize') else ''}__split{int(server.get('image_splitting', 0))}"
    calibrated = THRESHOLDS.get(key, {})
    if thresholds_file:
        with open(thresholds_file, encoding="utf-8") as f:
            calibrated = json.load(f).get(key, {})
    visible = threshold if threshold is not None else calibrated.get("visible", 0.5)
    near = threshold if threshold is not None else calibrated.get("near", 0.5)
    print(f"VLM server: {server['model']} profile={server.get('profile')} thresholds visible={visible:.4g} "
          f"near={near:.4g} ({'calibrated: ' + key if calibrated and threshold is None else 'manual/default'})",
          flush=True)
    return VlmPerceiver(url, threshold=visible, near_threshold=near)


def format_event(event):
    """One human-readable line (or a few) for an executor event; None for events not worth printing."""
    if event["event"] in ("step_start", "step_end"):  # the runner prints its own step line
        return None
    if event["event"] == "answer" and event["question"] == "analyze":
        pad = " " * 22
        text = (f"see #{event['frame_id']} \"{event['phrase']}\": action={event['action']} "
                f"visible={'yes' if event['visible'] else 'no'} where={event['where']} "
                f"near={'yes' if event['near'] else 'no'} blocked={'yes' if event['blocked'] else 'no'}  "
                f"({event['latency_s']} s, frame {event['age_s']} s old"
                + (f", {event['late_s']} s late" if event["late_s"] else "") + ")"
                + f"\n{pad}scene: {event['scene']}\n{pad}objects: {event['objects']}\n{pad}target: {event['target']}")
    elif event["event"] == "feed":
        text = (f"feed    {event['frames']} frames, {event['analyses']} analysed in {event['robot_seconds']} s robot time: "
                f"{event['frame_hz']} frames/s, {event['analysis_hz']} analyses/s, median latency "
                f"{event['median_latency_s']} s, {event['late']} late")
        if event["analyses"] and event["analysis_hz"] < 1.0:
            text += "  WARNING: below 1 analysis/s"
    elif event["event"] == "command":
        text = f"command {event['action']} -> {event['motion']} " + str(event.get("goal", event.get("angle_deg", event.get("distance_m", ""))))
    elif event["event"] == "rejected":
        text = f"reject  {event['action']}: {event['reason']}"
    elif event["event"] == "answer":
        answer = event.get("direction", event.get("visible", event.get("near")))
        text = f"ask {event['question']:7s} \"{event['phrase']}\" -> {answer}  [{event['detail']}] ({event['latency_s']} s)"
    elif event["event"] == "arrival_claim":
        text = f"arrival claim: {event['entity']} centred and near (VLM voted {event['from']}); checking a still image"
    elif event["event"] == "near_check":
        text = f"near?   map distance {event['distance_m']} m -> {event['near']}"
    else:
        text = f"{event['event']:8s} goal {event.get('goal')}" + (f" (VLM said {event['from']})" if "from" in event else "")
    if event["event"] == "look":
        text = f"look    {event['goal']} -> {'in view' if event['visible'] else 'not in view'} (ground truth)"
    who = f" {event['robot_id']}" if "robot_id" in event else ""
    return f"    t={event['sim_t']:7.2f} {event['step_id']}{who} {text}"


class EventLog:
    """events.jsonl plus a printed line per event, stamped with sim time and plan revision."""

    def __init__(self, out, now):
        self.now, self.revision = now, 0
        self._file = open(os.path.join(out, "events.jsonl"), "w", encoding="utf-8")
        self._lock = threading.Lock()  # robots executing in parallel log from their own threads

    def __call__(self, event):
        event = {"sim_t": round(self.now(), 2), "plan_revision": self.revision, **event}
        line = format_event(event)
        with self._lock:
            self._file.write(json.dumps(event) + "\n")
            self._file.flush()
            if line is not None:
                print(line, flush=True)

    def close(self):
        self._file.close()


class MissionRunner:
    """Runs one revision of a mission (managed dispatch or legacy step list) and writes results.json.

    peers maps further robot IDs to (robot, executor, on_event) for robots that share this mission (e.g.
    the simulated drone). With peers, managed dispatches run each robot in its own thread, in parallel.
    A peer executor may offer finish() (e.g. return and land), called after each revision's run.
    """

    def __init__(self, robot, executor, robot_id, out, *, meta, peers=None):
        self.robot, self.executor, self.robot_id, self.out, self.meta = robot, executor, robot_id, out, meta
        self.peers = dict(peers or {})
        self.records = []
        self._records_lock = threading.Lock()

    def execute_and_record(self, step):
        return self.record_with(self.robot, self.executor, self.robot_id, step)

    def record_with(self, robot, executor, robot_id, step, on_event=None):
        wall, sim_t0 = time.perf_counter(), robot.now()
        on_event = on_event or getattr(executor, "on_event", None) or (lambda event: None)
        tag = {} if robot_id == self.robot_id else {"robot_id": robot_id}
        on_event({"step_id": step.step_id, **tag, "event": "step_start", "instruction": step.instruction})
        result = executor.execute(step, robot_id)
        pose = robot.odom()
        record = {"step_id": step.step_id, "instruction": step.instruction, **result.to_dict(),
                  "sim_seconds": round(robot.now() - sim_t0, 2),
                  "wall_seconds": round(time.perf_counter() - wall, 2),
                  "end_pose": [round(pose.x, 3), round(pose.y, 3), round(pose.yaw, 3)],
                  "perception_queries": executor.trace.queries, "live_feed": executor.feed_stats}
        with self._records_lock:
            self.records.append(record)
        on_event({"step_id": step.step_id, **tag, "event": "step_end", "instruction": step.instruction,
                  "status": result.status, "reason_code": result.reason_code, "reason": result.reason,
                  "sim_seconds": record["sim_seconds"], "wall_seconds": record["wall_seconds"],
                  "end_pose": record["end_pose"]})
        line = f"{result.status}" + (f"/{result.reason_code}" if result.reason_code else "")
        who = "" if robot_id == self.robot_id else f" {robot_id}"
        print(f"[{step.step_id}]{who} {step.instruction:32s} {line:28s} {result.reason}  "
              f"(sim {record['sim_seconds']} s, {len(executor.trace.queries)} queries)", flush=True)
        return result

    def run_once(self, manager, mission):
        self.records.clear()
        execution_report = None
        if manager and self.peers:
            executors = {self.robot_id: self.execute_and_record}
            for robot_id, (robot, executor, on_event) in self.peers.items():
                executors[robot_id] = (lambda step, r=robot, e=executor, rid=robot_id, cb=on_event:
                                       self.record_with(r, e, rid, step, cb))
            try:
                execution_report = manager.run_parallel(executors)
            finally:
                for robot_id, (_, executor, _) in self.peers.items():
                    if hasattr(executor, "finish"):
                        print(f"{robot_id}: {executor.finish()}", flush=True)
            order = {s["step_id"]: i for i, s in enumerate(execution_report["steps"])}
            self.records.sort(key=lambda r: order.get(r["step_id"], len(order)))
            recorded = {r["step_id"] for r in self.records}
            self.records.extend(r for r in execution_report["steps"] if r["step_id"] not in recorded)
            self.records.sort(key=lambda r: order.get(r["step_id"], len(order)))
        elif manager:
            execution_report = manager.run({self.robot_id: self.execute_and_record})
            recorded = {r["step_id"] for r in self.records}
            self.records.extend(r for r in execution_report["steps"] if r["step_id"] not in recorded)
        else:
            status = {}
            for raw in mission["steps"]:
                step = StepAssignment.from_dict({"mission_id": mission["mission_id"],
                                                 "plan_revision": mission.get("plan_revision", 0),
                                                 "robot_id": self.robot_id, **raw})
                blocked_by = [d for d in step.depends_on if status.get(d) != SUCCEEDED]
                if blocked_by:
                    status[step.step_id] = "NOT_DISPATCHED"
                    self.records.append({"step_id": step.step_id, "instruction": step.instruction,
                                         "status": "NOT_DISPATCHED",
                                         "reason": f"dependencies not succeeded: {blocked_by}"})
                    print(f"[{step.step_id}] NOT_DISPATCHED (waiting on {blocked_by})", flush=True)
                    continue
                status[step.step_id] = self.execute_and_record(step).status
        summary = {"mission_id": mission["mission_id"], **self.meta, "steps": list(self.records)}
        if execution_report:
            summary["execution"] = execution_report
        write_json(Path(self.out) / "results.json", summary)
        print(f"results: {os.path.join(self.out, 'results.json')}", flush=True)
        return summary


def run_session(runner, manager, mission, session_dir, *, revision, timeout_s, idle_timeout_s,
                checkpoint, pause, resume, keep_alive, alive, on_revision=lambda r: None):
    """Persistent session: run, idle at a checkpoint, accept validated revisions through the mailbox.

    checkpoint() -> {"pose": [x, y, yaw], "sim_time": t, "safety": str} measured with the world paused;
    pause()/resume() freeze and unfreeze physics; keep_alive() keeps the host responsive while idle;
    alive() is False once the host is shutting down.
    """
    mailbox = Mailbox(session_dir)
    session = ExecutionSession(mission["mission_id"], revision=revision, timeout_s=timeout_s)

    def measure_checkpoint():
        pause()
        return checkpoint()

    mailbox.publish(session)
    summary = None
    while alive():
        on_revision(session.revision)
        start = runner.robot.odom()
        summary = runner.run_once(manager, mission)
        summary.update(session_id=session.session_id, start_pose=[start.x, start.y, start.yaw])
        runner.robot.set_cmd_vel(0, 0)
        pause()  # keep the host responsive without advancing physics while awaiting a revision
        state = checkpoint()
        session.idle(pose=state["pose"], sim_time=state["sim_time"], safety=state["safety"])
        summary["checkpoint"] = session.state()
        write_json(mailbox.root / "reports" / f"{session.revision}.json", summary)
        write_json(Path(runner.out) / "results.json", summary)
        mailbox.publish(session)
        deadline = time.monotonic() + idle_timeout_s
        manager = None
        while alive() and session.phase == "IDLE":
            manager = mailbox.next_command(session, measure_checkpoint)
            if time.monotonic() > deadline:
                session.phase, session.token = "CLOSED", None
                mailbox.publish(session)
            keep_alive()
            time.sleep(.02)
        if session.phase == "CLOSED" or manager is None:
            break
        mission = manager.mission
        resume()
    session.phase, session.token = "CLOSED", None
    mailbox.publish(session)
    return summary
