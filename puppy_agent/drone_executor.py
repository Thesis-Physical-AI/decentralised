"""Step executor for the simulated quadcopter (drone_1): movetowards, inspect and search from the air.

The drone flies to a viewpoint that faces its target, hovers, and checks the target against its front
camera's view frustum. It knows the world-file map (oracle positions, like PuppyPi's --map world mode)
and judges visibility from simulator truth (oracle perception, labelled in results.json meta.peers);
observations use the contract source "perception", like PuppyPi's ground-truth perceiver, never "vlm".
Flight is straight lines at a cruise altitude: there is no aerial obstacle planner, so a route that
would cross something taller than the cruise altitude is refused with PATH_BLOCKED instead of flown.

With a VLM perceiver (vlm=True runs), the drone's control comes from the VLM instead: it knows only where
the search area is (a room, or the furniture an object sits on), never the target's position. It flies
there, turns in place asking "is <phrase> visible?", centres the target with "where is it?" (left/centre/
right), and approaches in short hops until the VLM says it is near. Simulator truth is only logged next
to each answer (truth_visible) for scoring; it never steers the drone or decides the result.

The flyer (DroneLink over ROS 2, or a test double) offers:
    now() -> sim seconds              state() -> {"position": (x, y, z), "yaw", "speed", "flight", "safety"}
    takeoff()  land()  goto(x, y, z, yaw)    wait(seconds)    capture() -> RGB array or None
"""
import math
import os
from types import SimpleNamespace

from . import contracts as c
from .navigation import Pose2D

ROBOT_ID = "drone_1"
SUPPORTED = {"movetowards": ("target",), "inspect": ("target",), "search": ("object", "area")}
CAMERA_OFFSET = (0.12, 0.0, 0.015)  # sim/drone_sim.py FrontCamera, in the body frame; looks along body +x
CAMERA_HFOV = 2 * math.atan(20.955 / (2 * 12.0))
CAMERA_VFOV = 2 * math.atan(20.955 * 240 / 320 / (2 * 12.0))
VIEW_MARGIN = math.radians(4)  # the target centre must be this far inside the frame edges
ROTOR_ENVELOPE_M = 0.33  # arm + rotor radius (sim/drone_sim.py Airframe defaults)
POSITION_TOLERANCE_M = 0.10
SPEED_TOLERANCE_M_S = 0.15
SCAN_ALTITUDE_M = 0.4  # the camera looks level: low enough that low objects 0.7-3 m away are in frame
APPROACH_ALTITUDE_M = 0.4
SCAN_STEP = math.radians(30)  # 82 degree HFOV: 30 degree turns overlap generously
CENTRE_TURN = math.radians(18)
HOP_M = 0.35
MAX_HOPS = 8


class _StepEnded(Exception):
    def __init__(self, status, reason_code, reason):
        super().__init__(reason)
        self.status, self.reason_code, self.reason = status, reason_code, reason


def _footprint(spec):
    shape = spec.get("shape") or {}
    if shape.get("type") == "box":
        return shape["size"][0], shape["size"][1], shape["size"][2]
    if shape.get("type") == "sphere":
        return 2 * shape["radius"], 2 * shape["radius"], 2 * shape["radius"]
    size = shape.get("footprint") or shape.get("size")
    if size:
        return size[0], size[1], size[2] if len(size) > 2 else 0.5
    return None


def _top(spec):
    size = _footprint(spec)
    return spec["position"][2] + (size[2] / 2 if size else 0.0)


def in_camera_view(drone_xyz, drone_yaw, target_xyz, max_range_m=6.0):
    """True if target_xyz is inside the front camera's frustum (centre test with a small margin)."""
    cx = drone_xyz[0] + math.cos(drone_yaw) * CAMERA_OFFSET[0]
    cy = drone_xyz[1] + math.sin(drone_yaw) * CAMERA_OFFSET[0]
    cz = drone_xyz[2] + CAMERA_OFFSET[2]
    dx, dy, dz = target_xyz[0] - cx, target_xyz[1] - cy, target_xyz[2] - cz
    forward = math.cos(drone_yaw) * dx + math.sin(drone_yaw) * dy
    left = -math.sin(drone_yaw) * dx + math.cos(drone_yaw) * dy
    if forward <= 0.05 or math.sqrt(dx * dx + dy * dy + dz * dz) > max_range_m:
        return False
    return (abs(math.atan2(left, forward)) <= CAMERA_HFOV / 2 - VIEW_MARGIN
            and abs(math.atan2(dz, forward)) <= CAMERA_VFOV / 2 - VIEW_MARGIN)


class DroneExecutor:
    def __init__(self, flyer, world, *, on_event=None, out=None, cruise_altitude_m=1.0, standoff_m=1.0,
                 settle_s=1.0, perceiver=None, describe=None, vlm_min_budget_s=300.0):
        self.flyer, self.world = flyer, world
        self.perceiver = perceiver  # None: oracle (simulator truth) checks; else VLM-driven control
        self.describe = describe or (lambda name: self.entities[name].get("description") or name.replace("_", " "))
        self.vlm_min_budget_s = vlm_min_budget_s
        self.entities = world.get("entities", {})
        room = world.get("room", {})
        self.arena = room.get("size", [4.0, 4.0])
        self.walls = room.get("interior_walls", [])
        self.wall_height = room.get("wall_height", 0.25)
        airframe = (world.get("drone") or {}).get("airframe", {})
        self.max_altitude = airframe.get("max_altitude_m", 2.0)
        self.cruise = cruise_altitude_m
        self.standoff = standoff_m
        self.settle_s = settle_s
        self.on_event = on_event or (lambda event: None)
        self.out = out
        self.home = None  # where the drone took off: it returns there to land
        self.trace = SimpleNamespace(queries=[])
        self.feed_stats = None
        self.step = None
        self.observations = []

    # -- Robot-like interface for MissionRunner records --------------------------------------------------
    def now(self):
        return self.flyer.now()

    def odom(self):
        state = self.flyer.state()
        return Pose2D(state["position"][0], state["position"][1], state["yaw"])

    def set_cmd_vel(self, vx, wz):
        pass  # flight is position-controlled; there is nothing to zero

    # -- public ------------------------------------------------------------------------------------------
    def execute(self, assignment, robot_id):
        started = c.now_iso()
        self.trace = SimpleNamespace(queries=[])
        self.observations = []
        self.step = assignment
        base = dict(mission_id=assignment.mission_id, plan_revision=assignment.plan_revision,
                    step_id=assignment.step_id, robot_id=robot_id, attempt=assignment.attempt)
        try:
            self._check(assignment, robot_id)
            budget = assignment.timeout_s
            if self.perceiver is not None:  # every VLM answer costs time while hovering: scan + hops
                budget = max(budget, self.vlm_min_budget_s)
            self.deadline = self.flyer.now() + budget
            prefix = "_vlm_" if self.perceiver is not None else "_"
            reason = getattr(self, prefix + assignment.action)(**assignment.args)
            status, code = c.SUCCEEDED, ""
        except _StepEnded as end:
            status, code, reason = end.status, end.reason_code, end.reason
        return c.StepResult(**base, status=status, reason_code=code, reason=reason,
                            observations=[c.asdict(o) for o in self.observations],
                            started_at=started, ended_at=c.now_iso())

    def finish(self, timeout_s=90.0):
        """Return to the take-off spot and land, if airborne. Returns a short status line."""
        if self.flyer.state()["flight"] == "LANDED":
            return "landed"
        self.step = SimpleNamespace(step_id="finish")
        self.deadline = self.flyer.now() + timeout_s
        try:
            if self.home is not None:
                x, y = self.home
                self._fly_route((x, y), self.cruise, self.flyer.state()["yaw"])
            self._emit("flight", goal="land")
            self.flyer.land()
            while self.flyer.state()["flight"] != "LANDED":
                self._wait(0.1)
            return "returned and landed"
        except _StepEnded as end:
            return f"landing incomplete: {end.reason}"

    # -- checks ------------------------------------------------------------------------------------------
    def _check(self, a, robot_id):
        if a.robot_id != robot_id:
            raise _StepEnded(c.REJECTED, "INVALID_ARGS", f"step is for {a.robot_id}, this is {robot_id}")
        if a.action not in SUPPORTED:
            raise _StepEnded(c.REJECTED, "UNKNOWN_ACTION", f"the simulated drone cannot '{a.action}'")
        if set(a.args) != set(SUPPORTED[a.action]):
            raise _StepEnded(c.REJECTED, "INVALID_ARGS",
                             f"{a.action} expects args {list(SUPPORTED[a.action])}, got {sorted(a.args)}")
        for name in a.args.values():
            if name not in self.entities:
                raise _StepEnded(c.REJECTED, "INVALID_ARGS", f"unknown entity '{name}'")

    def _emit(self, event, **values):
        self.on_event({"step_id": self.step.step_id, "robot_id": ROBOT_ID, "event": event, **values})

    def _wait(self, seconds):
        self.flyer.wait(seconds)
        state = self.flyer.state()
        if state["safety"]:
            raise _StepEnded(c.BLOCKED, "SAFETY_LIMIT", f"drone safety: {state['safety']}")
        if self.flyer.now() > self.deadline:
            raise _StepEnded(c.TIMED_OUT, "TIMEOUT", "drone step time budget exhausted")
        return state

    # -- geometry ----------------------------------------------------------------------------------------
    def _inside_arena(self, x, y, margin):
        return abs(x) <= self.arena[0] / 2 - margin and abs(y) <= self.arena[1] / 2 - margin

    def _obstacles(self, min_top, exclude=()):
        """(x, y, half_x, half_y) of everything taller than min_top: interior walls and tall entities."""
        boxes = []
        if self.wall_height >= min_top:
            boxes += [(w["center"][0], w["center"][1], w["size"][0] / 2, w["size"][1] / 2) for w in self.walls]
        for name, spec in self.entities.items():
            if name in exclude or not spec.get("present_in_sim", True) or "position" not in spec:
                continue
            size = _footprint(spec)
            if size and _top(spec) >= min_top:
                boxes.append((spec["position"][0], spec["position"][1], size[0] / 2, size[1] / 2))
        return boxes

    @staticmethod
    def _hits(x, y, boxes, clearance):
        return any(abs(x - bx) <= hx + clearance and abs(y - by) <= hy + clearance for bx, by, hx, hy in boxes)

    def _route_clear(self, start, end, altitude):
        boxes = self._obstacles(altitude - 0.3)
        length = math.hypot(end[0] - start[0], end[1] - start[1])
        samples = max(2, int(length / 0.05))
        return not any(self._hits(start[0] + (end[0] - start[0]) * i / samples,
                                  start[1] + (end[1] - start[1]) * i / samples, boxes, ROTOR_ENVELOPE_M)
                       for i in range(samples + 1))

    def viewpoint(self, target_name, from_xy):
        """(x, y, z, yaw): a clear hover point facing the target, preferring the side the drone comes from."""
        spec = self.entities[target_name]
        tx, ty, tz = spec["position"]
        toward = math.atan2(from_xy[1] - ty, from_xy[0] - tx)
        headings = sorted((math.radians(15 * k) for k in range(24)),
                          key=lambda h: abs(math.remainder(h - toward, 2 * math.pi)))
        for distance in (self.standoff, self.standoff * 0.8, self.standoff * 1.3):
            z = min(max(tz + distance * math.tan(math.radians(15)), 0.45), self.max_altitude - 0.2)
            blockers = self._obstacles(z - 0.3, exclude={target_name})
            for heading in headings:
                x, y = tx + distance * math.cos(heading), ty + distance * math.sin(heading)
                if not self._inside_arena(x, y, ROTOR_ENVELOPE_M + 0.12) or self._hits(x, y, blockers, ROTOR_ENVELOPE_M):
                    continue
                yaw = math.atan2(ty - y, tx - x)
                if in_camera_view((x, y, z), yaw, (tx, ty, tz)):
                    return x, y, z, yaw
        return None

    # -- flight ------------------------------------------------------------------------------------------
    def _fly_to(self, x, y, z, yaw, label):
        self._emit("flight", goal=[round(x, 2), round(y, 2), round(z, 2)], label=label)
        self.flyer.goto(x, y, z, yaw)
        steady = 0.0
        while steady < 0.5:
            state = self._wait(0.1)
            px, py, pz = state["position"]
            close = math.dist((px, py, pz), (x, y, z)) < POSITION_TOLERANCE_M
            steady = steady + 0.1 if close and state["speed"] < SPEED_TOLERANCE_M_S else 0.0

    def _airborne(self):
        state = self.flyer.state()
        if state["flight"] == "FLYING":
            return
        if state["flight"] == "LANDING":
            raise _StepEnded(c.BLOCKED, "PRECONDITION_FAILED", "drone is landing")
        x, y, _ = state["position"]
        self.home = self.home or (x, y)
        self._emit("flight", goal=[round(x, 2), round(y, 2), self.cruise], label="takeoff")
        try:
            self.flyer.takeoff()
        except RuntimeError as error:
            raise _StepEnded(c.BLOCKED, "PRECONDITION_FAILED", f"takeoff refused: {error}") from None
        self._fly_to(x, y, self.cruise, state["yaw"], "takeoff")

    def _fly_route(self, goal_xy, altitude, yaw):
        """Climb to cruise, fly straight, then descend to the requested altitude."""
        x, y, z = self.flyer.state()["position"]
        if z < self.cruise - POSITION_TOLERANCE_M:
            self._fly_to(x, y, self.cruise, yaw, "climb")
        if not self._route_clear((x, y), goal_xy, self.cruise):
            raise _StepEnded(c.BLOCKED, "PATH_BLOCKED",
                             f"straight flight at {self.cruise} m would pass something taller; no aerial planner yet")
        if math.dist((x, y), goal_xy) > POSITION_TOLERANCE_M:
            self._fly_to(goal_xy[0], goal_xy[1], self.cruise, yaw, "cruise")
        if abs(altitude - self.cruise) > POSITION_TOLERANCE_M:
            self._fly_to(goal_xy[0], goal_xy[1], altitude, yaw, "descend")

    # -- looking -----------------------------------------------------------------------------------------
    def _look(self, name):
        """Hover, capture one frame, and judge from simulator truth whether the entity is in view."""
        self._wait(self.settle_s)
        state = self.flyer.state()
        spec = self.entities[name]
        visible = (spec.get("present_in_sim", True) and "position" in spec
                   and in_camera_view(state["position"], state["yaw"], spec["position"]))
        image = self.flyer.capture()
        saved = self._save(image, name, visible)
        record = {"entity": name, "visible": bool(visible), "source": "ground_truth",
                  "drone_pose": [round(v, 3) for v in state["position"]] + [round(state["yaw"], 3)]}
        if saved:
            record["image"] = saved
        self.trace.queries.append(record)
        self._emit("look", goal=name, visible=bool(visible), **({"image": saved} if saved else {}))
        return visible, state

    def _save(self, image, name, visible, tag=None):
        if image is None or self.out is None:
            return None
        try:
            from PIL import Image
        except ImportError:
            return None
        filename = f"drone_{self.step.step_id}_{name}_{tag or ('seen' if visible else 'not_seen')}.png"
        Image.fromarray(image).save(os.path.join(self.out, filename))
        return filename

    def _located(self, name, state, area=None):
        value = {"frame": "world", "seen_from": [round(v, 3) for v in state["position"]],
                 "pose": [round(v, 3) for v in self.entities[name]["position"]]}
        if area:
            value["in"] = area
        self.observations.append(c.Observation(
            robot_id=ROBOT_ID, mission_id=self.step.mission_id, step_id=self.step.step_id,
            kind="entity_located", subject=name, value=value, confidence=1.0, source="perception"))

    # -- actions -----------------------------------------------------------------------------------------
    def _go_and_look(self, target):
        """Fly to target's viewpoint (or over a room's centre); returns (visible, state) or None for rooms."""
        spec = self.entities[target]
        if spec.get("kind") == "room":
            self._over_room(target)
            return None
        self._airborne()
        if "position" not in spec:
            raise _StepEnded(c.REJECTED, "INVALID_ARGS", f"'{target}' has no position in the drone's map")
        here = self.flyer.state()["position"]
        view = self.viewpoint(target, here[:2])
        if view is None:
            raise _StepEnded(c.BLOCKED, "PATH_BLOCKED", f"no clear hover viewpoint for {target} inside the arena")
        x, y, z, yaw = view
        self._fly_route((x, y), z, yaw)
        return self._look(target)

    def _movetowards(self, target):
        seen = self._go_and_look(target)
        if seen is None:
            return f"at {target}"
        if not seen[0]:
            raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"reached {target}'s viewpoint but it is not in view")
        return f"hovering at {target}"

    def _inspect(self, target):
        seen = self._go_and_look(target)
        if seen is None:
            return f"inspected {target} from above"
        visible, state = seen
        if not visible:
            raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"inspection did not confirm {target} in view")
        self._located(target, state)
        return f"inspected {target} from the air"

    def _search(self, object, area):  # noqa: A002 - matches the action's argument name
        spec = self.entities[object]
        if "position" not in spec:  # unknown location: look over the area itself
            self._go_and_look(area)
            self.observations.append(c.Observation(
                robot_id=ROBOT_ID, mission_id=self.step.mission_id, step_id=self.step.step_id,
                kind="entity_absent", subject=object, value={"in": area}, confidence=1.0, source="perception"))
            raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"{object} has no mapped position in {area}")
        visible, state = self._go_and_look(object)
        if not visible:
            self.observations.append(c.Observation(
                robot_id=ROBOT_ID, mission_id=self.step.mission_id, step_id=self.step.step_id,
                kind="entity_absent", subject=object, value={"in": area}, confidence=1.0, source="perception"))
            raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"{object} not seen in {area}")
        self._located(object, state, area)
        return f"found {object} in {area} from the air"


    def _over_room(self, target):
        """movetowards/inspect a room: fly over its waypoint, or nothing to do in the only, waypoint-less room."""
        approach = self.entities[target].get("approach")
        if approach is None:
            if sum(spec.get("kind") == "room" for spec in self.entities.values()) == 1:
                return f"in {target} (the only mapped room)"
            raise _StepEnded(c.REJECTED, "INVALID_ARGS", f"'{target}' has no room waypoint in the map")
        self._airborne()
        self._fly_route(approach[:2], self.cruise, self.flyer.state()["yaw"])
        return f"over {target} at {self.cruise} m"

    # -- VLM-driven control -----------------------------------------------------------------------------
    def _area_of(self, target):
        """The search area for a target: its parent if that is furniture or a room, else the target's room."""
        parent = self.entities[target].get("in")
        return parent if parent in self.entities else None

    def _hover_turn(self, yaw):
        x, y, z = self.flyer.state()["position"]
        self.flyer.goto(x, y, z, yaw)
        self._wait(0.8)  # the yaw loop settles well within this at 30 degree steps

    def _ask(self, question, target):
        """One VLM question about the newest drone frame; logged with simulator truth for scoring only."""
        state = self.flyer.state()
        image = self.flyer.capture()
        if image is None:
            raise _StepEnded(c.BLOCKED, "EXECUTION_ERROR", "no drone camera frame")
        phrase = self.describe(target)
        method = {"visible": self.perceiver.is_visible, "near": self.perceiver.is_near,
                  "where": self.perceiver.where}[question]
        try:
            answer = method(image, phrase, target)
        except OSError as error:
            raise _StepEnded(c.BLOCKED, "COMMS_LOST", f"VLM server unreachable: {error}") from None
        spec = self.entities[target]
        truth = bool(spec.get("present_in_sim", True) and "position" in spec
                     and in_camera_view(state["position"], state["yaw"], spec["position"]))
        value = answer.label if question == "where" else bool(answer.visible)
        record = {"question": question, "entity": target, "phrase": phrase, "answer": value,
                  "confidence": round(answer.confidence, 3), "latency_s": round(answer.latency_s, 3),
                  "truth_visible": truth, "drone_pose": [round(v, 3) for v in state["position"]] + [round(state["yaw"], 3)]}
        self.trace.queries.append(record)
        event = {"question": question, "phrase": phrase, "entity": target, "detail": answer.detail,
                 "latency_s": round(answer.latency_s, 3), "truth_visible": truth}
        event["direction" if question == "where" else question] = value
        self._emit("answer", **event)
        return value, image

    def _vlm_lookout(self, area):
        """Hover point to scan from: here if already inside the area room, else the area's map waypoint."""
        spec = self.entities.get(area) if area else None
        x, y, _ = self.flyer.state()["position"]
        if spec is None or spec.get("kind") == "room":
            approach = (spec or {}).get("approach")
            here_inside = approach is None or (abs(x - approach[0]) < 1.6 and abs(y - approach[1]) < 1.6)
            return (x, y) if here_inside else tuple(approach[:2])
        if "position" not in spec:
            raise _StepEnded(c.REJECTED, "INVALID_ARGS", f"area '{area}' has no position in the drone's map")
        view = self.viewpoint(area, (x, y))  # the furniture's place is map knowledge; the target's is not
        if view is None:
            raise _StepEnded(c.BLOCKED, "PATH_BLOCKED", f"no clear hover viewpoint for {area}")
        return view[:2]

    def _vlm_scan(self, target):
        """Turn in place until the VLM sees the target, then centre it.

        A sighting counts only when the VLM's answers agree: "visible", a location in the frame (not "none")
        and, after centring, "visible" again with the target in the centre. One borderline yes is not enough.
        """
        yaw0 = self.flyer.state()["yaw"]
        for k in range(int(round(2 * math.pi / SCAN_STEP))):
            self._hover_turn(yaw0 + k * SCAN_STEP)
            visible, image = self._ask("visible", target)
            if not visible:
                continue
            side = "none"
            for _ in range(3):
                side, _ = self._ask("where", target)
                if side in ("center", "none"):
                    break
                self._hover_turn(self.flyer.state()["yaw"] + (CENTRE_TURN if side == "left" else -CENTRE_TURN))
            if side != "center":
                continue  # "visible" without a location in the frame: not a sighting
            confirmed, image = self._ask("visible", target)  # second look after centring, before committing
            if confirmed:
                self._save(image, target, True, "spotted")
                return True
        return False

    def _vlm_approach(self, target):
        """Hop toward the centred target until the VLM says it is near. Returns a reason string."""
        lost, previous = 0, None
        for hop in range(MAX_HOPS):
            side, image = self._ask("where", target)
            if side == "center":
                near, image = self._ask("near", target)
                if near:  # "near" counts only with the target centred in the same view
                    self._save(image, target, True, "near")
                    return f"near {target} after {hop} hops (VLM)"
            state = self.flyer.state()
            if side == "none":
                lost += 1
                if lost >= 2 and previous is not None:  # overshot or drifted: step back and confirm there
                    self._fly_to(*previous, "back")
                    seen, image = self._ask("visible", target)
                    if seen:
                        self._save(image, target, True, "closest")
                        return f"at {target}: closest view before it left the frame (VLM)"
                    raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"lost {target} during the approach")
                continue
            lost = 0
            yaw = state["yaw"] + {"left": CENTRE_TURN / 2, "right": -CENTRE_TURN / 2}.get(side, 0.0)
            x, y, z = state["position"]
            nx, ny = x + HOP_M * math.cos(yaw), y + HOP_M * math.sin(yaw)
            nz = max(APPROACH_ALTITUDE_M, z - 0.1)
            if not self._inside_arena(nx, ny, ROTOR_ENVELOPE_M + 0.12) or not self._route_clear((x, y), (nx, ny), nz):
                self._save(image, target, True, "closest")
                return f"at {target}: closest safe hover, still in view (VLM)"
            previous = (x, y, z, yaw)
            self._fly_to(nx, ny, nz, yaw, "approach")
        seen, image = self._ask("visible", target)
        if not seen:
            raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"{target} not in view after the approach")
        self._save(image, target, True, "closest")
        return f"at {target} after {MAX_HOPS} hops, still in view (VLM)"

    def _vlm_find(self, target, area):
        self._airborne()
        x, y = self._vlm_lookout(area)
        self._fly_route((x, y), SCAN_ALTITUDE_M, self.flyer.state()["yaw"])
        if not self._vlm_scan(target):
            self.observations.append(c.Observation(
                robot_id=ROBOT_ID, mission_id=self.step.mission_id, step_id=self.step.step_id,
                kind="entity_absent", subject=target, value={"in": area} if area else {}, confidence=0.5, source="vlm"))
            raise _StepEnded(c.BLOCKED, "OBJECT_NOT_FOUND", f"the VLM did not find {target} in a full turn")
        reason = self._vlm_approach(target)
        state = self.flyer.state()
        value = {"frame": "world", "seen_from": [round(v, 3) for v in state["position"]],
                 "heading": round(state["yaw"], 3)}
        if area:
            value["in"] = area
        self.observations.append(c.Observation(
            robot_id=ROBOT_ID, mission_id=self.step.mission_id, step_id=self.step.step_id,
            kind="entity_located", subject=target, value=value, confidence=0.5, source="vlm"))
        return reason

    def _vlm_movetowards(self, target):
        if self.entities[target].get("kind") == "room":
            return self._over_room(target)
        return self._vlm_find(target, self._area_of(target))

    def _vlm_inspect(self, target):
        if self.entities[target].get("kind") == "room":
            return self._vlm_movetowards(target).replace("over", "inspected", 1)
        return self._vlm_find(target, self._area_of(target)).replace("at ", "inspected ", 1)

    def _vlm_search(self, object, area):  # noqa: A002
        return "found " + self._vlm_find(object, area)


class DroneLink:
    """The flyer interface over the sim host's /drone_1 topics and services (ROS 2, sim time).

    Owns its node and a private executor, so it can run in its own thread next to PuppyPi's node.
    """

    def __init__(self, namespace=ROBOT_ID):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.parameter import Parameter
        from sensor_msgs.msg import Image
        from std_msgs.msg import String
        from std_srvs.srv import Trigger

        self.rclpy, self.PoseStamped, self.Trigger = rclpy, PoseStamped, Trigger
        self.node = rclpy.create_node("edge_drone", namespace=namespace,
                                      parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self._odom = self._image = None
        self._flight, self._safety = None, ""
        self.node.create_subscription(Odometry, "odom", lambda m: setattr(self, "_odom", m), 10)
        self.node.create_subscription(Image, "camera/image_raw", lambda m: setattr(self, "_image", m), 2)
        self.node.create_subscription(String, "flight_state", lambda m: setattr(self, "_flight", m.data), 10)
        self.node.create_subscription(String, "safety", lambda m: setattr(self, "_safety", m.data), 10)
        self._setpoint = self.node.create_publisher(PoseStamped, "cmd_pose", 10)
        self._takeoff = self.node.create_client(Trigger, "takeoff")
        self._land = self.node.create_client(Trigger, "land")

    def spin(self, timeout=0.01):
        self.executor.spin_once(timeout_sec=timeout)

    def now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9

    def wait_ready(self, timeout_s=120.0):
        import time
        deadline = time.monotonic() + timeout_s
        while self.now() <= 0 or self._odom is None or self._flight is None:
            if time.monotonic() > deadline:
                raise RuntimeError("drone_1 not ready: no clock, odom or flight_state from the sim host")
            self.spin(0.05)

    def wait(self, seconds):
        import time
        target, last, last_wall = self.now() + seconds, self.now(), time.monotonic()
        while self.now() < target:
            self.spin(0.005)
            if self.now() > last:
                last, last_wall = self.now(), time.monotonic()
            elif time.monotonic() - last_wall > 30.0:
                raise RuntimeError(f"simulator clock stopped at t={self.now():.2f} s")

    def state(self):
        p, q, t = self._odom.pose.pose.position, self._odom.pose.pose.orientation, self._odom.twist.twist.linear
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return {"position": (p.x, p.y, p.z), "yaw": yaw, "speed": math.sqrt(t.x ** 2 + t.y ** 2 + t.z ** 2),
                "flight": self._flight, "safety": self._safety}

    def _call(self, client, name):
        if not client.wait_for_service(timeout_sec=10.0):
            raise RuntimeError(f"{name} service not available")
        future = client.call_async(self.Trigger.Request())
        self.executor.spin_until_future_complete(future, timeout_sec=10.0)
        if not future.done():
            raise RuntimeError(f"{name} did not answer")
        if not future.result().success:
            raise RuntimeError(future.result().message)
        # Let the new flight state arrive before the caller reads it.
        self.wait(0.3)

    def takeoff(self):
        self._call(self._takeoff, "takeoff")

    def land(self):
        self._call(self._land, "land")

    def goto(self, x, y, z, yaw):
        msg = self.PoseStamped()
        msg.header.frame_id = "world"
        msg.header.stamp = self.node.get_clock().now().to_msg()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = float(x), float(y), float(z)
        msg.pose.orientation.w, msg.pose.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
        self._setpoint.publish(msg)

    def capture(self):
        if self._image is None:
            return None
        from .ros_io import image_to_array
        return image_to_array(self._image)

    def close(self):
        self.executor.remove_node(self.node)
        self.node.destroy_node()
