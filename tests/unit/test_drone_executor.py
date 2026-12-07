import json
import math
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import pytest

from puppy_agent import contracts as c
from puppy_agent.drone_executor import DroneExecutor, in_camera_view

WORLD = json.loads((Path(__file__).resolve().parents[2] / "sim/worlds/puppy_drone.json").read_text())


class FakeFlyer:
    """Point-mass drone: flies toward its setpoint at 0.5 m/s; takeoff/land like sim/drone_sim.py."""

    def __init__(self, start=(-0.8, 0.9, 0.13)):
        self.t, self.p, self.target, self.yaw = 0.0, list(start), list(start), 0.0
        self.flight, self.speed, self.landed_z = "LANDED", 0.0, start[2]
        self.setpoints = []

    def now(self):
        return self.t

    def state(self):
        return {"position": tuple(self.p), "yaw": self.yaw, "speed": self.speed, "flight": self.flight, "safety": ""}

    def takeoff(self):
        if self.flight != "LANDED":
            raise RuntimeError("already armed")
        self.flight, self.target = "FLYING", [self.p[0], self.p[1], 1.0]

    def land(self):
        self.flight, self.target = "LANDING", [self.p[0], self.p[1], self.landed_z]

    def goto(self, x, y, z, yaw):
        assert self.flight == "FLYING"
        self.target, self.yaw = [x, y, z], yaw
        self.setpoints.append((x, y, z))

    def wait(self, seconds):
        steps = max(1, round(seconds / 0.05))
        for _ in range(steps):
            d = [b - a for a, b in zip(self.p, self.target)]
            dist = math.sqrt(sum(v * v for v in d))
            move = min(dist, 0.5 * 0.05)
            self.p = [a + v / dist * move for a, v in zip(self.p, d)] if dist > 1e-9 else self.p
            self.speed = move / 0.05 if dist > 0.02 else 0.0
            self.t += 0.05
        if self.flight == "LANDING" and abs(self.p[2] - self.landed_z) < 0.01:
            self.flight = "LANDED"

    def capture(self):
        return None


def step(action, args, step_id="D1", timeout=120):
    return c.StepAssignment(mission_id="M", plan_revision=0, step_id=step_id, task_id="T", robot_id="drone_1",
                            action=action, args=args, instruction=f"[{action}] {args}", timeout_s=timeout)


def test_inspect_crate_takes_off_faces_it_and_reports_ground_truth():
    flyer = FakeFlyer()
    drone = DroneExecutor(flyer, WORLD)
    result = drone.execute(step("inspect", {"target": "crate"}), "drone_1")
    assert result.status == c.SUCCEEDED, result.reason
    x, y, z = flyer.p
    crate = WORLD["entities"]["crate"]["position"]
    assert in_camera_view((x, y, z), flyer.yaw, crate)
    assert 0.6 < math.dist((x, y), crate[:2]) < 1.4
    assert result.observations[0]["subject"] == "crate"
    assert result.observations[0]["source"] == "perception"  # contract labels; oracle noted in meta
    assert drone.finish() == "returned and landed"
    assert flyer.flight == "LANDED" and math.dist(flyer.p[:2], (-0.8, 0.9)) < 0.11


def test_absent_object_is_not_found():
    world = json.loads(json.dumps(WORLD))
    world["entities"]["apple"]["present_in_sim"] = False
    result = DroneExecutor(FakeFlyer(), world).execute(step("search", {"object": "apple", "area": "table"}), "drone_1")
    assert (result.status, result.reason_code) == (c.BLOCKED, "OBJECT_NOT_FOUND")
    assert result.observations[0]["kind"] == "entity_absent"


def test_tall_wall_on_the_route_is_refused_not_flown():
    world = json.loads(json.dumps(WORLD))
    world["room"]["wall_height"] = 1.6
    world["room"]["interior_walls"] = [{"center": [0.0, 0.0], "size": [0.12, 4.0]}]
    flyer = FakeFlyer()
    result = DroneExecutor(flyer, world).execute(step("inspect", {"target": "table"}), "drone_1")
    assert (result.status, result.reason_code) == (c.BLOCKED, "PATH_BLOCKED")
    assert all(x < 0 for x, _, _ in flyer.setpoints)  # never crossed the wall


def test_unsupported_action_and_budget():
    flyer = FakeFlyer()
    drone = DroneExecutor(flyer, WORLD)
    assert drone.execute(step("grab", {"object": "apple"}), "drone_1").reason_code == "UNKNOWN_ACTION"
    slow = drone.execute(step("inspect", {"target": "table"}, timeout=2), "drone_1")
    assert (slow.status, slow.reason_code) == (c.TIMED_OUT, "TIMEOUT")


class CameraVlm:
    """Stands in for the VLM: answers from what the drone camera would actually see (pose of the flyer)."""

    def __init__(self, flyer, world, near_m=0.95):
        self.flyer, self.world, self.near_m = flyer, world, near_m
        self.questions = []

    def _view(self, entity):
        spec = self.world["entities"][entity]
        x, y, z = self.flyer.p
        tx, ty, tz = spec["position"]
        seen = spec.get("present_in_sim", True) and in_camera_view((x, y, z), self.flyer.yaw, (tx, ty, tz))
        bearing = math.remainder(math.atan2(ty - y, tx - x) - self.flyer.yaw, 2 * math.pi)
        return seen, bearing, math.hypot(tx - x, ty - y)

    def is_visible(self, image, phrase, entity):
        self.questions.append(("visible", phrase))
        return SimpleNamespace(visible=self._view(entity)[0], confidence=0.9, latency_s=0.5, detail="")

    def is_near(self, image, phrase, entity):
        seen, _, distance = self._view(entity)
        return SimpleNamespace(visible=seen and distance < self.near_m, confidence=0.9, latency_s=0.5, detail="")

    def where(self, image, phrase, entity):
        seen, bearing, _ = self._view(entity)
        label = "none" if not seen else "left" if bearing > 0.2 else "right" if bearing < -0.2 else "center"
        return SimpleNamespace(label=label, confidence=0.9, latency_s=0.5, detail="")


class CameraFlyer(FakeFlyer):
    def capture(self):
        return np.zeros((240, 320, 3), dtype=np.uint8)


def test_vlm_drone_finds_the_crate_by_scanning_and_approaching():
    flyer = CameraFlyer(start=(1.2, 0.0, 0.13))
    vlm = CameraVlm(flyer, WORLD)
    drone = DroneExecutor(flyer, WORLD, perceiver=vlm)
    result = drone.execute(step("search", {"object": "crate", "area": "living_room"}), "drone_1")
    assert result.status == c.SUCCEEDED, result.reason
    crate = WORLD["entities"]["crate"]["position"]
    assert math.dist(flyer.p[:2], crate[:2]) < 1.3  # it closed in from 2.6 m away
    assert ("visible", "a blue box") in vlm.questions
    [obs] = result.observations
    assert (obs["subject"], obs["source"], obs["value"]["in"]) == ("crate", "vlm", "living_room")
    assert all("truth_visible" in q for q in drone.trace.queries)
    # Only area waypoints steer it: no setpoint was the crate's precomputed map viewpoint.
    assert drone.viewpoint("crate", (1.2, 0.0))[:2] not in [s[:2] for s in flyer.setpoints]


def test_vlm_drone_reports_not_found_when_the_vlm_never_sees_it():
    world = json.loads(json.dumps(WORLD))
    world["entities"]["apple"]["present_in_sim"] = False
    flyer = CameraFlyer()
    result = DroneExecutor(flyer, world, perceiver=CameraVlm(flyer, world)).execute(
        step("search", {"object": "apple", "area": "table"}), "drone_1")
    assert (result.status, result.reason_code) == (c.BLOCKED, "OBJECT_NOT_FOUND")
    assert result.observations[0]["kind"] == "entity_absent"


def test_borderline_yes_without_a_location_is_not_a_sighting():
    class YesButNowhere(CameraVlm):  # the live false positive: visible p=0.50, where=none
        def is_visible(self, image, phrase, entity):
            return SimpleNamespace(visible=True, confidence=0.5, latency_s=0.1, detail="")

        def where(self, image, phrase, entity):
            return SimpleNamespace(label="none", confidence=0.7, latency_s=0.1, detail="")

    flyer = CameraFlyer(start=(1.2, 0.0, 0.13))
    result = DroneExecutor(flyer, WORLD, perceiver=YesButNowhere(flyer, WORLD)).execute(
        step("search", {"object": "apple", "area": "living_room"}), "drone_1")
    assert (result.status, result.reason_code) == (c.BLOCKED, "OBJECT_NOT_FOUND")


def test_vlm_drone_sees_a_nearby_low_object_from_scan_altitude():
    flyer = CameraFlyer(start=(1.2, 0.0, 0.13))  # the dashboard spawn: the apple is 0.8 m away, low on the table
    vlm = CameraVlm(flyer, WORLD)
    result = DroneExecutor(flyer, WORLD, perceiver=vlm).execute(
        step("search", {"object": "apple", "area": "living_room"}), "drone_1")
    assert result.status == c.SUCCEEDED, result.reason


@pytest.mark.parametrize("vlm", [False, True])
def test_moving_to_the_only_room_needs_no_waypoint(vlm):
    flyer = CameraFlyer()
    drone = DroneExecutor(flyer, WORLD, perceiver=CameraVlm(flyer, WORLD) if vlm else None)
    result = drone.execute(step("movetowards", {"target": "living_room"}), "drone_1")
    assert result.status == c.SUCCEEDED, result.reason
    assert flyer.flight == "LANDED"  # nothing to fly for
