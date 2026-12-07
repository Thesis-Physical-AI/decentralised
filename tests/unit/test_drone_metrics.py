"""Drone steps are scored against the simulator's drone track (the agent never reads it)."""
import math

from puppy_agent.drone_metrics import score_drone

WORLD = {"entities": {"living_room": {"kind": "room"},
                      "crate": {"kind": "container", "position": [-1.2, -1.1, 0.125]},
                      "key": {"kind": "object", "position": [1.0, 1.0, 0.05], "present_in_sim": False}}}


def events(action, target, status="SUCCEEDED", reason_code=""):
    instruction = f"[{action}] {target}" if action != "search" else f"[search] {target} in living_room"
    return [{"sim_t": 1.0, "step_id": "S1", "robot_id": "drone_1", "event": "step_start", "instruction": instruction},
            {"sim_t": 2.0, "step_id": "S1", "robot_id": "drone_1", "event": "answer", "entity": target,
             "visible": True, "truth_visible": False, "latency_s": 0.1},
            {"sim_t": 9.0, "step_id": "S1", "robot_id": "drone_1", "event": "step_end", "instruction": instruction,
             "status": status, "reason_code": reason_code, "wall_seconds": 30.0},
            {"sim_t": 3.0, "step_id": "S1", "event": "step_start", "instruction": "[search] crate in living_room"}]


def facing(x, y, z, target):
    return math.atan2(target[1] - y, target[0] - x)


def test_inspect_near_and_facing_the_target_is_a_true_success():
    yaw = facing(-0.4, -0.6, 0.4, (-1.2, -1.1))
    track = [(0.0, 1.2, 0.0, 0.1, 0.0), (9.0, -0.4, -0.6, 0.4, yaw)]
    result = score_drone(WORLD, events("inspect", "crate"), track)
    step = result["steps"][0]
    assert step["outcome"] == "true_success" and step["flight"]["end_target_in_view"]
    assert step["perception"]["visible_vs_truth"]["fp"] == 1  # truth_visible is what the drone was scored on
    assert result["mission"]["steps"] == 1  # the PuppyPi's events are not the drone's


def test_inspect_facing_away_is_a_false_success():
    yaw = facing(-0.4, -0.6, 0.4, (-1.2, -1.1)) + math.pi
    track = [(9.0, -0.4, -0.6, 0.4, yaw)]
    assert score_drone(WORLD, events("inspect", "crate"), track)["steps"][0]["outcome"] == "false_success"


def test_search_success_for_an_absent_object_is_a_false_success_and_not_found_a_true_failure():
    track = [(9.0, 0.0, 0.0, 0.4, 0.0)]
    assert score_drone(WORLD, events("search", "key"), track)["steps"][0]["outcome"] == "false_success"
    failed = events("search", "key", status="BLOCKED", reason_code="OBJECT_NOT_FOUND")
    assert score_drone(WORLD, failed, track)["steps"][0]["outcome"] == "true_failure"


def test_no_drone_steps_scores_nothing():
    assert score_drone(WORLD, [e for e in events("inspect", "crate") if "robot_id" not in e], []) is None
