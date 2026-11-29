import math

import pytest

from puppy_agent import metrics

WORLD = {"entities": {
    "table": {"kind": "surface", "position": [2.0, 0.0, 0.2], "approach": [1.4, 0.0, 0.0]},
    "key": {"kind": "object", "position": [-3.0, 0.0, 0.0], "present_in_sim": False},
    "lounge": {"kind": "room", "approach": [0.0, 0.0, 0.0]},
}}


def straight_track(x0, x1, t0, t1, n=11, yaw=0.0):
    return [(t0 + (t1 - t0) * i / (n - 1), x0 + (x1 - x0) * i / (n - 1), 0.0, yaw) for i in range(n)]


def step(step_id, instruction, t0, t1, status, reason_code="", revision=0, extra=()):
    return ([{"sim_t": t0, "plan_revision": revision, "step_id": step_id, "event": "step_start",
              "instruction": instruction}, *extra,
             {"sim_t": t1, "plan_revision": revision, "step_id": step_id, "event": "step_end",
              "instruction": instruction, "status": status, "reason_code": reason_code,
              "sim_seconds": t1 - t0, "wall_seconds": 2 * (t1 - t0)}])


def answer(t, entity, visible, latency=0.5, step_id="S1"):
    return {"sim_t": t, "plan_revision": 0, "step_id": step_id, "event": "answer", "question": "analyze",
            "entity": entity, "visible": visible, "latency_s": latency}


def test_instruction_parsing():
    assert metrics.parse_instruction("[movetowards] table") == ("movetowards", "table")
    assert metrics.parse_instruction("[search] key in lounge") == ("search", "key")
    assert metrics.parse_instruction("") == (None, None)


def test_field_of_view_and_range():
    assert metrics.in_view((0, 0.0, 0.0, 0.0), (2.0, 0.0))
    assert not metrics.in_view((0, 0.0, 0.0, math.pi), (2.0, 0.0))  # behind the camera
    assert not metrics.in_view((0, 0.0, 0.0, 0.0), (2.0, 2.5))  # outside the ~82 deg field of view
    assert not metrics.in_view((0, 0.0, 0.0, 0.0), (9.0, 0.0))  # out of range


def test_correct_arrival_path_length_and_approach_error():
    events = step("S1", "[movetowards] table", 0.0, 10.0, "SUCCEEDED",
                  extra=[{"sim_t": 1.0, "plan_revision": 0, "step_id": "S1", "event": "command", "motion": "go_to"},
                         {"sim_t": 2.0, "plan_revision": 0, "step_id": "S1", "event": "navigate"}])
    result = metrics.score(WORLD, events, straight_track(0.0, 1.5, 0.0, 10.0))
    s = result["steps"][0]
    assert s["outcome"] == "true_success"
    assert s["navigation"]["path_length_m"] == pytest.approx(1.5)
    assert s["navigation"]["end_target_distance_m"] == pytest.approx(0.5, abs=1e-3)
    assert s["navigation"]["approach_error_m"] == pytest.approx(0.1, abs=1e-3)
    assert s["navigation"]["goals"] == 2  # live-mode commands and map-mode navigate goals
    assert result["mission"]["correct_outcome_rate"] == 1.0


def test_success_far_from_or_facing_away_from_target_is_false():
    events = step("S1", "[movetowards] table", 0.0, 5.0, "SUCCEEDED")
    far = metrics.score(WORLD, events, straight_track(-2.0, -1.0, 0.0, 5.0))
    away = metrics.score(WORLD, events, straight_track(1.5, 1.5, 0.0, 5.0, yaw=math.pi))
    assert far["steps"][0]["outcome"] == "false_success"
    assert away["steps"][0]["outcome"] == "false_success"


def test_not_found_is_correct_only_when_the_object_is_absent():
    absent = metrics.score(WORLD, step("S1", "[search] key in lounge", 0, 5, "BLOCKED", "OBJECT_NOT_FOUND"), [])
    present = metrics.score(WORLD, step("S1", "[search] table in lounge", 0, 5, "BLOCKED", "OBJECT_NOT_FOUND"), [])
    assert absent["steps"][0]["outcome"] == "true_failure"
    assert present["steps"][0]["outcome"] == "false_failure"
    blocked = metrics.score(WORLD, step("S1", "[movetowards] table", 0, 5, "BLOCKED", "PATH_BLOCKED"), [])
    assert blocked["steps"][0]["outcome"] == "failure"
    assert blocked["mission"]["correct_outcome_rate"] is None


def test_vlm_visibility_against_truth():
    track = straight_track(0.0, 0.0, 0.0, 10.0)  # standing at the origin facing the table
    answers = [answer(1.0, "table", True), answer(2.0, "table", False), answer(3.0, "lounge", True)]
    s = metrics.score(WORLD, step("S1", "[movetowards] table", 0, 10, "SUCCEEDED", extra=answers), track)
    vis = s["steps"][0]["perception"]["visible_vs_truth"]
    assert (vis["tp"], vis["fn"], vis["fp"], vis["tn"]) == (1, 1, 0, 0)  # room answers are not judged
    assert vis["recall"] == 0.5 and vis["precision"] == 1.0
    assert s["steps"][0]["perception"]["queries"] == 3
    assert s["mission"]["latency_median_s"] == 0.5


def test_safety_close_calls_and_recoveries_are_counted_per_step():
    events = step("S1", "[movetowards] table", 0, 5, "SUCCEEDED") + step("S2", "[movetowards] table", 5, 10, "SUCCEEDED")
    scans = [(1, 0.5), (2, 0.1), (3, 0.12), (4, 0.5), (6, 0.1), (7, 0.6)]
    safety = [(1, ""), (2, "tilt"), (3, "tilt"), (4, ""), (8, "")]
    recoveries = [(7.5, "Spin")]
    result = metrics.score(WORLD, events, [], scans, safety, recoveries)
    s1, s2 = (s["navigation"] for s in result["steps"])
    assert (s1["close_calls"], s1["safety_events"], s1["nav2_recoveries"], s1["min_scan_range_m"]) == (1, 1, 0, 0.1)
    assert (s2["close_calls"], s2["safety_events"], s2["nav2_recoveries"]) == (1, 0, 1)
    assert result["mission"]["close_calls"] == 2 and result["mission"]["nav2_recoveries"] == 1


def test_revisions_are_scored_separately():
    events = (step("S1", "[search] key in lounge", 0, 5, "BLOCKED", "OBJECT_NOT_FOUND")
              + step("S1", "[movetowards] table", 6, 9, "SUCCEEDED", revision=1))
    result = metrics.score(WORLD, events, straight_track(0.0, 1.5, 0.0, 9.0))
    assert [(s["revision"], s["step_id"]) for s in result["steps"]] == [(0, "S1"), (1, "S1")]
    assert result["mission"]["revisions"] == 2
    assert result["mission"]["statuses"] == {"BLOCKED": 1, "SUCCEEDED": 1}


def test_landmark_error_in_the_world_frame_for_both_map_modes():
    world = {**WORLD, "robot": {"start": [1.0, 0.0, 90.0]}}
    event = {"sim_t": 1.0, "plan_revision": 0, "step_id": "S1", "event": "landmark", "entity": "table",
             "kind": "arrival", "position": [0.0, -1.0]}
    # oracle world map: map == world, so (0, -1) is 2.24 m from the table at (2, 0)
    oracle = metrics.score(world, [event], [], meta={"map": "world"})
    assert oracle["landmarks"][0]["error_m"] == pytest.approx(math.hypot(2.0, 1.0), abs=1e-3)
    # SLAM map: origin at the spawn pose (1, 0) facing +y, so map (0, -1) is world (2, 0): exact
    slam = metrics.score(world, [event], [], meta={"map": "slam"})
    assert slam["landmarks"][0]["error_m"] == pytest.approx(0.0, abs=1e-3)
    assert slam["mission"]["landmarks"] == 1 and slam["mission"]["landmark_error_mean_m"] == 0.0


def test_slam_pose_error_uses_the_spawn_pose_as_map_origin():
    world = {"robot": {"start": [1.0, 1.0, 0.0]}, "entities": {}}
    track = [(0.0, 1.0, 1.0, 0.0), (1.0, 2.0, 1.0, 0.0)]
    estimates = [(0.0, 0.0, 0.0), (1.0, 1.1, 0.0)]  # 0.1 m ahead of the truth at t=1
    errors = metrics.pose_errors(world, estimates, track, "slam")
    assert errors["pose_error_final_m"] == pytest.approx(0.1) and errors["pose_error_max_m"] == pytest.approx(0.1)


def test_map_quality_against_the_true_raster():
    import numpy as np
    from puppy_agent.explorer import Grid
    world = {"robot": {"start": [0.0, 0.0, 0.0]}, "room": {"size": [2.0, 2.0]}, "entities": {}}
    res = 0.1
    cells = np.full((30, 30), -1, dtype=np.int16)  # robot map: origin (-1.5, -1.5), 3 x 3 m
    cells[5:25, 5:15] = 0  # the left half of the room mapped as free
    grid = Grid(cells, res, -1.5, -1.5)
    q = metrics.map_quality(world, grid, "world")
    assert 0.4 < q["explored_free_fraction"] < 0.6
    assert q["map_agreement"] > 0.9
    cells[5:25, 15:25] = 0
    assert metrics.map_quality(world, Grid(cells, res, -1.5, -1.5), "world")["explored_free_fraction"] > 0.9
