"""Scoring of the drone's steps against simulator truth (the scorer, never the agent).

Inputs: the drone's events (robot_id "drone_1") and its true 3-D track [(t, x, y, z, yaw)] from the
run's rosbag (/drone_1/odom: the generic simulation airframe has no estimator, so its odometry is
the simulator state). Same outcome rules as the PuppyPi (metrics.outcome_label):

    search                  true success if the object is present in the simulator
    movetowards / inspect   true success if, at the end of the step, the target is within ARRIVAL_M
                            (horizontal) and inside the drone camera's frustum
"""
import math

from .drone_executor import ROBOT_ID, in_camera_view
from .metrics import (ARRIVAL_M, NAV_ACTIONS, add_confusion, confusion, episodes, outcome_label,
                      parse_instruction, step_windows, summarize_latency)


def _at(track, t):
    """Last track sample at or before t (else the first)."""
    best = track[0] if track else None
    for sample in track:
        if sample[0] > t:
            break
        best = sample
    return best


def _target(world, name):
    spec = world.get("entities", {}).get(name)
    if not spec or "position" not in spec or not spec.get("present_in_sim", True):
        return None
    p = list(spec["position"]) + [0.0] * (3 - len(spec["position"]))
    return tuple(p[:3])


def score_drone_step(world, events, revision, step_id, t0, t1, end, track, safety):
    action, target = parse_instruction(end.get("instruction"))
    own = [e for e in events if e.get("plan_revision", 0) == revision and e["step_id"] == step_id]
    answers = [e for e in own if e["event"] == "answer"]
    spec = world.get("entities", {}).get(target, {}) if target else {}
    target_pos = _target(world, target) if target else None
    target_present = None if "position" not in spec else target_pos is not None
    end_pose = _at(track, t1) if track else None
    distance = in_view = None
    if end_pose and target_pos:
        distance = math.hypot(target_pos[0] - end_pose[1], target_pos[1] - end_pose[2])
        in_view = in_camera_view(end_pose[1:4], end_pose[4], target_pos)
    arrived = bool(distance is not None and distance <= ARRIVAL_M and in_view)
    part = [s for s in track if t0 <= s[0] <= t1]
    path = sum(math.dist(a[1:4], b[1:4]) for a, b in zip(part, part[1:]))
    pairs = [(bool(a["visible"]), bool(a["truth_visible"])) for a in answers
             if "visible" in a and "truth_visible" in a and a.get("entity") == target]
    return {
        "robot_id": ROBOT_ID, "revision": revision, "step_id": step_id, "action": action, "target": target,
        "status": end.get("status"), "reason_code": end.get("reason_code") or "",
        "outcome": outcome_label(action, end.get("status"), end.get("reason_code"), target_present, arrived),
        "target_present": target_present, "sim_s": round(t1 - t0, 2), "wall_s": end.get("wall_seconds"),
        "flight": {
            "path_length_m": round(path, 3) if part else None,
            "goals": sum(e["event"] == "flight" for e in own),
            "end_altitude_m": round(end_pose[3], 3) if end_pose else None,
            "end_target_distance_m": round(distance, 3) if distance is not None else None,
            "end_target_in_view": in_view,
            "safety_events": episodes(bool(s[1]) for s in safety if t0 <= s[0] <= t1),
        },
        "perception": {
            "queries": len(answers),
            **{f"latency_{k}": v for k, v in summarize_latency(
                [a["latency_s"] for a in answers if a.get("latency_s") is not None]).items()},
            "visible_vs_truth": confusion(pairs),
        },
    }


def score_drone(world, events, track, safety=()):
    """{"mission": ..., "steps": [...]} for the drone's steps, or None if the drone ran no step."""
    own = [e for e in events if e.get("robot_id") == ROBOT_ID]
    windows = step_windows(own)
    if not windows:
        return None
    steps = [score_drone_step(world, own, rev, sid, t0, t1, end, track, list(safety))
             for rev, sid, t0, t1, end in windows]
    outcomes, vis = {}, {}
    for s in steps:
        if s["outcome"]:
            outcomes[s["outcome"]] = outcomes.get(s["outcome"], 0) + 1
        vis = add_confusion(vis, s["perception"]["visible_vs_truth"])
    judged = [s for s in steps if s["outcome"] in ("true_success", "false_success", "true_failure", "false_failure")]
    return {"mission": {
        "steps": len(steps), "outcomes": outcomes, "truth": bool(track),
        "correct_outcome_rate": (round(sum(s["outcome"].startswith("true") for s in judged) / len(judged), 3)
                                 if judged else None),
        "sim_s": round(sum(s["sim_s"] for s in steps), 2),
        "path_length_m": round(sum(s["flight"]["path_length_m"] or 0 for s in steps), 3),
        "safety_events": sum(s["flight"]["safety_events"] for s in steps),
        "visible_vs_truth": vis,
    }, "steps": steps}


__all__ = ["score_drone", "score_drone_step", "NAV_ACTIONS"]
