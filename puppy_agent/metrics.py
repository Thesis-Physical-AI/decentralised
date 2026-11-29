"""Run scoring: per-step and per-mission metrics from a finished run (score_run.py reads the files).

This is the *scorer*, not the agent. It may read simulator truth (the world file and the simulator's
ground-truth pose track); the agent never does. Inputs:

    events      the agent's events.jsonl (its own decisions, answers, commands, step_start/step_end)
    world       the world file the simulator built (entity positions, present_in_sim)
    track       [(t, x, y, yaw)] world-frame ground-truth pose of base_link, sim time
    scans       [(t, min_range_m)] closest lidar return per scan (optional)
    safety      [(t, text)] the robot's safety topic, "" while safe (optional)
    recoveries  [(t, name)] Nav2 behaviour-tree recovery nodes that started (optional)

Visibility truth is geometric: the target is present in the simulator, inside the camera's horizontal
field of view and within VIEW_RANGE_M. Occlusion is not modelled, so "truth in view" is an upper bound.
"""
import bisect
import math
import re
import statistics

CAMERA_HFOV = 2 * math.atan(20.955 / (2 * 12.0))  # same camera as edge_agent.py / sim/puppy_sim.py
CAMERA_OFFSET_X = 0.10
VIEW_RANGE_M = 4.0
ARRIVAL_M = 1.0  # a movetowards/inspect success is correct if the target is in view and this close
CLOSE_CALL_M = 0.15  # lidar return nearer than the robot radius: likely contact
NAV_ACTIONS = ("movetowards", "inspect")


# -- helpers ------------------------------------------------------------------------------------------
def parse_instruction(instruction):
    """'[movetowards] table' -> ('movetowards', 'table'); '[search] key in lounge' -> ('search', 'key')."""
    m = re.match(r"\[(\w+)\]\s*(\S+)?", instruction or "")
    return (m.group(1), m.group(2)) if m else (None, None)


def pose_at(track, t):
    """Nearest ground-truth sample to sim time t, or None."""
    if not track:
        return None
    times = [p[0] for p in track]
    i = bisect.bisect_left(times, t)
    candidates = [j for j in (i - 1, i) if 0 <= j < len(track)]
    return min((track[j] for j in candidates), key=lambda p: abs(p[0] - t))


def window(samples, t0, t1):
    return [s for s in samples if t0 <= s[0] <= t1]


def path_length(track):
    return sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(track, track[1:]))


def episodes(flags):
    """Number of False->True transitions in a sequence of booleans."""
    count, prev = 0, False
    for flag in flags:
        count += flag and not prev
        prev = flag
    return count


def target_position(world, name):
    """(x, y) of an entity the simulator actually built, else None."""
    spec = world.get("entities", {}).get(name)
    if not spec or "position" not in spec or not spec.get("present_in_sim", True):
        return None
    return tuple(spec["position"][:2])


def in_view(pose, target):
    """Is target inside the camera's horizontal field of view and range (no occlusion check)?"""
    if pose is None or target is None:
        return False
    _, x, y, yaw = pose
    cx, cy = x + CAMERA_OFFSET_X * math.cos(yaw), y + CAMERA_OFFSET_X * math.sin(yaw)
    dx, dy = target[0] - cx, target[1] - cy
    bearing = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
    return math.hypot(dx, dy) <= VIEW_RANGE_M and abs(bearing) <= CAMERA_HFOV / 2


def summarize_latency(values):
    if not values:
        return {"median_s": None, "p95_s": None}
    ordered = sorted(values)
    return {"median_s": round(statistics.median(ordered), 3),
            "p95_s": round(ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)], 3)}


def confusion(pairs):
    """pairs of (said_visible, truth_in_view) -> counts plus precision and recall."""
    c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for said, truth in pairs:
        c[("t" if said == truth else "f") + ("p" if said else "n")] += 1
    c["precision"] = round(c["tp"] / (c["tp"] + c["fp"]), 3) if c["tp"] + c["fp"] else None
    c["recall"] = round(c["tp"] / (c["tp"] + c["fn"]), 3) if c["tp"] + c["fn"] else None
    return c


def add_confusion(a, b):
    out = {k: a.get(k, 0) + b.get(k, 0) for k in ("tp", "fp", "fn", "tn")}
    return confusion([(True, True)] * out["tp"] + [(True, False)] * out["fp"]
                     + [(False, True)] * out["fn"] + [(False, False)] * out["tn"])


# -- steps --------------------------------------------------------------------------------------------
def step_windows(events):
    """[(revision, step_id, t_start, t_end, end_event)] from step_start/step_end events."""
    starts, out = {}, []
    for e in events:
        key = (e.get("plan_revision", 0), e["step_id"])
        if e["event"] == "step_start":
            starts[key] = e["sim_t"]
        elif e["event"] == "step_end":
            t1 = e["sim_t"]
            out.append((key[0], key[1], starts.pop(key, t1 - e.get("sim_seconds", 0.0)), t1, e))
    return out


def outcome_label(action, status, reason_code, target_present, arrived_correctly):
    """true/false success/failure of a step against simulator truth (None if not judgeable)."""
    if status == "SUCCEEDED":
        if action in NAV_ACTIONS:
            ok = arrived_correctly
        elif action == "search":
            ok = target_present
        else:
            return None
        return "true_success" if ok else "false_success"
    if reason_code == "OBJECT_NOT_FOUND" and target_present is not None:
        return "false_failure" if target_present else "true_failure"
    return "failure"  # blocked/timed out for another reason (path, safety, budget)


def score_step(world, events, revision, step_id, t0, t1, end, track, scans, safety, recoveries):
    action, target = parse_instruction(end.get("instruction"))
    own = [e for e in events if e.get("plan_revision", 0) == revision and e["step_id"] == step_id
           and t0 <= e["sim_t"] <= t1]
    answers = [e for e in own if e["event"] == "answer"]
    commands = [e for e in own if e["event"] == "command"]
    target_pos = target_position(world, target) if target else None
    spec = world.get("entities", {}).get(target, {}) if target else {}
    target_present = None if "position" not in spec else target_pos is not None

    part = window(track, t0, t1)
    end_pose = pose_at(track, t1)
    distance = (math.hypot(target_pos[0] - end_pose[1], target_pos[1] - end_pose[2])
                if target_pos and end_pose else None)
    arrived = bool(distance is not None and distance <= ARRIVAL_M and in_view(end_pose, target_pos))
    approach = spec.get("approach")
    approach_error = (math.hypot(approach[0] - end_pose[1], approach[1] - end_pose[2])
                      if approach and end_pose and action in NAV_ACTIONS else None)

    pairs = []
    for a in answers:
        if "visible" in a and a.get("entity") == target and target_present is not None:
            pairs.append((bool(a["visible"]), in_view(pose_at(track, a["sim_t"]), target_pos)))
    scan_part = window(scans or [], t0, t1)
    safety_part = window(safety or [], t0, t1)
    feed = next((e for e in reversed(own) if e["event"] == "feed"), None)
    return {
        "revision": revision, "step_id": step_id, "action": action, "target": target,
        "status": end.get("status"), "reason_code": end.get("reason_code") or "",
        "outcome": outcome_label(action, end.get("status"), end.get("reason_code"), target_present, arrived),
        "target_present": target_present,
        "sim_s": round(t1 - t0, 2), "wall_s": end.get("wall_seconds"),
        "navigation": {
            "path_length_m": round(path_length(part), 3) if part else None,
            "goals": sum(c["motion"] == "go_to" for c in commands) + sum(e["event"] == "navigate" for e in own),
            "spins": sum(c["motion"] == "spin" for c in commands),
            "back_ups": sum(c["motion"] == "back_up" for c in commands),
            "rejected_decisions": sum(e["event"] == "rejected" for e in own),
            "nav2_recoveries": len(window(recoveries or [], t0, t1)),
            "min_scan_range_m": round(min(s[1] for s in scan_part), 3) if scan_part else None,
            "close_calls": episodes(s[1] < CLOSE_CALL_M for s in scan_part),
            "safety_events": episodes(bool(s[1]) for s in safety_part),
            "end_target_distance_m": round(distance, 3) if distance is not None else None,
            "end_target_in_view": in_view(end_pose, target_pos) if target_pos else None,
            "approach_error_m": round(approach_error, 3) if approach_error is not None else None,
        },
        "perception": {
            "queries": len(answers),
            **{f"latency_{k}": v for k, v in summarize_latency([a["latency_s"] for a in answers
                                                               if a.get("latency_s") is not None]).items()},
            "late_frames": feed.get("late") if feed else None,
            "analysis_hz": feed.get("analysis_hz") if feed else None,
            "visible_vs_truth": confusion(pairs),
        },
    }


# -- mission ------------------------------------------------------------------------------------------
def score(world, events, track, scans=None, safety=None, recoveries=None, meta=None):
    steps = [score_step(world, events, rev, sid, t0, t1, end, track, scans, safety, recoveries)
             for rev, sid, t0, t1, end in step_windows(events)]
    statuses, outcomes = {}, {}
    for s in steps:
        statuses[s["status"]] = statuses.get(s["status"], 0) + 1
        if s["outcome"]:
            outcomes[s["outcome"]] = outcomes.get(s["outcome"], 0) + 1
    vis = {}
    for s in steps:
        vis = add_confusion(vis, s["perception"]["visible_vs_truth"])
    nav = [s["navigation"] for s in steps]
    latencies = [e["latency_s"] for e in events if e["event"] == "answer" and e.get("latency_s") is not None]
    ranges = [n["min_scan_range_m"] for n in nav if n["min_scan_range_m"] is not None]
    judged = [s for s in steps if s["outcome"] in ("true_success", "false_success", "true_failure", "false_failure")]
    mission = {
        "steps": len(steps), "revisions": len({s["revision"] for s in steps}),
        "statuses": statuses, "outcomes": outcomes,
        "correct_outcome_rate": (round(sum(s["outcome"].startswith("true") for s in judged) / len(judged), 3)
                                 if judged else None),
        "sim_s": round(sum(s["sim_s"] for s in steps), 2),
        "wall_s": round(sum(s["wall_s"] or 0 for s in steps), 2),
        "path_length_m": round(sum(n["path_length_m"] or 0 for n in nav), 3),
        "nav_goals": sum(n["goals"] for n in nav), "nav2_recoveries": sum(n["nav2_recoveries"] for n in nav),
        "close_calls": sum(n["close_calls"] for n in nav), "safety_events": sum(n["safety_events"] for n in nav),
        "min_scan_range_m": min(ranges) if ranges else None,
        "perception_queries": len(latencies),
        **{f"latency_{k}": v for k, v in summarize_latency(latencies).items()},
        "visible_vs_truth": vis,
    }
    return {"meta": dict(meta or {}), "mission": mission, "steps": steps,
            "notes": ["visibility truth ignores occlusion (field of view and range only)",
                      "scores read simulator truth; the agent never does"]}
