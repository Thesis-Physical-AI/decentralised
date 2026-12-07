"""Score a finished edge run: writes <run>/metrics.json (see puppy_agent/metrics.py).

    python3 score_run.py --run outputs/edge_run --world sim/worlds/one_room.json

Reads the agent's events.jsonl and, when present, the run's rosbag (ground-truth pose, scan, safety,
Nav2 behaviour-tree log). This is the scorer: it may read simulator truth, the agent never does.
run_edge.sh calls it after the agent exits. Needs a sourced ROS 2 for the bag (without one, or
without a bag, only the event-based metrics are filled in).
"""
import argparse
import json
import math
import sys
from pathlib import Path

from puppy_agent.drone_metrics import score_drone
from puppy_agent.metrics import score

RECOVERY_NODES = {"Spin", "Wait", "BackUp", "DriveOnHeading", "ClearLocalCostmap-Subtree",
                  "ClearGlobalCostmap-Subtree", "ClearLocalCostmap-Context", "ClearGlobalCostmap-Context"}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def read_bag(path, namespace):
    """Ground-truth track, closest scan return, safety text and Nav2 recovery starts, all in sim time."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path)), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topics = {f"/{namespace}/{name}": name for name in
              ("ground_truth/pose", "scan", "safety", "behavior_tree_log", "tf", "map")}
    reader.set_filter(rosbag2_py.StorageFilter(topics=[t for t in topics if t in types]))
    track, scans, safety, recoveries, estimates = [], [], [], [], []
    map_odom = odom_base = None
    final_map = None
    msg_types = {t: get_message(types[t]) for t in topics if t in types}
    while reader.has_next():
        topic, data, recorded_ns = reader.read_next()
        msg = deserialize_message(data, msg_types[topic])
        kind = topics[topic]
        # recorded with --use-sim-time: the record stamp is sim time (used for unstamped messages)
        t = (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9) if hasattr(msg, "header") else recorded_ns * 1e-9
        if kind == "tf":  # the robot's own pose estimate: map -> odom (SLAM or static) then odom -> base_link
            for tr in msg.transforms:
                q = tr.transform.rotation
                pose = (tr.transform.translation.x, tr.transform.translation.y, yaw_of(q))
                if tr.header.frame_id.endswith("map") and tr.child_frame_id.endswith("odom"):
                    map_odom = pose
                elif tr.header.frame_id.endswith("odom") and tr.child_frame_id.endswith("base_link"):
                    odom_base = pose
                    stamp = tr.header.stamp.sec + tr.header.stamp.nanosec * 1e-9
                    if map_odom is not None and (not estimates or stamp - estimates[-1][0] >= 0.5):
                        mx, my, myaw = map_odom
                        bx, by, _ = odom_base
                        estimates.append((stamp, mx + math.cos(myaw) * bx - math.sin(myaw) * by,
                                          my + math.sin(myaw) * bx + math.cos(myaw) * by))
            continue
        if kind == "map":
            final_map = msg
            continue
        if kind == "behavior_tree_log":
            for e in msg.event_log:
                if e.node_name in RECOVERY_NODES and e.current_status == "RUNNING" and e.previous_status == "IDLE":
                    recoveries.append((t, e.node_name))
            continue
        if kind == "ground_truth/pose":
            p = msg.pose
            track.append((t, p.position.x, p.position.y, yaw_of(p.orientation)))
        elif kind == "scan":
            valid = [r for r in msg.ranges if msg.range_min <= r <= msg.range_max and math.isfinite(r)]
            scans.append((t, min(valid) if valid else msg.range_max))
        elif kind == "safety":
            safety.append((t, msg.data))
    from puppy_agent.explorer import Grid
    grid = Grid.from_msg(final_map) if final_map is not None else None
    return sorted(track), sorted(scans), sorted(safety), sorted(recoveries), estimates, grid


def read_drone_bag(path, robot_id="drone_1"):
    """The drone's true 3-D track [(t, x, y, z, yaw)] and safety text from the bag (its odom is sim state)."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path)), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topics = {f"/{robot_id}/odom": "odom", f"/{robot_id}/safety": "safety"}
    wanted = [t for t in topics if t in types]
    if not wanted:
        return [], []
    reader.set_filter(rosbag2_py.StorageFilter(topics=wanted))
    msg_types = {t: get_message(types[t]) for t in wanted}
    track, safety = [], []
    while reader.has_next():
        topic, data, recorded_ns = reader.read_next()
        msg = deserialize_message(data, msg_types[topic])
        if topics[topic] == "odom":
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            track.append((t, p.x, p.y, p.z, yaw_of(q)))
        else:
            safety.append((recorded_ns * 1e-9, msg.data))
    return sorted(track), sorted(safety)


def makespan(events):
    """Mission makespan over every robot: first step_start to last step_end (sim s), or None."""
    starts = [e["sim_t"] for e in events if e["event"] == "step_start"]
    ends = [e["sim_t"] for e in events if e["event"] == "step_end"]
    return round(max(ends) - min(starts), 2) if starts and ends else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder (events.jsonl, results.json, bag/)")
    parser.add_argument("--world", required=True, help="world file the simulator built")
    parser.add_argument("--namespace", default="puppypi_1")
    args = parser.parse_args(argv)
    run = Path(args.run)
    world = json.loads(Path(args.world).read_text(encoding="utf-8"))
    all_events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines() if line]
    events = all_events
    # Peer robots (e.g. the drone) tag their events; their steps are not scored against this robot's track.
    events = [e for e in events if e.get("robot_id", args.namespace) == args.namespace]
    meta = {"world_file": str(args.world)}
    if (run / "results.json").exists():
        results = json.loads((run / "results.json").read_text(encoding="utf-8"))
        meta.update({k: results.get(k) for k in ("mission_id", "perceiver", "approach", "nav", "map", "world",
                                                "oracle_perception", "oracle_map", "query")})
    track = scans = safety = recoveries = estimates = []
    final_map = None
    if (run / "bag").is_dir():
        try:
            track, scans, safety, recoveries, estimates, final_map = read_bag(run / "bag", args.namespace)
        except ImportError as error:
            print(f"score: no ROS 2 for the bag ({error}); event metrics only", file=sys.stderr)
        except RuntimeError as error:  # e.g. a bag that was not closed cleanly
            print(f"score: bag unreadable ({error}); event metrics only", file=sys.stderr)
    meta["truth"] = bool(track)
    metrics = score(world, events, track, scans, safety, recoveries, meta=meta, estimates=estimates,
                    final_map=final_map if meta.get("map") == "slam" else None)
    metrics["mission"]["makespan_s"] = makespan(all_events)
    if any(e.get("robot_id") == "drone_1" for e in all_events):
        drone_track, drone_safety = [], []
        if (run / "bag").is_dir():
            try:
                drone_track, drone_safety = read_drone_bag(run / "bag")
            except (ImportError, RuntimeError) as error:
                print(f"score: drone track unavailable ({error})", file=sys.stderr)
        drone = score_drone(world, all_events, drone_track, drone_safety)
        if drone is not None:
            metrics["peers"] = {"drone_1": drone}
            d = drone["mission"]
            print(f"metrics: drone_1 {d['steps']} steps outcomes {d['outcomes']} correct={d['correct_outcome_rate']} "
                  f"path={d['path_length_m']} m vlm={d['visible_vs_truth']}")
    (run / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    m = metrics["mission"]
    print(f"metrics: {m['steps']} steps {m['statuses']} outcomes {m['outcomes']} correct={m['correct_outcome_rate']} "
          f"path={m['path_length_m']} m sim={m['sim_s']} s recoveries={m['nav2_recoveries']} "
          f"close_calls={m['close_calls']} vlm={m['visible_vs_truth']} landmarks={m['landmarks']} "
          f"landmark_err={m['landmark_error_mean_m']} pose_err={m.get('pose_error_mean_m')} "
          f"explored={m.get('explored_free_fraction')} map_agree={m.get('map_agreement')}  -> {run / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
