"""Run the simulator experiments (E1, E2) unattended with fixed, pre-validated dispatch plans.

    /usr/bin/python3 experiments/run_batch.py --experiment E1 --seeds 1-8
    /usr/bin/python3 experiments/run_batch.py --experiment E2 --seeds 1-4 --screen-seeds 1

E1  VLM-in-the-loop control. PuppyPi: search the apple, then inspect it. Conditions:
      vlm_live   SmolVLM drives the live selector (our system)
      gt_live    the same live selector on simulator-truth perception (upper bound)
      vlm_map    Nav2 to the map's approach pose; the VLM only confirms (no live steering)
E2  Heterogeneous parallel fleet. Crate (search + inspect) and apple (search + inspect). Conditions:
      parallel   drone_1 does the crate while PuppyPi does the apple, concurrently
      solo       PuppyPi alone does all four steps, one after the other (no drone in the scene)

Seeds give random layouts (experiments/layouts.py); every condition runs on the same seeds, and the
conditions of one seed run back to back so slow drift (GPU temperature, VLM server) hits all equally.
Each run goes to experiments/results/<E>/<condition>/seed<k>/ (world.json, dispatch.json, the edge
run with metrics.json, demo.avi). A run with a metrics.json is skipped, so a batch can be resumed.
The scorer reads simulator truth; the robots never do.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EDGE = HERE.parent
sys.path.insert(0, str(HERE))
from layouts import make_layout  # noqa: E402

VLM_URL = "http://127.0.0.1:8765"
RUN_TIMEOUT_S = 900
PLANNER_WORLD = {"entities": {"living_room": {"kind": "room"}, "table": {"kind": "surface", "in": "living_room"},
                              "apple": {"kind": "object", "in": "table", "weight_kg": 0.15},
                              "crate": {"kind": "container", "in": "living_room"},
                              "toy": {"kind": "object", "in": "living_room"}}, "open": []}


def step(sid, task, robot, action, args, depends=()):
    words = " ".join(str(v) for v in args.values())
    instruction = f"[search] {args['object']} in {args['area']}" if action == "search" else f"[{action}] {words}"
    return {"id": sid, "task_id": task, "robot": robot, "action": action, "args": args,
            "depends_on": list(depends), "instruction": instruction}


def search_inspect(first, task, robot, target):
    a, b = f"S{first}", f"S{first + 1}"
    return [step(a, task, robot, "search", {"object": target, "area": "living_room"}),
            step(b, task, robot, "inspect", {"target": target}, [a])]


def dispatch(mission_id, robots, steps):
    tasks = sorted({s["task_id"] for s in steps})
    return {"mission_id": mission_id,
            "world": {**PLANNER_WORLD, "robots": {r: {"at": "living_room"} for r in robots}},
            "allocations": [{"task_id": t, "robots": sorted({s["robot"] for s in steps if s["task_id"] == t}),
                             "rationale": "fixed experiment plan"} for t in tasks],
            "steps": steps, "unassigned": []}


VLM = ["--perceiver", "vlm", "--approach", "live", "--vlm-url", VLM_URL]
EXPERIMENTS = {
    "E1": {
        "drone": False,
        "plan": lambda mid, cond: dispatch(mid, ["puppypi_1"], search_inspect(1, "T1", "puppypi_1", "apple")),
        "conditions": {"vlm_live": VLM,
                       "gt_live": ["--perceiver", "ground_truth", "--approach", "live"],
                       "vlm_map": ["--perceiver", "vlm", "--approach", "map", "--vlm-url", VLM_URL],
                       # same arguments as vlm_live, run after the near-centre arrival fix (branch
                       # fix/near-centre-arrival) was merged: the before/after comparison
                       "vlm_live_fixed": VLM},
    },
    "E2": {
        "drone": True,
        "plan": lambda mid, cond: (
            dispatch(mid, ["puppypi_1", "drone_1"],
                     search_inspect(1, "T1", "drone_1", "crate") + search_inspect(3, "T2", "puppypi_1", "apple"))
            if cond == "parallel" else
            dispatch(mid, ["puppypi_1"],
                     search_inspect(1, "T1", "puppypi_1", "crate") + search_inspect(3, "T2", "puppypi_1", "apple"))),
        "conditions": {"parallel": VLM, "solo": VLM},
    },
}


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))
    return seeds


def vlm_ready():
    try:
        import urllib.request
        with urllib.request.urlopen(VLM_URL + "/health", timeout=5) as reply:
            return reply.status == 200
    except OSError:
        return False


def isaac_window():
    """X window id and geometry (w, h, x, y) of the Isaac Sim main window, or None."""
    tree = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True).stdout
    line = next((l for l in tree.splitlines() if '"Isaac Sim' in l and "splash" not in l.lower()), None)
    if not line:
        return None
    info = subprocess.run(["xwininfo", "-id", line.split()[0]], capture_output=True, text=True).stdout
    get = lambda key: int(next(l for l in info.splitlines() if key in l).split(":")[1])
    return get("Width") // 2 * 2, get("Height") // 2 * 2, get("Absolute upper-left X"), get("Absolute upper-left Y")


def screen_recorder(path, process, stop_after_s=240):
    """Start ffmpeg on the Isaac window once it appears (None if it never does)."""
    deadline = time.monotonic() + stop_after_s
    while time.monotonic() < deadline and process.poll() is None:
        geometry = isaac_window()
        if geometry:
            w, h, x, y = geometry
            return subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "x11grab", "-framerate", "30",
                 "-video_size", f"{w}x{h}", "-i", f"{os.environ.get('DISPLAY', ':1')}+{x},{y}",
                 "-vf", "scale=-2:'min(1080,ih)'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 str(path)], stdin=subprocess.PIPE)
        time.sleep(2)
    return None


MIN_FREE_GB = 1.0  # the disk is shared: stop cleanly before it fills (a slimmed run needs ~50-100 MB)


def free_gb(path):
    import shutil
    return shutil.disk_usage(path).free / 1e9


def compress_video(edge):
    """MJPG demo.avi (~270 MB) -> H.264 demo.mp4 (~15 MB); the AVI is removed only if the MP4 is good."""
    avi, mp4 = edge / "demo.avi", edge / "demo.mp4"
    if not avi.exists():
        return
    done = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(avi), "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "26", "-pix_fmt", "yuv420p", str(mp4)])
    if done.returncode == 0 and mp4.exists() and mp4.stat().st_size > 0:
        avi.unlink()


SLIM_YAML = """output_bags:
- uri: {out}
  storage_id: mcap
  all_topics: true
  exclude_regex: ".*/image_raw$"
"""


def slim_bag(run_dir):
    """After scoring: rewrite <run_dir>/bag without camera images (~170 MB -> ~30 MB). The scorer never
    reads images (they are in the video); a rescore from the slim bag gives identical metrics."""
    bag, slim = run_dir / "bag", run_dir / "bag_slim"
    if not bag.is_dir() or not (run_dir / "metrics.json").exists():
        return
    (run_dir / "slim.yaml").write_text(SLIM_YAML.format(out=slim))
    done = subprocess.run(["bash", "-c", f'source /opt/ros/jazzy/setup.bash && ros2 bag convert -i "{bag}" '
                                         f'-o "{run_dir / "slim.yaml"}"'], capture_output=True, text=True)
    (run_dir / "slim.yaml").unlink()
    if done.returncode == 0 and slim.is_dir() and any(slim.glob("*.mcap")):
        import shutil
        shutil.rmtree(bag)
        slim.rename(bag)
        (run_dir / "bag_images_removed.txt").write_text("camera image topics removed after scoring\n")


def run_one(experiment, condition, seed, root, screen):
    spec = EXPERIMENTS[experiment]
    folder = root / experiment / condition / f"seed{seed}"
    if (folder / "edge" / "metrics.json").exists():
        print(f"skip {experiment}/{condition}/seed{seed}: already scored", flush=True)
        return
    if free_gb(root) < MIN_FREE_GB:
        sys.exit(f"stopping: only {free_gb(root):.1f} GB free on the disk (need {MIN_FREE_GB} GB)")
    folder.mkdir(parents=True, exist_ok=True)
    with_drone = spec["drone"] and condition != "solo"
    world = make_layout(seed, drone=with_drone)
    mission_id = f"EXP-{experiment}-{condition}-s{seed}"
    (folder / "world.json").write_text(json.dumps(world, indent=2))
    (folder / "dispatch.json").write_text(json.dumps(spec["plan"](mission_id, condition), indent=2))
    edge = folder / "edge"
    if edge.exists():  # an unscored, interrupted attempt: keep it for the record, start clean
        edge.rename(folder / f"edge-incomplete-{int(time.time())}")
    command = [str(EDGE / "run_edge.sh"), "--nav", "nav2", "--map", "world", "--no-rviz", "--record",
               "--dispatch", str(folder / "dispatch.json"), "--world", str(folder / "world.json"),
               "--out", str(edge), *spec["conditions"][condition]]
    (folder / "command.txt").write_text(" ".join(command) + "\n")
    print(f"run  {experiment}/{condition}/seed{seed} ...", flush=True)
    started = time.monotonic()
    with (folder / "run.log").open("w") as log:
        process = subprocess.Popen(command, cwd=EDGE, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        recorder = screen_recorder(folder / "isaac_screen.mp4", process) if screen else None
        try:
            code = process.wait(timeout=RUN_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGINT)
            try:
                code = process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                code = process.wait()
            (folder / "TIMEOUT").write_text(f"killed after {RUN_TIMEOUT_S} s\n")
        finally:
            if recorder is not None and recorder.poll() is None:
                recorder.communicate(b"q", timeout=30)
    compress_video(edge)
    slim_bag(edge)
    summary = {"experiment": experiment, "condition": condition, "seed": seed, "exit_code": code,
               "wall_s": round(time.monotonic() - started, 1), "scored": (edge / "metrics.json").exists()}
    (folder / "run.json").write_text(json.dumps(summary, indent=2))
    print(f"done {experiment}/{condition}/seed{seed}: exit {code}, {summary['wall_s']} s, "
          f"scored={summary['scored']}", flush=True)
    time.sleep(10)  # let Isaac Sim, Nav2 and the GPU settle before the next run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--seeds", default="1-8", help="e.g. 1-8 or 1,3,5")
    parser.add_argument("--conditions", default=None, help="comma list (default: all of the experiment)")
    parser.add_argument("--screen-seeds", default="", help="seeds to screen-record (the Isaac window must be visible)")
    parser.add_argument("--root", type=Path, default=HERE / "results")
    args = parser.parse_args()
    conditions = args.conditions.split(",") if args.conditions else list(EXPERIMENTS[args.experiment]["conditions"])
    screen = set(parse_seeds(args.screen_seeds)) if args.screen_seeds else set()
    if not vlm_ready():
        sys.exit(f"VLM server not reachable at {VLM_URL}: start it (the dashboard does on demand) and retry")
    for seed in parse_seeds(args.seeds):
        for condition in conditions:
            run_one(args.experiment, condition, seed, args.root, seed in screen)


if __name__ == "__main__":
    main()
