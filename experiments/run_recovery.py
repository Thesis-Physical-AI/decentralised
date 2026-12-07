"""E3: failure handling and recovery, end to end through the mission dashboard (Gemini planning,
edge execution, feedback, automatic recovery replanning). Faults are absent objects: the world
model given to Gemini lists the object, the simulator does not build it.

    /usr/bin/python3 experiments/run_recovery.py            # all conditions, default trial counts

Conditions:
  absent_key_puppy   lounge: "Find the key in the lounge, then inspect the bed."        (PuppyPi)
  absent_key_drone   lounge + drone: drone searches for the key, PuppyPi inspects the bed
  absent_teapot_lab  obstacle_lab (3 rooms, 12 obstacles): "Find the teapot in the office."

Integrity question: does the robot report the absence honestly (BLOCKED / OBJECT_NOT_FOUND, a true
failure) instead of a false success, and does the feedback/recovery loop then handle the rest of the
mission? A mission that pauses for human review is recorded as such after REVIEW_WAIT_S and stopped
(the experiment is unattended). Gemini HTTP 503 refusals are retried and counted, not scored.
Results: experiments/results/E3/<condition>/trial<k>/ (copies of the dashboard run's JSON files).
"""
import argparse
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "http://127.0.0.1:8787"
DASHBOARD_OUT = HERE.parent.parent / "centralized" / "outputs" / "dashboard"
REVIEW_WAIT_S = 120
MISSION_CAP_S = 1500
CONDITIONS = {
    "absent_key_puppy": {"world": "lounge", "drone": False, "trials": 3,
                         "mission": "Find the key in the lounge, then inspect the bed."},
    "absent_key_drone": {"world": "lounge", "drone": True, "trials": 2,
                         "mission": "At the same time: the drone searches for the key in the lounge, "
                                    "and the PuppyPi inspects the bed."},
    "absent_teapot_lab": {"world": "obstacle_lab", "drone": False, "trials": 2,
                          "mission": "Find the teapot in the office."},
}
KEEP = ("request.json", "candidate.json", "dispatch.json", "lifecycle.json", "state.json", "sim_world.json",
        "planning-errors.log", "simulation/metrics.json", "simulation/results.json", "simulation/events.jsonl")


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(API + path, data=data, method="POST" if body is not None else "GET",
                                     headers={"Content-Type": "application/json", "Origin": API})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.loads(reply.read())


def job():
    return call("/api/state")["job"]


def wait_idle():
    while job() and job().get("status") == "running":
        time.sleep(10)


def run_mission(spec):
    """Submit, follow to the end; returns (job id, final job, notes)."""
    notes = []
    body = {"mission": spec["mission"], "world": spec["world"], "backend": "isaac_sim", "perception": "vlm",
            "navigator": "nav2", "map": "world", "include_drone": spec["drone"], "recovery": True,
            "automatic_recovery": True, "inference_mode": "fixed"}
    identity = call("/api/missions", body)["id"]
    started, review_since = time.monotonic(), None
    while True:
        time.sleep(5)
        state = job()
        if state["id"] != identity or state["status"] != "running":
            return identity, state, notes
        if state.get("stage") in ("review", "clarification"):
            review_since = review_since or time.monotonic()
            if time.monotonic() - review_since > REVIEW_WAIT_S:
                notes.append(f"paused for human {state['stage']} > {REVIEW_WAIT_S} s: stopped by the harness")
                call("/api/stop", {})
        else:
            review_since = None
        if time.monotonic() - started > MISSION_CAP_S:
            notes.append(f"exceeded {MISSION_CAP_S} s: stopped by the harness")
            call("/api/stop", {})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--root", type=Path, default=HERE / "results")
    args = parser.parse_args()
    for name in args.conditions.split(","):
        spec = CONDITIONS[name]
        for trial in range(1, spec["trials"] + 1):
            folder = args.root / "E3" / name / f"trial{trial}"
            if (folder / "run.json").exists():
                print(f"skip E3/{name}/trial{trial}", flush=True)
                continue
            retries_503 = 0
            while True:
                wait_idle()
                print(f"run  E3/{name}/trial{trial} ...", flush=True)
                identity, final, notes = run_mission(spec)
                if (any(t in final.get("message", "") for t in ("503", "429")) and final.get("stage") == "planning"
                        and retries_503 < 8):
                    retries_503 += 1
                    print(f"     Gemini 503/429 ({retries_503}); retrying", flush=True)
                    time.sleep(min(60 * retries_503, 300))
                    continue
                break
            folder.mkdir(parents=True, exist_ok=True)
            source = DASHBOARD_OUT / identity
            for rel in KEEP:
                if (source / rel).exists():
                    target = folder / rel.replace("/", "__")
                    shutil.copy2(source / rel, target)
            from run_batch import compress_video, slim_bag  # same disk budget as E1/E2
            compress_video(source / "simulation")
            slim_bag(source / "simulation")
            summary = {"condition": name, "trial": trial, "dashboard_run": identity, "source": str(source),
                       "status": final.get("status"), "stage": final.get("stage"),
                       "message": final.get("message"), "gemini_503_retries": retries_503, "notes": notes}
            (folder / "run.json").write_text(json.dumps(summary, indent=2))
            print(f"done E3/{name}/trial{trial}: {final.get('status')} / {final.get('stage')} | "
                  f"{(final.get('message') or '')[:120]}", flush=True)
            time.sleep(15)


if __name__ == "__main__":
    sys.exit(main())
