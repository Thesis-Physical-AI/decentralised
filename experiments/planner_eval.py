"""E4: planner validity without the simulator (Gemini planning + Structured Mission Interface only).

    ../centralized/.venv/bin/python experiments/planner_eval.py --prompts experiments/planner_prompts.json

Every prompt runs --repeats times under two conditions, through the same entry point the dashboard
uses (reasoning-layer/run_mission.py, Isaac Sim fleet):
  repair      the planner as shipped: local constraint-key check + one bounded repair attempt
  no_repair   baseline: no constraint-key check and no repair (max_attempts=1)

Per plan it records: exit status (ready / needs attention / invalid or error), the dispatch (steps,
robots, actions, dependencies), interface warnings, Gemini token usage and HTTP 503 retries, and,
when the prompt file gives them, agreement with the expected outcome:
  "expect": {"feasible": true|false, "robots": ["drone_1", ...], "actions": ["search", ...],
             "parallel": true|false}
Results: experiments/results/E4/<condition>/<prompt id>/rep<k>/ and experiments/results/E4/plans.csv.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CENTRAL = HERE.parent.parent / "centralized"
sys.path.insert(0, str(CENTRAL))
from mission_dashboard import FLEET, isaac_sim_fleet, validate_isaac_sim_dispatch  # noqa: E402
from sim_scene import with_drone  # noqa: E402

PYTHON = CENTRAL / ".venv/bin/python"
ENTRY = {"repair": [str(CENTRAL / "reasoning-layer/run_mission.py")],
         "no_repair": [str(HERE / "_run_mission_no_repair.py")]}
PACE_S = 20  # ~2-3 Gemini calls per plan -> about 8 requests per minute
EXIT = {0: "ready", 3: "needs_attention", 2: "invalid_or_error"}


def request_for(item, mission_id):
    spec = json.loads((CENTRAL / "worlds" / f"{item.get('world', 'demo_living_room')}.json").read_text())
    world = spec["world"]
    if item.get("include_drone"):
        world = with_drone(world, spec.get("sim") or {})
    return {"mission_id": mission_id, "natural_language": item["prompt"], "world": world}


def plan_once(item, condition, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("dispatch.json", "candidate.json"):
        (folder / name).unlink(missing_ok=True)
    request = request_for(item, f"E4-{item['id']}-{condition}-{folder.name}")
    (folder / "request.json").write_text(json.dumps(request, indent=2))
    fleet = isaac_sim_fleet(json.loads(Path(FLEET).read_text()))
    (folder / "fleet.json").write_text(json.dumps(fleet, indent=2))
    command = [str(PYTHON), *ENTRY[condition], "--input", str(folder / "request.json"), "--fleet",
               str(folder / "fleet.json"), "--handoff-output", str(folder / "candidate.json"),
               "--output", str(folder / "dispatch.json")]
    started = time.monotonic()
    done = subprocess.run(command, cwd=CENTRAL, capture_output=True, text=True, timeout=180)
    (folder / "stdout.txt").write_text(done.stdout)
    (folder / "stderr.txt").write_text(done.stderr)
    return done.returncode, done.stdout + done.stderr, round(time.monotonic() - started, 2)


def tokens(log):
    return sum(int(n) for n in re.findall(r"total=(\d+)", log))


def score(item, folder, code, log):
    row = {"status": EXIT.get(code, f"exit_{code}"), "tokens": tokens(log),
           "gemini_calls": len(re.findall(r"Gemini response \d+ token usage", log)),
           "interface_warnings": len(re.findall(r"^Interface review:", log, re.M)),
           "error": next((l[7:200] for l in log.splitlines() if l.startswith("ERROR:")), "")}
    dispatch = None
    if (folder / "dispatch.json").exists():
        dispatch = json.loads((folder / "dispatch.json").read_text())
        steps = dispatch["steps"]
        try:
            validate_isaac_sim_dispatch(dispatch)
            row["isaac_executable"] = True
        except ValueError as error:
            row["isaac_executable"], row["error"] = False, str(error)[:200]
        row.update(steps=len(steps), robots="+".join(sorted({s["robot"] for s in steps})),
                   actions="+".join(sorted({s["action"] for s in steps})),
                   unassigned=len(dispatch.get("unassigned", [])),
                   parallel=len({s["robot"] for s in steps if not s["depends_on"]}) > 1)
    expect = item.get("expect")
    if expect:
        checks = []
        if "feasible" in expect:
            checks.append(("feasible_ok", (row["status"] == "ready") == bool(expect["feasible"])))
        if dispatch is not None and "robots" in expect:
            checks.append(("robots_ok", set(row["robots"].split("+")) == set(expect["robots"])))
        if dispatch is not None and "actions" in expect:
            checks.append(("actions_ok", set(expect["actions"]) <= set(row["actions"].split("+"))))
        if dispatch is not None and "parallel" in expect:
            checks.append(("parallel_ok", row["parallel"] == bool(expect["parallel"])))
        row.update(checks)
        row["all_ok"] = all(ok for _, ok in checks) if checks else None
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, default=HERE / "planner_prompts.json")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--conditions", default="repair,no_repair")
    parser.add_argument("--root", type=Path, default=HERE / "results")
    parser.add_argument("--rescore", action="store_true",
                        help="re-score saved plans against the current expectations; no Gemini calls")
    args = parser.parse_args()
    items = [i for i in json.loads(args.prompts.read_text())["prompts"] if not i.get("example")]
    if not items:
        sys.exit(f"{args.prompts} has no prompts (entries marked \"example\" are skipped)")
    rows = []
    for item in items:
        for rep in range(1, args.repeats + 1):
            for condition in args.conditions.split(","):  # interleaved: drift in Gemini hits both conditions
                folder = args.root / "E4" / condition / item["id"] / f"rep{rep}"
                if (folder / "row.json").exists():
                    row = json.loads((folder / "row.json").read_text())
                    if args.rescore:
                        log = (folder / "stdout.txt").read_text() + (folder / "stderr.txt").read_text()
                        code = {v: k for k, v in EXIT.items()}.get(row["status"], 2)
                        keep = {k: row[k] for k in ("prompt_id", "condition", "rep", "seconds") if k in row}
                        keep["gemini_transient_retries"] = row.get("gemini_transient_retries",
                                                                   row.get("gemini_503_retries", 0))
                        row = {**keep, "category": item.get("category", ""), **score(item, folder, code, log)}
                        (folder / "row.json").write_text(json.dumps(row, indent=2))
                    rows.append(row)
                    continue
                if args.rescore:
                    continue
                retries = 0
                while True:
                    code, log, seconds = plan_once(item, condition, folder)
                    transient = any(t in log for t in ("HTTP 503", "UNAVAILABLE", "HTTP 429", "RESOURCE_EXHAUSTED"))
                    if transient and code != 0 and retries < 8:
                        retries += 1
                        time.sleep(min(60 * retries, 300))  # rate limit / overload: back off, then retry
                        continue
                    break
                time.sleep(PACE_S)  # free tier: 15 requests/min shared with dashboard missions (E3)
                row = {"prompt_id": item["id"], "category": item.get("category", ""), "condition": condition,
                       "rep": rep, "seconds": seconds, "gemini_transient_retries": retries,
                       **score(item, folder, code, log)}
                (folder / "row.json").write_text(json.dumps(row, indent=2))
                rows.append(row)
                print(f"{item['id']} {condition} rep{rep}: {row['status']} {row.get('robots', '')} "
                      f"{row.get('actions', '')} ok={row.get('all_ok')}", flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("prompt_id", "category", "condition", "rep"), k))
    out = args.root / "E4" / "plans.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
