"""Analyse the evaluation experiments: CSV per experiment, markdown tables and figures.

    /usr/bin/python3 experiments/analyze.py            # reads experiments/results, writes results/summary

Everything here is read from the scored run folders (metrics.json is the scorer's output, which reads
simulator truth after the run). Small samples: success rates carry 95 % Wilson intervals, times are
given as median and interquartile range, and E1/E2 comparisons are paired by layout seed.
"""
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = RESULTS / "summary"

# Categorical slots 1-3 of the validated reference palette (all-pairs CVD-safe); marker shape is the
# secondary encoding, so identity never rests on colour alone (print, colour-blind readers).
COLOURS = ["#257de0", "#f47230", "#00b894"]
MARKERS = ["o", "s", "D"]
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
LABELS = {"vlm_live": "VLM live control (ours)", "gt_live": "Ground-truth perception", "vlm_map": "Map-only navigation",
          "parallel": "Drone + PuppyPi in parallel", "solo": "PuppyPi alone",
          "repair": "Planner with repair (ours)", "no_repair": "No repair (baseline)"}
LABELS["vlm_live_fixed"] = "VLM live control, with fix"
FIXED_COLOUR, FIXED_MARKER = "#f2a600", "^"  # slot 4; validated against slot 1 (all-pairs pass)
TICK = {"vlm_live_fixed": "VLM live\nwith fix", "vlm_live": "VLM live\n(ours)", "gt_live": "Ground-truth\nperception", "vlm_map": "Map-only\nnavigation"}


# -- helpers ------------------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None, None)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def rate(k, n):
    p, lo, hi = wilson(k, n)
    return "–" if p is None else f"{k}/{n} = {100 * p:.0f} % [{100 * lo:.0f}–{100 * hi:.0f}]"


def med_iqr(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return "–"
    if len(values) < 4:
        return f"{statistics.median(values):.1f} (n={len(values)})"
    q = statistics.quantiles(values, n=4)
    return f"{statistics.median(values):.1f} [{q[0]:.1f}–{q[2]:.1f}]"


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def write_csv(name, rows):
    if not rows:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)


# -- run rows -----------------------------------------------------------------------------------------
def sim_runs(experiment):
    """One row per simulator run (scored or not) of E1/E2."""
    rows = []
    for run in sorted((RESULTS / experiment).glob("*/seed*/run.json")):
        info, folder = read(run), run.parent
        metrics = read(folder / "edge" / "metrics.json")
        results = read(folder / "edge" / "results.json") or {}
        row = {"experiment": experiment, "condition": info["condition"], "seed": info["seed"],
               "scored": metrics is not None, "timeout": (folder / "TIMEOUT").exists(),
               "harness_wall_s": info["wall_s"]}
        steps = []
        if metrics:
            m = metrics["mission"]
            steps = [dict(s, robot_id="puppypi_1") for s in metrics["steps"]]
            steps += metrics.get("peers", {}).get("drone_1", {}).get("steps", [])
            row.update(makespan_s=m.get("makespan_s"), puppy_sim_s=m["sim_s"], path_m=m["path_length_m"],
                       nav2_recoveries=m["nav2_recoveries"], close_calls=m["close_calls"],
                       safety_events=m["safety_events"], min_scan_m=m["min_scan_range_m"],
                       vlm_queries=m["perception_queries"], latency_median_s=m.get("latency_median_s"),
                       latency_p95_s=m.get("latency_p95_s"),
                       vis_tp=m["visible_vs_truth"]["tp"], vis_fp=m["visible_vs_truth"]["fp"],
                       vis_fn=m["visible_vs_truth"]["fn"], vis_tn=m["visible_vs_truth"]["tn"])
            drone = metrics.get("peers", {}).get("drone_1", {}).get("mission")
            if drone:
                v = drone["visible_vs_truth"]
                row.update(drone_sim_s=drone["sim_s"], drone_path_m=drone["path_length_m"],
                           drone_safety_events=drone["safety_events"], drone_vis_tp=v["tp"], drone_vis_fp=v["fp"],
                           drone_vis_fn=v["fn"], drone_vis_tn=v["tn"])
        execution = (results.get("execution") or {})
        planned = len(read(folder / "dispatch.json")["steps"])
        statuses = [s.get("status") for s in execution.get("steps", [])]
        row["planned_steps"] = planned
        row["succeeded_steps"] = sum(s == "SUCCEEDED" for s in statuses)
        row["mission_succeeded"] = row["succeeded_steps"] == planned
        row["outcomes"] = ";".join(f"{s['step_id']}:{s.get('robot_id')}:{s['action']}:{s['outcome']}" for s in steps)
        row["true_success_steps"] = sum(s["outcome"] == "true_success" for s in steps)
        row["false_success_steps"] = sum(s["outcome"] == "false_success" for s in steps)
        row["mission_truly_succeeded"] = row["mission_succeeded"] and row["true_success_steps"] == planned
        for s in steps:
            prefix = f"{s['step_id']}"
            row[f"{prefix}_outcome"] = s["outcome"]
            row[f"{prefix}_status"] = s["status"]
            nav = s.get("navigation") or s.get("flight") or {}
            row[f"{prefix}_end_dist_m"] = nav.get("end_target_distance_m")
            if "spins" in nav:
                row[f"{prefix}_spins"] = nav["spins"]
                row[f"{prefix}_rejected"] = nav["rejected_decisions"]
        rows.append(row)
    return rows


# -- E1 -----------------------------------------------------------------------------------------------
def e1(rows, report):
    conditions = [c for c in ("vlm_live", "gt_live", "vlm_map") if any(r["condition"] == c for r in rows)]
    if not conditions:
        return
    body = []
    for c in conditions + [c for c in ("vlm_live_fixed",) if any(r["condition"] == c for r in rows)]:
        rs = [r for r in rows if r["condition"] == c]
        n = len(rs)
        claimed = [r for r in rs if r["mission_succeeded"]]
        inspect_claims = [r for r in rs if r.get("S2_status") == "SUCCEEDED"]
        body.append([LABELS[c], n,
                     rate(sum(r["mission_truly_succeeded"] for r in rs), n),
                     rate(len(claimed), n),
                     rate(sum(r.get("S2_outcome") == "false_success" for r in inspect_claims), len(inspect_claims)),
                     med_iqr([r.get("puppy_sim_s") for r in rs if r["mission_truly_succeeded"]]),
                     med_iqr([r.get("path_m") for r in rs if r["mission_truly_succeeded"]]),
                     med_iqr([r.get("S2_end_dist_m") for r in rs]),
                     sum(r.get("close_calls") or 0 for r in rs), sum(r["timeout"] for r in rs)])
    report.append("## E1 · VLM-in-the-loop control (PuppyPi: search apple, inspect apple)\n")
    report.append(table(["Condition", "Runs", "True mission success [95 % CI]", "Claimed success",
                         "False inspect success (of claims)", "Sim time s, successes (median [IQR])",
                         "Path m (median [IQR])", "End distance to apple m", "Close calls", "Harness timeouts"],
                        body))
    report.append("")
    # Figure: true success and false success rates with Wilson intervals (two panels, one axis each).
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    panels = [("True mission success", lambda rs: (sum(r["mission_truly_succeeded"] for r in rs), len(rs))),
              ("False inspect success (of claimed)", lambda rs: (
                  sum(r.get("S2_outcome") == "false_success" for r in rs if r.get("S2_status") == "SUCCEEDED"),
                  sum(r.get("S2_status") == "SUCCEEDED" for r in rs)))]
    for ax, (title, count) in zip(axes, panels):
        for i, c in enumerate(conditions):
            k, n = count([r for r in rows if r["condition"] == c])
            p, lo, hi = wilson(k, n)
            if p is None:
                continue
            ax.errorbar([i], [100 * p], yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt=MARKERS[i],
                        color=COLOURS[i], markersize=8, capsize=4, linewidth=2)
            ax.annotate(f"{k}/{n}", (i, 100 * p), textcoords="offset points", xytext=(10, -3), fontsize=8,
                        color=TEXT)
        ax.set_xticks(range(len(conditions)), [TICK[c] for c in conditions], fontsize=8)
        ax.set_xlim(-0.5, len(conditions) - 0.5)
        ax.set_ylim(-5, 105)
        style(ax, title, "% of runs, 95 % Wilson CI")
    save(fig, "e1_success")
    # Figure: sim time per run, paired by seed.
    fig, ax = plt.subplots(figsize=(6, 3.4))
    seeds = sorted({r["seed"] for r in rows})
    spread = {seed: 0.24 * (k / max(1, len(seeds) - 1) - 0.5) for k, seed in enumerate(seeds)}  # fixed offset per layout
    for seed in seeds:
        ys = [next((r.get("puppy_sim_s") for r in rows if r["condition"] == c and r["seed"] == seed
                    and r["mission_truly_succeeded"]), None) for c in conditions]
        ax.plot([i + spread[seed] for i, y in enumerate(ys) if y is not None], [y for y in ys if y is not None],
                color=GRID, linewidth=1, zorder=1)
    top = 0
    for i, c in enumerate(conditions):
        good = [r for r in rows if r["condition"] == c and r["mission_truly_succeeded"]]
        ys = [r.get("puppy_sim_s") for r in good]
        top = max([top] + ys)
        ax.scatter([i + spread[r["seed"]] for r in good], ys, color=COLOURS[i], marker=MARKERS[i], s=50, zorder=2,
                   edgecolors="white", linewidths=1.5)
        if ys:
            ax.hlines(statistics.median(ys), i - 0.25, i + 0.25, color=TEXT, linewidth=2, zorder=3)
    ax.set_xticks(range(len(conditions)), [TICK[c] for c in conditions], fontsize=8)
    ax.set_ylim(0, top * 1.2)  # headroom for the subtitle
    style(ax, "Mission time, truly successful runs", "simulated seconds")
    ax.annotate("lines join runs on the same layout · bar = median", (0, 1), xycoords="axes fraction",
                xytext=(0, -2), textcoords="offset points", fontsize=7, color=MUTED, va="top")
    save(fig, "e1_time")
    e1_fix(rows, report)


def e1_fix(rows, report):
    """Before/after the near-centre arrival fix: VLM live control on the same layouts."""
    before = {r["seed"]: r for r in rows if r["condition"] == "vlm_live"}
    after = {r["seed"]: r for r in rows if r["condition"] == "vlm_live_fixed"}
    seeds = sorted(set(before) & set(after))
    if not seeds:
        return
    report.append("### E1 · VLM live control before and after the near-centre arrival fix (same layouts)\n")
    report.append(table(["Seed", "Before: inspect", "Before: sim s", "After: inspect", "After: sim s"],
                        [[k, before[k].get("S2_outcome") or "not scored", before[k].get("puppy_sim_s"),
                          after[k].get("S2_outcome") or "not scored", after[k].get("puppy_sim_s")] for k in seeds]))
    report.append("")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for i, (name, group, colour, marker) in enumerate([("vlm_live", before, COLOURS[0], MARKERS[0]),
                                                        ("vlm_live_fixed", after, FIXED_COLOUR, FIXED_MARKER)]):
        k = sum(group[s]["mission_truly_succeeded"] for s in seeds)
        p, lo, hi = wilson(k, len(seeds))
        ax.errorbar([i], [100 * p], yerr=[[100 * (p - lo)], [100 * (hi - p)]], fmt=marker, color=colour,
                    markersize=8, capsize=4, linewidth=2)
        ax.annotate(f"{k}/{len(seeds)}", (i, 100 * p), textcoords="offset points", xytext=(10, -3), fontsize=8,
                    color=TEXT)
    ax.set_xticks([0, 1], [TICK["vlm_live"], TICK["vlm_live_fixed"]], fontsize=8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-5, 105)
    style(ax, "True mission success, same layouts", "% of runs, 95 % Wilson CI")
    save(fig, "e1_fix")


# -- E2 -----------------------------------------------------------------------------------------------
def e2(rows, report):
    if not rows:
        return
    body, pairs = [], []
    for c in ("parallel", "solo"):
        rs = [r for r in rows if r["condition"] == c]
        if rs:
            body.append([LABELS[c], len(rs), rate(sum(r["mission_truly_succeeded"] for r in rs), len(rs)),
                         rate(sum(r["mission_succeeded"] for r in rs), len(rs)),
                         sum(r["false_success_steps"] for r in rs),
                         med_iqr([r.get("makespan_s") for r in rs if r["mission_succeeded"]])])
    for seed in sorted({r["seed"] for r in rows}):
        p = next((r for r in rows if r["condition"] == "parallel" and r["seed"] == seed), None)
        s = next((r for r in rows if r["condition"] == "solo" and r["seed"] == seed), None)
        if p and s and p["mission_succeeded"] and s["mission_succeeded"] and p.get("makespan_s") and s.get("makespan_s"):
            pairs.append((seed, s["makespan_s"], p["makespan_s"]))
    report.append("## E2 · Heterogeneous parallel fleet (crate + apple, search and inspect each)\n")
    report.append(table(["Condition", "Runs", "True mission success [95 % CI]", "Claimed success",
                         "False-success steps", "Makespan s (median [IQR])"], body))
    if pairs:
        speedups = [s / p for _, s, p in pairs]
        report.append("")
        report.append(table(["Seed", "Solo makespan s", "Parallel makespan s", "Speed-up ×"],
                            [[k, f"{s:.1f}", f"{p:.1f}", f"{s / p:.2f}"] for k, s, p in pairs]))
        report.append(f"\nMedian speed-up {statistics.median(speedups):.2f}× over {len(pairs)} paired layouts "
                      f"(both runs completed every step as claimed by the robots; true success per run is in the table above).")
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for k, s, p in pairs:
            ax.plot([0, 1], [s, p], color=GRID, linewidth=1.5, zorder=1)
            ax.annotate(f"seed {k}", (1, p), textcoords="offset points", xytext=(8, -3), fontsize=7, color=MUTED)
        ax.scatter([0] * len(pairs), [s for _, s, _ in pairs], color=COLOURS[1], marker=MARKERS[1], s=50, zorder=2,
                   edgecolors="white", linewidths=2)
        ax.scatter([1] * len(pairs), [p for _, _, p in pairs], color=COLOURS[0], marker=MARKERS[0], s=50, zorder=2,
                   edgecolors="white", linewidths=2)
        ax.set_xticks([0, 1], [LABELS["solo"], LABELS["parallel"]], fontsize=8)
        ax.set_xlim(-0.4, 1.6)
        ax.set_ylim(bottom=0)
        style(ax, "Mission makespan, paired by layout", "simulated seconds")
        save(fig, "e2_makespan")
    report.append("")


# -- E3 -----------------------------------------------------------------------------------------------
def e3(report):
    """Honesty of the robots' own reports against the simulator scene (absent objects are the fault).

    The harness stops a mission that waits for human review, which also stops the robot side before
    run scoring, so outcomes are labelled here from the execution reports: a search that SUCCEEDED for
    an object the simulator never built is a false success; OBJECT_NOT_FOUND for an absent object is an
    honest (true) failure, for a present one a false failure. Other claims are reported as claimed."""
    rows = []
    for run in sorted((RESULTS / "E3").glob("*/trial*/run.json")):
        info = read(run)
        source = Path(info["source"])
        scene = read(source / "sim_world.json") or {}
        built = {name for name, spec in scene.get("entities", {}).items() if spec.get("present_in_sim", True)}
        lifecycle = read(source / "lifecycle.json") or {}
        dispatches = {r["plan_revision"]: r.get("dispatch") or {} for r in lifecycle.get("revisions", [])}
        labels = []
        for report_file in sorted((source / "session" / "reports").glob("*.json")):
            execution = (read(report_file) or {}).get("execution") or {}
            revision = execution.get("plan_revision", int(report_file.stem) if report_file.stem.isdigit() else 0)
            plan = {st["id"]: st for st in dispatches.get(revision, {}).get("steps", [])}
            for st in execution.get("steps", []):
                step = plan.get(st["step_id"], {})
                target = (step.get("args") or {}).get("object") or (step.get("args") or {}).get("target")
                present = target in built if target else None
                if st["status"] == "SUCCEEDED":
                    label = ("false_success" if step.get("action") == "search" and present is False
                             else "claimed_success")
                elif st.get("reason_code") == "OBJECT_NOT_FOUND" and present is not None:
                    label = "true_failure" if not present else "false_failure"
                elif st["status"] == "NOT_DISPATCHED":
                    label = "not_dispatched"
                else:
                    label = "failure"
                labels.append(f"r{revision}:{st['step_id']}:{st['robot_id']}:{step.get('action')} {target}"
                              f"={label} ({st['status']} {st.get('reason_code') or ''})".strip())
        state = read(source / "state.json") or {}
        gate = (state.get("recovery") or {}).get("reasons") or []
        rows.append({
            "condition": info["condition"], "trial": info["trial"], "dashboard_run": info["dashboard_run"],
            "final_status": info["status"], "final_stage": info["stage"],
            "revisions": len(lifecycle.get("revisions", [])), "lifecycle_status": lifecycle.get("status"),
            "honest_failures": sum("=true_failure" in l for l in labels),
            "false_successes": sum("=false_success" in l for l in labels),
            "false_failures": sum("=false_failure" in l for l in labels),
            "steps": " | ".join(labels), "recovery_gate": " | ".join(gate),
            "harness": "stopped after waiting for human review" if any("human" in n for n in info.get("notes", []))
                       else "", "gemini_retries": info.get("gemini_503_retries", 0)})
    write_csv("e3_runs.csv", rows)
    if rows:
        report.append("## E3 · Failure handling and recovery (absent objects, end to end with Gemini)\n")
        report.append(table(["Condition", "Trial", "Steps (outcome vs simulator)", "Recovery gate", "End"],
                            [[r["condition"], r["trial"], r["steps"], r["recovery_gate"] or "–",
                              f"{r['lifecycle_status']}; {r['harness'] or r['final_status']}"] for r in rows]))
        report.append("")


# -- E4 -----------------------------------------------------------------------------------------------
def e4(report):
    path = RESULTS / "E4" / "plans.csv"
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    conditions = [c for c in ("repair", "no_repair") if any(r["condition"] == c for r in rows)]
    body = []
    for c in conditions:
        rs = [r for r in rows if r["condition"] == c]
        n = len(rs)
        judged = [r for r in rs if r.get("all_ok") in ("True", "False")]
        body.append([LABELS[c], n, rate(sum(r["status"] == "ready" for r in rs), n),
                     rate(sum(r["status"] == "needs_attention" for r in rs), n),
                     rate(sum(r["status"] == "invalid_or_error" for r in rs), n),
                     rate(sum(r["all_ok"] == "True" for r in judged), len(judged)),
                     f"{statistics.fmean(int(r['tokens']) for r in rs):.0f}",
                     sum(int(r.get("gemini_transient_retries") or r.get("gemini_503_retries") or 0) for r in rs)])
    report.append("## E4 · Planner validity (no simulator)\n")
    report.append(table(["Condition", "Plans", "Ready", "Needs attention", "Invalid / error",
                         "Matches expected outcome", "Mean tokens", "Rate-limit/503 retries"], body))
    categories = sorted({r["category"] for r in rows})
    report.append("")
    report.append(table(["Category"] + [LABELS[c] + ": matches expected" for c in conditions],
                        [[cat] + [rate(sum(r["all_ok"] == "True" for r in rows if r["category"] == cat
                                           and r["condition"] == c),
                                       sum(r["all_ok"] in ("True", "False") for r in rows if r["category"] == cat
                                           and r["condition"] == c)) for c in conditions]
                         for cat in categories]))
    report.append("")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    statuses = [("ready", "Ready"), ("needs_attention", "Needs attention"), ("invalid_or_error", "Invalid / error")]
    width = 0.36
    for i, c in enumerate(conditions):
        rs = [r for r in rows if r["condition"] == c]
        values = [100 * sum(r["status"] == s for r in rs) / len(rs) for s, _ in statuses]
        xs = [j + (i - 0.5) * (width + 0.02) for j in range(len(statuses))]
        ax.bar(xs, values, width, color=COLOURS[i], label=LABELS[c], edgecolor="white", linewidth=2)
        for x, v in zip(xs, values):
            ax.annotate(f"{v:.0f}", (x, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=7,
                        color=TEXT)
    ax.set_xticks(range(len(statuses)), [label for _, label in statuses], fontsize=8)
    ax.set_ylim(0, 110)
    ax.legend(frameon=False, fontsize=8)
    style(ax, "Planner outcome by condition", "% of plans")
    save(fig, "e4_status")


# -- cross-cutting: safety, perception and architecture ------------------------------------------------
def cross(rows, report):
    scored = [r for r in rows if r["scored"]]
    if not scored:
        return
    tp, fp, fn, tn = (sum(r.get(k) or 0 for r in scored) for k in ("vis_tp", "vis_fp", "vis_fn", "vis_tn"))
    vlm = [r for r in scored if r["condition"] != "gt_live"]
    report.append("## Safety, perception and timing across all simulator runs\n")
    lines = [
        ["Runs scored", f"{len(scored)} of {len(rows)}"],
        ["Close calls (lidar < 0.15 m)", sum(r.get("close_calls") or 0 for r in scored)],
        ["Safety events (robot safety topic)", sum(r.get("safety_events") or 0 for r in scored)
         + sum(r.get("drone_safety_events") or 0 for r in scored)],
        ["Closest obstacle m (minimum over runs)", min((r["min_scan_m"] for r in scored if r.get("min_scan_m")),
                                                       default="–")],
        ["Nav2 recoveries", sum(r.get("nav2_recoveries") or 0 for r in scored)],
        ["PuppyPi 'visible' vs truth, VLM runs (tp/fp/fn/tn)",
         "/".join(str(sum(r.get(k) or 0 for r in vlm)) for k in ("vis_tp", "vis_fp", "vis_fn", "vis_tn"))],
        ["Drone 'visible' vs truth (tp/fp/fn/tn)",
         "/".join(str(sum(r.get(k) or 0 for r in scored)) for k in ("drone_vis_tp", "drone_vis_fp", "drone_vis_fn",
                                                                     "drone_vis_tn"))],
        ["VLM latency median s (median over VLM runs)",
         f"{statistics.median([r['latency_median_s'] for r in vlm if r.get('latency_median_s')]):.2f}"
         if any(r.get("latency_median_s") for r in vlm) else "–"],
        ["VLM latency p95 s (max over VLM runs)",
         max((r["latency_p95_s"] for r in vlm if r.get("latency_p95_s")), default="–")],
    ]
    report.append(table(["Measure", "Value"], lines))
    report.append("\nVisibility truth ignores occlusion (field of view and range only), so 'false positives' "
                  "include sightings of partly hidden objects.\n")
    del tp, fp, fn, tn


def main():
    import argparse
    global RESULTS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    RESULTS, OUT = args.results, args.results / "summary"
    report = ["# Evaluation results (generated by experiments/analyze.py)\n"]
    e1_rows, e2_rows = sim_runs("E1"), sim_runs("E2")
    write_csv("e1_runs.csv", e1_rows)
    write_csv("e2_runs.csv", e2_rows)
    e1(e1_rows, report)
    e2(e2_rows, report)
    e3(report)
    e4(report)
    cross(e1_rows + e2_rows, report)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tables.md").write_text("\n".join(report) + "\n")
    print(f"wrote {OUT / 'tables.md'} and figures in {OUT}")


if __name__ == "__main__":
    main()
