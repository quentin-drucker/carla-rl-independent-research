"""Final held-out results (docs/final_evaluation_protocol.md): one table of every encounter + the planned numbers.

Reads artifacts/runs/circuit/w12_heldout/ (logs named {car}_{town}_p{plan}_{driver}.log; a stuck run's
{..}_rerun.log is used when it reached more hazards). Works on partial data: drivers missing runs are shown with their n.
Writes artifacts/runs/circuit/w12_heldout/final_encounters.csv and prints:
  RQ1 % safe per driver (realistic car), learned = mean and range of the seeds; paired McNemar vs brake only and vs rule
  RQ2 % safe per driver on both cars
  RQ3 % safe by warning-time tertile (realistic car)
  Comfort: medians on encounters every steering driver (rule + learned seeds) handled safely
Usage (from the repo root): python -m carla_rl.analysis.final_results
The supplementary longer-warning check (same plans, 2.25-3.2 s of warning; see the protocol's addendum) is scored the
same way: python -m carla_rl.analysis.final_results --run-dir artifacts/runs/circuit/w13_longer_warning
"""
import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from carla_rl.analysis.controller_comparison import mcnemar_exact_p
from carla_rl.paths import ARTIFACTS_DIR

CIRCUIT_DIR = ARTIFACTS_DIR / "runs" / "circuit"
OUT_DIR = CIRCUIT_DIR / "w12_heldout"
NAME = re.compile(r"^(real|carla)_(Town\w+?)_p(\d+)_(\w+?)(_rerun)?\.log$")
SEEDS = [f"s{i}" for i in range(1, 8)]
DRIVER_ORDER = ["brake", "brake100", "rule", *SEEDS]
# Data-quality rule (added 2026-12-02, after the Town02 p5 hz0 walker was found pinned against a fence; judged on the
# pedestrian's motion only, never on outcomes): a WALKING pedestrian that moves less than BLOCK_MIN_M in its first
# BLOCK_WINDOW_S after onset (a free walker moves ~2.1 m) was blocked by scenery -> no real hazard -> encounter excluded.
BLOCK_WINDOW_S, BLOCK_MIN_M = 1.5, 0.75
COMFORT = ["max_abs_lateral_accel_mps2", "max_abs_jerk_normal_speed_mps3", "peak_decel_normal_speed_mps2",
           "tire_stress_peak_mps2", "tire_stress_integral_mps", "min_clearance_m"]


def load_run(log_path):
    """Encounter rows of one finished run (hazards.csv + each hazard's metrics.json), or None if unfinished."""
    text = log_path.read_text(errors="replace")
    summary = re.findall(r"SUMMARY: (\d+)/(\d+) hazards.*?safe \(v4\) (\d+)", text)
    run = re.findall(r"evidence: .*[\\/](\S+)", text)
    if not summary or not run:
        return None
    run_dir = CIRCUIT_DIR / run[-1].strip()
    with open(run_dir / "hazards.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    n_safe = sum(r["ego_safe_success"] == "True" for r in rows)
    assert n_safe == int(summary[-1][2]), f"{log_path.name}: hazards.csv {n_safe} safe vs SUMMARY {summary[-1][2]}"
    for r in rows:
        hz_dir = run_dir / f"hz_{int(r['hazard']):02d}"
        m = json.loads((hz_dir / "metrics.json").read_text())
        r.update({k: m.get(k) for k in COMFORT})
        r["stuck_stop"] = "(stuck:" in text  # a skipped pedestrian (could not spawn) is not a stop
        r["walker_moved_m"] = walker_moved_m(hz_dir / "trace.csv", m.get("first_contact_time_s"))
    return rows


def walker_moved_m(trace_path, first_contact_s):
    """How far the pedestrian moved in its first 1.5 s after onset (scaled to 1.5 s if a contact comes sooner)."""
    with open(trace_path, newline="") as f:
        rows = list(csv.DictReader(f))
    onset = next((r for r in rows if r.get("event_marker") == "onset"), None)
    if onset is None:
        return None
    t0 = float(onset["sim_time_s"])
    span = BLOCK_WINDOW_S if first_contact_s is None else min(BLOCK_WINDOW_S, first_contact_s)
    win = [r for r in rows if 0.0 <= float(r["sim_time_s"]) - t0 <= span]
    if len(win) < 2 or span <= 0:
        return None
    d = ((float(win[-1]["pedestrian_x_m"]) - float(win[0]["pedestrian_x_m"])) ** 2
         + (float(win[-1]["pedestrian_y_m"]) - float(win[0]["pedestrian_y_m"])) ** 2) ** 0.5
    return d * BLOCK_WINDOW_S / span


def load_all():
    """{(car, town, plan, driver): rows}, preferring a rerun that reached more hazards."""
    runs = {}
    for log in sorted(OUT_DIR.glob("*.log")):
        m = NAME.match(log.name)
        if not m:
            continue
        rows = load_run(log)
        if rows is None:
            continue
        key = (m[1], m[2], int(m[3]), m[4])
        if key not in runs or len(rows) > len(runs[key]):
            runs[key] = rows
    return runs


def encounters(runs):
    """({car: {driver: {(town, plan, hazard): row}}}, excluded); asserts every driver met the same pedestrians.
    Encounters whose walking pedestrian was blocked (the most any driver saw it move < BLOCK_MIN_M) are left out."""
    out = defaultdict(lambda: defaultdict(dict))
    plan_of, moved = {}, defaultdict(float)
    for (car, town, plan, driver), rows in runs.items():
        for r in rows:
            enc = (town, plan, int(r["hazard"]))
            ident = (r["walker"], r["ttc_s"], r["route_m"])
            assert plan_of.setdefault((car, enc), ident) == ident, f"{car} {enc}: drivers saw different hazards"
            out[car][driver][enc] = r
            moved[(car, enc)] = max(moved[(car, enc)], r["walker_moved_m"] or 0.0)
    excluded = sorted((car, enc, round(moved[(car, enc)], 2)) for (car, enc), ident in plan_of.items()
                      if ident[0] != "stationary" and moved[(car, enc)] < BLOCK_MIN_M)
    for car, enc, _ in excluded:
        for drivers in out[car].values():
            drivers.pop(enc, None)
    return out, excluded


def safe(r):
    return r["ego_safe_success"] == "True"


def pct(rows):
    return 100.0 * sum(map(safe, rows)) / len(rows) if rows else float("nan")


def report(enc):
    lines = []
    for car in ("real", "carla"):
        if car not in enc:
            continue
        drivers = enc[car]
        lines.append(f"\n=== {car} car: % safe (n encounters) ===")
        for d in [d for d in DRIVER_ORDER if d in drivers]:
            rows = list(drivers[d].values())
            lines.append(f"  {d:9s} {pct(rows):5.1f}%  ({sum(map(safe, rows))}/{len(rows)})")
        seeds = [d for d in SEEDS if d in drivers]
        if seeds:
            vals = [pct(list(drivers[s].values())) for s in seeds]
            lines.append(f"  learned  mean {statistics.mean(vals):5.1f}%  range {min(vals):.1f}-{max(vals):.1f}  ({len(seeds)} seeds)")
        for base in ("brake", "rule"):
            if base not in drivers:
                continue
            for s in seeds:
                common = drivers[s].keys() & drivers[base].keys()
                b = sum(safe(drivers[s][e]) and not safe(drivers[base][e]) for e in common)
                c = sum(safe(drivers[base][e]) and not safe(drivers[s][e]) for e in common)
                lines.append(f"  {s} vs {base:5s}: saves {b:2d} it misses, misses {c:2d} it saves "
                             f"(n={len(common)}, McNemar p={mcnemar_exact_p(b, c):.3g})")
        # RQ3: warning-time tertiles from ttc alone (every driver shares the encounter's ttc)
        ttc = sorted({e: float(r["ttc_s"]) for d in drivers.values() for e, r in d.items()}.values())
        if len(ttc) >= 3:
            cuts = (ttc[len(ttc) // 3], ttc[2 * len(ttc) // 3])
            bins = (f"< {cuts[0]:.2f} s", f"{cuts[0]:.2f}-{cuts[1]:.2f} s", f">= {cuts[1]:.2f} s")
            which = lambda r: 0 if float(r["ttc_s"]) < cuts[0] else 1 if float(r["ttc_s"]) < cuts[1] else 2
            lines.append(f"  warning-time bins: {bins}")
            for d in [d for d in DRIVER_ORDER if d in drivers]:
                per = [[r for r in drivers[d].values() if which(r) == i] for i in range(3)]
                lines.append(f"    {d:9s} " + "  ".join(f"{pct(p):5.1f}% (n={len(p)})" for p in per))
        # Comfort on encounters every steering driver handled safely
        steer = [d for d in ["rule", *seeds] if d in drivers]
        if steer:
            common = set.intersection(*(set(drivers[d]) for d in steer))
            all_safe = [e for e in common if all(safe(drivers[d][e]) for d in steer)]
            lines.append(f"  comfort, {len(all_safe)} encounters safe for all of {steer} (medians):")
            for d in steer:
                med = {k: statistics.median(abs(float(drivers[d][e][k])) for e in all_safe) if all_safe else float("nan")
                       for k in COMFORT}
                lines.append(f"    {d:5s} sideways {med['max_abs_lateral_accel_mps2'] / 9.81:.2f} g | jerk "
                             f"{med['max_abs_jerk_normal_speed_mps3']:.0f} m/s^3 | braking "
                             f"{med['peak_decel_normal_speed_mps2'] / 9.81:.2f} g | tire stress peak "
                             f"{med['tire_stress_peak_mps2'] / 9.81:.2f} g | clearance {med['min_clearance_m']:.2f} m")
        # Comfort pairwise: each seed vs the rule on the encounters BOTH handled safely (bigger n than all-safe)
        if "rule" in drivers:
            lines.append("  comfort pairwise vs rule, encounters both safe (median seed / median rule; seed lower in k of n):")
            for s in seeds:
                both = [e for e in drivers[s].keys() & drivers["rule"].keys()
                        if safe(drivers[s][e]) and safe(drivers["rule"][e])]
                if not both:
                    continue
                parts = []
                for k, label, scale in (("max_abs_jerk_normal_speed_mps3", "jerk", 1), ("max_abs_lateral_accel_mps2", "sideways g", 9.81),
                                        ("peak_decel_normal_speed_mps2", "braking g", 9.81), ("tire_stress_peak_mps2", "tire g", 9.81)):
                    a = [abs(float(drivers[s][e][k])) for e in both]
                    b = [abs(float(drivers["rule"][e][k])) for e in both]
                    lower = sum(x < y for x, y in zip(a, b))
                    parts.append(f"{label} {statistics.median(a) / scale:.2f}/{statistics.median(b) / scale:.2f} ({lower}/{len(both)})")
                lines.append(f"    {s} n={len(both):2d}: " + " | ".join(parts))
    return "\n".join(lines)


def determinism():
    """Compare the determinism/ reruns with the main runs, encounter by encounter."""
    out = []
    for log in sorted((OUT_DIR / "determinism").glob("*.log")):
        again, first = load_run(log), load_run(OUT_DIR / log.name)
        if again is None or first is None:
            continue
        diffs = [(a["hazard"], a["outcome_v4"], b["outcome_v4"], a["min_clearance_m"][:6], b["min_clearance_m"][:6])
                 for a, b in zip(first, again)
                 if (a["outcome_v4"], a["ego_safe_success"]) != (b["outcome_v4"], b["ego_safe_success"])]
        same = len(first) == len(again) and not diffs
        clear = max(abs(float(a["min_clearance_m"]) - float(b["min_clearance_m"])) for a, b in zip(first, again))
        out.append(f"  {log.stem}: {'SAME outcomes' if same else 'DIFFERENT ' + str(diffs)} "
                   f"({len(first)} vs {len(again)} encounters; max clearance difference {clear:.3f} m)")
    return "determinism check:\n" + ("\n".join(out) or "  (no reruns yet)")


def main():
    global OUT_DIR
    p = argparse.ArgumentParser(description="Held-out results table and the planned comparisons.")
    p.add_argument("--run-dir", type=Path, default=OUT_DIR,
                   help="folder of run logs; final_encounters.csv is written there (default: the held-out runs)")
    OUT_DIR = p.parse_args().run_dir
    runs = load_all()
    enc, excluded = encounters(runs)
    print(f"excluded (walking pedestrian blocked, moved < {BLOCK_MIN_M} m in {BLOCK_WINDOW_S} s): "
          + (", ".join(f"{c} {e[0]} p{e[1]} hz{e[2]} ({m} m)" for c, e, m in excluded) or "none"))
    with open(OUT_DIR / "final_encounters.csv", "w", newline="") as f:
        w = None
        for car, drivers in enc.items():
            for d, es in drivers.items():
                for (town, plan, hz), r in sorted(es.items()):
                    row = {"car": car, "driver": d, "town": town, "plan": plan, **r}
                    w = w or csv.DictWriter(f, fieldnames=list(row))
                    if f.tell() == 0:
                        w.writeheader()
                    w.writerow(row)
    stuck = sorted(f"{k[0]}_{k[1]}_p{k[2]}_{k[3]}" for k, rows in runs.items() if rows[0]["stuck_stop"])
    print(f"{len(runs)} finished runs; stopped early (stuck 60 s, after any rerun): {stuck or 'none'}")
    print(determinism())
    print(report(enc))


if __name__ == "__main__":
    main()
