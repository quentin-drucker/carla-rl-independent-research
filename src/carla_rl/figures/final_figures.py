"""figures/final_figures.py

The final deck's results charts (Week 12), in the deck's style (navy panel, blue = learned policy, amber = baseline
rule, greys = brake only). Reads the held-out table analysis/final_results.py writes, plus the development-set table
figures/circuit_figures.py writes (only for the development vs new encounters chart):
    analysis/final_results.py -> artifacts/runs/circuit/w12_heldout/final_encounters.csv
    figures/circuit_figures.py  -> artifacts/figures/circuit_results.csv
The longer-warning chart also reads the supplementary check's table (same encounters, 2.25-3.2 s of warning):
    analysis/final_results.py --run-dir ... -> artifacts/runs/circuit/w13_longer_warning/final_encounters.csv

Usage (from the repo root): python -m carla_rl.figures.final_figures
Output: artifacts/figures/deck/final_*.png
"""
import csv
import statistics
from collections import defaultdict

import numpy as np

from carla_rl.figures.deck_figures import (AMBER, BLUE, DEEP, FIGURE, GRID, INK, MUTED, PANEL, bar_rows, frame, legend_line,
                          load_results, new_fig, pct, plt, save)
from carla_rl.paths import RUNS_DIR

TABLE = RUNS_DIR / "circuit" / "w12_heldout" / "final_encounters.csv"
LONGER_TABLE = RUNS_DIR / "circuit" / "w13_longer_warning" / "final_encounters.csv"
SEEDS = [f"s{i}" for i in range(1, 8)]
GREY, LIGHT = "#7E8EA3", "#C9D3DE"  # brake only, brake only at 100% brakes
CAR = {"carla": "CARLA’s default car", "real": "Realistic car"}


def load(table=TABLE):
    """{car: {driver: {(town, plan, hazard): row}}} (blocked-walker encounters are already left out)"""
    out = defaultdict(lambda: defaultdict(dict))
    with open(table, newline="") as f:
        for r in csv.DictReader(f):
            out[r["car"]][r["driver"]][(r["town"], r["plan"], r["hazard"])] = r
    return out


def safe_pct(rows):
    rows = list(rows)
    return 100.0 * sum(r["ego_safe_success"] == "True" for r in rows) / len(rows)


def title(fig, text):
    """What the chart shows (the slide title carries the message)."""
    fig.text(0.02, 0.955, text, fontsize=13.5, fontweight="bold", color=INK, va="center")


def fig_safety(enc):
    d = enc["real"]
    rows = [("Learned policy", [safe_pct(d[s].values()) for s in SEEDS], BLUE, True),
            ("Baseline rule", [safe_pct(d["rule"].values())], AMBER, True),
            ("Brake only, 100% brakes", [safe_pct(d["brake100"].values())], LIGHT, True),
            ("Brake only", [safe_pct(d["brake"].values())], GREY, True)]
    fig, ax = new_fig(FIGURE)
    bar_rows(ax, rows)
    frame(ax)
    title(fig, f"% of {len(d['rule'])} new encounters handled safely, realistic car")
    legend_line(fig, [(BLUE, "learned policy (bar = mean of 7 seeds, dots = seeds)"), (AMBER, "baseline rule"),
                      (GREY, "brake only")], y=0.885)
    fig.subplots_adjust(left=0.30, right=0.89, top=0.82, bottom=0.10)
    save(fig, "final_safety.png")


def fig_dev_vs_new(enc, res):
    """Same 3 trained models (s1-s3), same rule, same realistic car: development set (chose the model) vs held out."""
    groups = [("Development\nencounters", "used to pick the model  ·  92",
               [pct(t) for t in res["Side-balanced, realistic car"].values()], pct(res["Rule, realistic car"][""])),
              ("New\nencounters", "never used for any choice  ·  87",
               [safe_pct(enc["real"][s].values()) for s in SEEDS[:3]], safe_pct(enc["real"]["rule"].values()))]
    fig, ax = new_fig(FIGURE)
    yt, yl = [], []
    for g, (name, note, seeds, rule) in enumerate(groups):
        base = (len(groups) - 1 - g) * 2.6
        for dy, vals, color in ((0.62, seeds, BLUE), (-0.10, [rule], AMBER)):
            m = float(np.mean(vals))
            ax.barh(base + dy, 100, height=0.6, color=DEEP, zorder=1)
            ax.barh(base + dy, m, height=0.6, color=color, zorder=2)
            if len(vals) > 1:
                ax.scatter(vals, [base + dy] * len(vals), s=34, color=INK, edgecolor=PANEL, linewidth=1.2, zorder=4)
            ax.text(103, base + dy, f"{m:.0f}%", va="center", ha="left", fontsize=14, fontweight="bold", color=INK,
                    clip_on=False)
        ax.text(-0.04, base + 0.26, name, transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=13.5,
                fontweight="bold", color=INK)
        ax.text(-0.04, base + 0.16, note, transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=10.5,
                color=MUTED)
        if g < len(groups) - 1:
            ax.axhline(base - 0.75, color=GRID, lw=0.8, xmin=-0.45, clip_on=False)
    ax.set_ylim(-0.6, (len(groups) - 1) * 2.6 + 1.1)
    ax.set_yticks([])
    frame(ax)
    title(fig, "% handled safely, realistic car: development vs new encounters")
    legend_line(fig, [(BLUE, "learned policy (bar = mean of 3 seeds, dots = seeds)"), (AMBER, "baseline rule")], y=0.885)
    fig.subplots_adjust(left=0.33, right=0.89, top=0.82, bottom=0.10)
    save(fig, "final_dev_vs_new.png")


def fig_two_cars(enc):
    drivers = [("Learned policy", SEEDS, BLUE), ("Baseline rule", ["rule"], AMBER), ("Brake only", ["brake"], GREY)]
    fig, ax = new_fig(FIGURE)
    for name, keys, color in drivers:
        per = [[safe_pct(enc[car][k].values()) for k in keys] for car in ("carla", "real")]
        m = [float(np.mean(v)) for v in per]
        ax.plot([0, 1], m, color=color, lw=3, marker="o", ms=10, mec=PANEL, mew=2, zorder=3)
        if len(keys) > 1:
            for x, v in enumerate(per):
                ax.scatter([x] * len(v), v, s=22, color=INK, edgecolor=PANEL, linewidth=1, zorder=4)
        ax.text(-0.07, m[0], f"{m[0]:.0f}%", ha="right", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(1.07, m[1], f"{m[1]:.0f}%", ha="left", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(1.27, m[1], name, ha="left", va="center", fontsize=12.5, color=color)
    ax.set_xlim(-0.35, 1.75)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 1], [CAR["carla"], CAR["real"]], fontsize=13, color=INK)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)], fontsize=11, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    title(fig, f"% of {len(enc['real']['rule'])} new encounters handled safely, by car")
    legend_line(fig, [(BLUE, "learned policy (line = mean of 7 seeds, dots = seeds)"), (AMBER, "baseline rule"),
                      (GREY, "brake only")], y=0.885)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.82, bottom=0.09)
    save(fig, "final_two_cars.png")


def fig_longer_warning(enc, longer):
    """The same encounters with the original warning and with 2.25-3.2 s (supplementary check, seeds 1-3 only)."""
    near, far = enc["real"], longer["real"]
    assert near["rule"].keys() == far["rule"].keys()  # the same encounters, only the warning differs
    seeds = sorted(k for k in far if k.startswith("s"))
    fig, ax = new_fig(FIGURE)
    label_dy = {"Learned policy": (-2.5, -1.5), "Baseline rule": (2.5, 0), "Brake only": (0, 4.0)}  # 36/38 and 99/98/91 overlap
    for name, keys, color in [("Learned policy", seeds, BLUE), ("Baseline rule", ["rule"], AMBER), ("Brake only", ["brake"], GREY)]:
        per = [[safe_pct(t[k].values()) for k in keys] for t in (near, far)]
        m = [float(np.mean(v)) for v in per]
        ax.plot([0, 1], m, color=color, lw=3, marker="o", ms=10, mec=PANEL, mew=2, zorder=3)
        if len(keys) > 1:
            for x, v in enumerate(per):
                ax.scatter([x] * len(v), v, s=22, color=INK, edgecolor=PANEL, linewidth=1, zorder=4)
        dl, dr = label_dy[name]
        ax.text(-0.07, m[0] + dl, f"{m[0]:.0f}%", ha="right", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(1.07, m[1] + dr, f"{m[1]:.0f}%", ha="left", va="center", fontsize=14, fontweight="bold", color=INK)
        ax.text(1.27, m[1] + dr, name, ha="left", va="center", fontsize=12.5, color=color)
    ax.set_xlim(-0.35, 1.75)
    ax.set_ylim(0, 105)
    ax.set_xticks([0, 1], ["0.6–1.5 s warning\n(about 9–24 m ahead)", "2.25–3.2 s warning\n(about 35–50 m ahead)"],
                  fontsize=13, color=INK)
    ax.set_yticks(range(0, 101, 20), [f"{v}%" for v in range(0, 101, 20)], fontsize=11, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    title(fig, f"% of the same {len(far['rule'])} new encounters handled safely, by warning (realistic car)")
    legend_line(fig, [(BLUE, f"learned policy (line = mean of {len(seeds)} seeds, dots = seeds)"), (AMBER, "baseline rule"),
                      (GREY, "brake only")], y=0.885)
    fig.subplots_adjust(left=0.10, right=0.97, top=0.82, bottom=0.13)
    save(fig, "final_longer_warning.png")


def fig_warning(enc):
    d = enc["real"]
    ttc = sorted(float(r["ttc_s"]) for r in d["rule"].values())
    cuts = (ttc[len(ttc) // 3], ttc[2 * len(ttc) // 3])  # tertiles from warning time alone, as in analysis/final_results.py
    which = lambda r: 0 if float(r["ttc_s"]) < cuts[0] else 1 if float(r["ttc_s"]) < cuts[1] else 2
    n = [sum(which(r) == i for r in d["rule"].values()) for i in range(3)]
    by_bin = lambda k: [safe_pct(r for r in d[k].values() if which(r) == i) for i in range(3)]
    fig, ax = new_fig(FIGURE)
    x = np.arange(3)
    seeds = np.array([by_bin(s) for s in SEEDS])
    for name, vals, color in (("Learned policy", seeds.mean(axis=0), BLUE), ("Baseline rule", by_bin("rule"), AMBER)):
        ax.plot(x, vals, color=color, lw=3, marker="o", ms=10, mec=PANEL, mew=2, zorder=3)
        # selective labels: every driver at the short end and at the long end (with its name); the middle reads off the grid
        ax.text(-0.09, vals[0], f"{vals[0]:.0f}%", ha="right", va="center", fontsize=12.5, fontweight="bold", color=INK)
        ax.text(2.1, vals[-1], f"{vals[-1]:.0f}%", ha="left", va="center", fontsize=12.5, fontweight="bold", color=INK)
        ax.text(2.33, vals[-1], name, ha="left", va="center", fontsize=12.5, color=color)
    for xi in x:
        ax.scatter([xi] * len(SEEDS), seeds[:, xi], s=22, color=INK, edgecolor=PANEL, linewidth=1, zorder=4)
    labels = [f"Short\nunder {cuts[0]:.2f} s", f"Medium\n{cuts[0]:.2f}–{cuts[1]:.2f} s", f"Long\n{cuts[1]:.2f} s or more"]
    ax.set_xticks(x, [f"{lab}\n{k} encounters" for lab, k in zip(labels, n)], fontsize=11.5, color=INK)
    ax.set_xlim(-0.45, 2.95)
    ax.set_ylim(-2, 70)
    ax.set_yticks(range(0, 71, 10), [f"{v}%" for v in range(0, 71, 10)], fontsize=11, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.9, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.tick_params(axis="x", pad=10)
    title(fig, "% handled safely by warning time, realistic car")
    legend_line(fig, [(BLUE, "learned policy (line = mean of 7 seeds, dots = seeds)"), (AMBER, "baseline rule")], y=0.885)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.82, bottom=0.21)
    save(fig, "final_warning_time.png")
    return seeds.mean(axis=0), by_bin("rule"), by_bin("brake"), cuts


def fig_comfort(enc):
    """Each seed vs the rule on the encounters BOTH handled safely: median of each, per seed (as analysis/final_results.py)."""
    d = enc["real"]
    metrics = [("max_abs_lateral_accel_mps2", "Peak sideways force", "g", 9.81, "{:.2f} g"),
               ("max_abs_jerk_normal_speed_mps3", "Peak jerk", "m/s³", 1.0, "{:.0f}"),
               ("peak_decel_normal_speed_mps2", "Peak braking", "g", 9.81, "{:.2f} g")]
    fig, axes = plt.subplots(1, 3, figsize=FIGURE, facecolor=PANEL)
    out = {}
    for ax, (key, name, unit, scale, fmt) in zip(axes, metrics):
        ax.set_facecolor(PANEL)
        seed_m, rule_m = [], []
        for s in SEEDS:
            both = [e for e in d[s].keys() & d["rule"].keys()
                    if d[s][e]["ego_safe_success"] == "True" and d["rule"][e]["ego_safe_success"] == "True"]
            seed_m.append(statistics.median(abs(float(d[s][e][key])) for e in both) / scale)
            rule_m.append(statistics.median(abs(float(d["rule"][e][key])) for e in both) / scale)
        out[name] = (seed_m, rule_m)
        top = max(seed_m + rule_m) * 1.25
        for xi, vals, color in ((0, seed_m, BLUE), (1, rule_m, AMBER)):
            m = float(np.mean(vals))
            ax.bar(xi, m, width=0.62, color=color, zorder=2)
            if xi == 0:
                ax.scatter([xi] * len(vals), vals, s=22, color=INK, edgecolor=PANEL, linewidth=1, zorder=4)
            ax.text(xi, max(vals) + top * 0.03, fmt.format(m), ha="center", va="bottom", fontsize=12.5, fontweight="bold",
                    color=INK, zorder=5)
        ax.set_ylim(0, top)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xticks([0, 1], ["Learned", "Rule"], fontsize=11.5, color=INK)
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(0, color=GRID, lw=1)
        ax.tick_params(length=0)
        ax.set_title(f"{name}\n({unit}, lower = smoother)", fontsize=11.5, color=MUTED, pad=8)
    title(fig, "Comfort on encounters both handled safely, realistic car (medians)")
    legend_line(fig, [(BLUE, "learned policy (bar = mean of 7 seeds, dots = seeds)"), (AMBER, "baseline rule")], y=0.885)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.72, bottom=0.09, wspace=0.25)
    save(fig, "final_comfort.png")
    return out


def main():
    enc = load()
    fig_safety(enc)
    fig_dev_vs_new(enc, load_results())
    fig_two_cars(enc)
    if LONGER_TABLE.exists():
        fig_longer_warning(enc, load(LONGER_TABLE))
    learned, rule, brake, cuts = fig_warning(enc)
    print(f"[final] warning bins {cuts}: learned {np.round(learned, 1)} rule {np.round(rule, 1)} brake {np.round(brake, 1)}")
    for k, (s, r) in fig_comfort(enc).items():
        print(f"[final] {k}: learned {np.round(s, 2)} (mean {np.mean(s):.2f}) | rule {np.round(r, 2)} (mean {np.mean(r):.2f})")


if __name__ == "__main__":
    main()
