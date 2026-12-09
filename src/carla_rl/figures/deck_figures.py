"""figures/deck_figures.py

Presentation-styled versions of the results figures for the final deck (navy template, 2026-11-29). Reads only the
CSVs the analysis scripts already write, so rerun those first after new evaluations:
    figures/circuit_figures.py        -> artifacts/figures/circuit_results.csv
    analysis/swerve_strategy.py    -> artifacts/figures/strategy_encounters.csv
    analysis/walking_speed.py -> artifacts/figures/speed_sweep_eqroom.csv (variant _eqroom)
Each PNG is drawn at the exact size of the slide panel it fills (figure + callouts 7.84 x 4.81 in, wide 12.21 x 5.13 in)
on the panel color. Blue = learned policy (bar = mean of the seeds, dots = seeds), amber = the baseline rule.

Usage (from the repo root): python -m carla_rl.figures.deck_figures
Output: artifacts/figures/deck/*.png
"""
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from carla_rl.paths import RUNS_DIR  # noqa: E402

FIG_DIR = RUNS_DIR.parent / "figures"
OUT = FIG_DIR / "deck"
PANEL, INK, MUTED, GRID = "#14263C", "#F5F8FC", "#A9BCD0", "#2A4562"
BLUE, AMBER, DEEP = "#55BDEB", "#F6B955", "#0D192B"
FIGURE, WIDE = (7.84, 4.81), (12.21, 5.13)
TOWNS = ("Town05", "Town02", "Town10HD")
TOWN_LABEL = {"Town05": ("Town05", "trained on"), "Town02": ("Town02", "never seen, narrow roads"), "Town10HD": ("Town10HD", "never seen")}
RULE = "Rule"  # circuit_results.csv label of the base rule (CARLA's car)

plt.rcParams.update({"font.family": "Arial", "font.size": 13, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID})


def load_results():
    """{label: {seed: {town: (safe, encounters)}}} from circuit_results.csv"""
    out = defaultdict(lambda: defaultdict(dict))
    with open(FIG_DIR / "circuit_results.csv", newline="") as f:
        for r in csv.DictReader(f):
            out[r["controller"]][r["seed"]][r["town"]] = (int(r["safe"]), int(r["encounters"]))
    return out


def pct(towns, keys=TOWNS):
    return 100.0 * sum(towns[k][0] for k in keys) / sum(towns[k][1] for k in keys)


def seeds_pct(res, label, keys=TOWNS):
    return [pct(t, keys) for t in res[label].values()]


def new_fig(size):
    fig, ax = plt.subplots(figsize=size, facecolor=PANEL)
    ax.set_facecolor(PANEL)
    return fig, ax


def frame(ax, xmax=100):
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID, lw=0.9, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.tick_params(axis="x", length=0, labelsize=11)
    ax.set_xticks(range(0, xmax + 1, 20), [f"{v}%" for v in range(0, xmax + 1, 20)])


def bar_rows(ax, rows, *, value_labels=True, label_size=13):
    """rows: (label, values, color, emphasis). Bar = mean; with several values, a dot per seed on top."""
    n = len(rows)
    for i, (label, vals, color, strong) in enumerate(rows):
        y = n - 1 - i
        m = float(np.mean(vals))
        ax.barh(y, 100, height=0.56, color=DEEP, zorder=1)  # track
        ax.barh(y, m, height=0.56, color=color, alpha=1.0 if strong else 0.55, zorder=2)
        if len(vals) > 1:
            ax.scatter(vals, [y] * len(vals), s=34, color=INK, edgecolor=PANEL, linewidth=1.2, zorder=4, clip_on=False)
        if value_labels:  # a value column right of the track, clear of the seed dots
            ax.text(103, y, f"{m:.0f}%", va="center", ha="left", fontsize=14, fontweight="bold",
                    color=INK if strong else MUTED, zorder=5, clip_on=False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n), [r[0] for r in reversed(rows)], fontsize=label_size)
    for tick, r in zip(ax.get_yticklabels(), reversed(rows)):
        tick.set_color(INK if r[3] else MUTED)


def legend_line(fig, items, y=0.955, x=0.02, size=11.5):
    """small inline legend: [(color, text), ...] drawn as square swatches, left to right."""
    for color, text in items:
        fig.text(x, y, "■", color=color, fontsize=size + 3, va="center")
        t = fig.text(x + 0.022, y, text, color=MUTED, fontsize=size, va="center")
        fig.canvas.draw()
        bb = t.get_window_extent().transformed(fig.transFigure.inverted())
        x = bb.x1 + 0.03


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=220, facecolor=PANEL)
    plt.close(fig)
    print(f"[deck] {OUT / name}")


def fig_progression(res):
    rule = pct(res[RULE]["-"])
    rows = [("First multi-town models", seeds_pct(res, "First multi-town models"), BLUE, False),
            ("+ map fix (control)", seeds_pct(res, "+ map-gap fix (control)"), BLUE, False),
            ("+ left/right balanced", seeds_pct(res, "+ left-lane training (side-balanced)"), BLUE, True),
            ("+ brake-first rule", seeds_pct(res, "Side-balanced + brake-first"), BLUE, False),
            ("Baseline rule", [rule], AMBER, True)]
    fig, ax = new_fig(FIGURE)
    bar_rows(ax, rows)
    frame(ax)
    ax.axvline(rule, color=AMBER, lw=1.4, ls=(0, (4, 3)), zorder=3, alpha=0.8)
    legend_line(fig, [(BLUE, "learned policy (bar = mean of 3 seeds, dots = seeds)"), (AMBER, "baseline rule")])
    fig.subplots_adjust(left=0.30, right=0.89, top=0.88, bottom=0.10)
    save(fig, "deck_progression.png")


def fig_three_cars(res):
    cars = [("CARLA's default car", "+ left-lane training (side-balanced)", RULE),
            ("Realistic car", "Side-balanced, realistic car", "Rule, realistic car"),
            ("Worn brakes", "Side-balanced, worn car", "Rule, worn car")]
    fig, ax = new_fig(FIGURE)
    yt, yl = [], []
    for g, (car, sac, rl) in enumerate(cars):
        base = (len(cars) - 1 - g) * 2.6
        rule_vals = [pct(t) for t in res[rl].values()]
        for dy, vals, color in ((0.62, seeds_pct(res, sac), BLUE), (-0.10, rule_vals, AMBER)):
            m = float(np.mean(vals))
            ax.barh(base + dy, 100, height=0.6, color=DEEP, zorder=1)
            ax.barh(base + dy, m, height=0.6, color=color, zorder=2)
            if len(vals) > 1:
                ax.scatter(vals, [base + dy] * len(vals), s=34, color=INK, edgecolor=PANEL, linewidth=1.2, zorder=4, clip_on=False)
            ax.text(103, base + dy, f"{m:.0f}%", va="center", ha="left", fontsize=14, fontweight="bold", color=INK,
                    zorder=5, clip_on=False)
        yt.append(base + 0.26)
        yl.append(car)
        if g < len(cars) - 1:
            ax.axhline(base - 0.75, color=GRID, lw=0.8, xmin=-0.4, clip_on=False)
    ax.set_ylim(-0.6, (len(cars) - 1) * 2.6 + 1.1)
    ax.set_yticks(yt, yl, fontsize=13.5, fontweight="bold")
    frame(ax)
    legend_line(fig, [(BLUE, "learned policy (3 seeds, same trained models)"), (AMBER, "baseline rule")])
    fig.subplots_adjust(left=0.27, right=0.89, top=0.88, bottom=0.10)
    save(fig, "deck_three_cars.png")


def fig_inputs(res):
    rows = [("All 14 calculated inputs", seeds_pct(res, "+ left-lane training (side-balanced)"), BLUE, True),
            ("Raw inputs (no prediction)", seeds_pct(res, "Side-balanced, raw inputs"), BLUE, False),
            ("No LiDAR inputs", seeds_pct(res, "Side-balanced, no LiDAR / hazard flag"), BLUE, False),
            ("Baseline rule", [pct(res[RULE]["-"])], AMBER, True)]
    fig, ax = new_fig(FIGURE)
    bar_rows(ax, rows)
    frame(ax)
    legend_line(fig, [(BLUE, "learned policy (bar = mean of 3 seeds, dots = seeds)"), (AMBER, "baseline rule")])
    fig.subplots_adjust(left=0.33, right=0.89, top=0.88, bottom=0.10)
    save(fig, "deck_inputs.png")


def fig_by_town(res):
    labels = [("First multi-town", "First multi-town models", False), ("+ map fix", "+ map-gap fix (control)", False),
              ("+ left/right balanced", "+ left-lane training (side-balanced)", True),
              ("+ brake-first", "Side-balanced + brake-first", False)]
    fig, axes = plt.subplots(1, 3, figsize=WIDE, facecolor=PANEL, sharey=True)
    for k, (ax, town) in enumerate(zip(axes, TOWNS)):
        ax.set_facecolor(PANEL)
        rows = [(short, seeds_pct(res, lab, [town]), BLUE, strong) for short, lab, strong in labels]
        rows.append(("Baseline rule", [pct(res[RULE]["-"], [town])], AMBER, True))
        bar_rows(ax, rows, label_size=12.5)
        frame(ax)
        ax.set_xticks([0, 50, 100], ["0", "50%", "100%"])
        enc = res[RULE]["-"][town][1]
        name, note = TOWN_LABEL[town]
        ax.text(0, 1.155, name, transform=ax.transAxes, fontsize=14, fontweight="bold", color=INK)
        ax.text(0, 1.06, f"{note}  ·  {enc} pedestrians", transform=ax.transAxes, fontsize=11.5, color=MUTED)
        ax.tick_params(axis="y", labelleft=k == 0)
    legend_line(fig, [(BLUE, "learned policy (bar = mean of 3 seeds, dots = seeds)"), (AMBER, "baseline rule")], y=0.955, x=0.01)
    fig.subplots_adjust(left=0.155, right=0.955, top=0.76, bottom=0.08, wspace=0.26)
    save(fig, "deck_by_town.png")


STRAT_COLORS = {"left": BLUE, "right": AMBER, "brake first": MUTED, "neither": GRID}
STRAT_LABEL = {"left": "swerve left", "right": "swerve right", "brake first": "brake first (may swerve later)", "neither": "neither"}


def fig_strategy():
    rows = [r for r in csv.DictReader(open(FIG_DIR / "strategy_encounters.csv", newline="")) if r["repeat"] == "1"]
    ctrls = [("sidebal_s1", "Seed 1"), ("sidebal_s2", "Seed 2"), ("sidebal_s3", "Seed 3"), ("rule", "Rule")]
    walkers = [("left_edge", "Walker from the left"), ("right_edge", "Walker from the right"), ("stationary", "Standing in the road")]
    names = {r["walker"] for r in rows}
    walkers = [(w if w in names else next(n for n in names if n.startswith(w.split("_")[0])), t) for w, t in walkers]
    fig, axes = plt.subplots(1, 3, figsize=WIDE, facecolor=PANEL, sharey=True)
    for k, (ax, (wk, title)) in enumerate(zip(axes, walkers)):
        ax.set_facecolor(PANEL)
        n_enc = 0
        for i, (c, clab) in enumerate(ctrls):
            sub = [r for r in rows if r["controller"] == c and r["walker"] == wk]
            n_enc = len(sub)
            left = 0.0
            for s in ("left", "right", "brake first", "neither"):
                share = 100.0 * sum(r["strategy"] == s for r in sub) / max(1, len(sub))
                if share <= 0:
                    continue
                ax.barh(len(ctrls) - 1 - i, share, left=left, height=0.62, color=STRAT_COLORS[s],
                        edgecolor=PANEL, linewidth=1.5, zorder=2)
                if share >= 11:
                    ax.text(left + share / 2, len(ctrls) - 1 - i, f"{share:.0f}", ha="center", va="center", fontsize=11.5,
                            fontweight="bold", color=DEEP if s != "neither" else MUTED, zorder=3)
                left += share
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.55, len(ctrls) - 0.45)
        ax.set_yticks(range(len(ctrls)), [c[1] for c in reversed(ctrls)], fontsize=13)
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8, labelleft=k == 0)
        ax.set_xticks([])
        ax.set_title(f"{title}  ·  n = {n_enc}", loc="left", fontsize=12.5, color=INK, pad=10)
    axes[0].get_yticklabels()[0].set_color(AMBER)
    legend_line(fig, [(STRAT_COLORS[s], STRAT_LABEL[s]) for s in STRAT_COLORS], y=0.93, x=0.075)
    fig.text(0.075, 0.035, "First reaction in the first 0.5 s, % of encounters; identical on every repeat run", color=MUTED, fontsize=11)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.78, bottom=0.11, wspace=0.06)
    save(fig, "deck_strategy.png")


def fig_speed_sweep():
    rows = list(csv.DictReader(open(FIG_DIR / "speed_sweep_eqroom.csv", newline="")))
    ctrls = [("sidebal_s1", "Seed 1"), ("sidebal_s2", "Seed 2"), ("sidebal_s3", "Seed 3"), ("rule", "Rule")]
    speeds = sorted({r["walker_speed_mps"] for r in rows}, key=float)
    fig, axes = plt.subplots(1, 2, figsize=FIGURE, facecolor=PANEL, sharey=True)
    for k, (ax, side) in enumerate(zip(axes, ("left", "right"))):
        ax.set_facecolor(PANEL)
        for i, (c, _) in enumerate(ctrls):
            for j, sp in enumerate(speeds):
                sub = [r for r in rows if r["controller"] == c and r["walker_side"] == side and r["walker_speed_mps"] == sp]
                counts = {s: sum(r["strategy"] == s for r in sub) for s in STRAT_COLORS}
                top = max(counts, key=counts.get)
                share = counts[top] / max(1, len(sub))
                safe = sum(r["safe"] == "True" for r in sub)
                y = len(ctrls) - 1 - i
                ax.add_patch(plt.Rectangle((j - 0.44, y - 0.40), 0.88, 0.80, color=STRAT_COLORS[top],
                                           alpha=0.35 + 0.65 * share, lw=0, zorder=2))
                ax.text(j, y, f"{safe}/{len(sub)}", ha="center", va="center", fontsize=11.5, fontweight="bold",
                        color=DEEP if top != "neither" else INK, zorder=3)
        ax.set_xlim(-0.55, len(speeds) - 0.45)
        ax.set_ylim(-0.55, len(ctrls) - 0.45)
        ax.set_xticks(range(len(speeds)), [f"{float(s):.1f}" for s in speeds], fontsize=11.5)
        ax.set_yticks(range(len(ctrls)), [c[1] for c in reversed(ctrls)], fontsize=12.5)
        for s in ("top", "right", "left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelleft=k == 0)
        ax.set_title(f"Walker from the {side}", loc="left", fontsize=12.5, color=INK, pad=8)
        ax.set_xlabel("walking speed (m/s)", fontsize=11, color=MUTED)
    legend_line(fig, [(STRAT_COLORS[s], STRAT_LABEL[s].split(" (")[0]) for s in ("left", "right", "brake first")], y=0.95, x=0.13, size=11)
    fig.text(0.13, 0.885, "cell = most common first reaction; number = safe of 8", color=MUTED, fontsize=10.5)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.80, bottom=0.14, wspace=0.08)
    save(fig, "deck_speed_sweep.png")


def main():
    res = load_results()
    fig_progression(res)
    fig_three_cars(res)
    fig_inputs(res)
    fig_by_town(res)
    fig_strategy()
    fig_speed_sweep()


if __name__ == "__main__":
    main()
